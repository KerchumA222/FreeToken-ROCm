"""Prepare graph backends before capture and retain validated offline decisions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

import torch

from . import reference, tune
from .analyze import opportunities
from .compile import KernelConfig, Unsupported, compile_graph
from .ir import ROWS, WEIGHT_BYTES, Graph


@dataclass(frozen=True)
class Recipe:
    name: str
    backend: str
    options: tuple = ()

    def build(self, graph):
        if self.backend == "triton":
            return compile_graph(graph, **dict(self.options))
        from .hip import compile_hip

        return compile_hip(graph, **dict(self.options))


def discover(graph: Graph, backends=("triton", "hip")) -> tuple[Recipe, ...]:
    """Bounded candidates inferred from graph operations, without architecture names."""
    if set(backends) - {"triton", "hip"}:
        raise ValueError("unknown fusion backend")
    recipes = [Recipe("triton", "triton")] if "triton" in backends else []
    if "triton" in backends and any(
        n.op == "contract" and math.prod(graph.sizes[a] for a in n.attr["over"]) >= 2048
        for n in graph.live()
    ):
        recipes.append(Recipe("triton:split-stats", "triton", (("split_stats", True),)))
        recipes.extend(
            Recipe(f"triton:split-k-{count}", "triton", (("split_stats", True), ("split_k", count)))
            for count in dict.fromkeys(tune.split_counts()) if 2 <= count <= 16
        )
    packed = [o for o in opportunities(graph) if o["kind"] == "packed_contraction"]
    if "triton" in backends and any(o["fused_prologue"] for o in packed):
        recipes.append(Recipe("triton:split", "triton", (("split_prologue", True),)))
    if "hip" in backends and len(packed) == 1:
        if packed[0]["fused_prologue"]:
            recipes.append(Recipe("hip:split", "hip", (("columns_per_lane", 2), ("global_activation", True))))
        recipes.append(Recipe("hip:inline", "hip", (("columns_per_lane", 1),)))
    return tuple(recipes)


def _signature(feeds):
    return {name: [str(t.dtype), list(t.shape), list(t.stride()), min(16, t.data_ptr() & -t.data_ptr()) if t.data_ptr() else 16]
            for name, t in sorted(feeds.items())}


def _device_key(device):
    p = torch.cuda.get_device_properties(device)
    return [tune.device_arch(device.index), p.name, p.multi_processor_count, p.warp_size, torch.__version__, torch.version.hip]


def _identity(graph, recipes):
    root = Path(__file__).parent
    code = b"".join((root / name).read_bytes() for name in ("backend.py", "compile.py", "hip.py", "ir.py", "trace.py", "reference.py", "tune.py"))
    shape = (sorted(graph.sizes.items()), [n.key() for n in graph.live()], [(k, v.id) for k, v in graph.outputs.items()], recipes)
    return hashlib.sha256(code + repr(shape).encode()).hexdigest()


def _cache_path(identity, device_key):
    root = Path(os.environ.get("FT_FUSION_BACKEND_CACHE", Path.home() / ".cache/freetoken/fusion/backends"))
    key = hashlib.sha256((identity + repr(device_key)).encode()).hexdigest()
    return root / f"{key}.json"


class PreparedRegion:
    """A reusable graph descriptor; preparation compiles, calls only dispatch.

    ``autotune`` is explicit offline work on pure, read-only inputs. It checks
    candidate outputs, benchmarks against a library callable, and saves decisions.
    Unprepared, unsupported, unmeasured and mismatched inputs return ``None``.
    """

    def __init__(self, graph: Graph, *, backends=("triton", "hip"), margin=0.05):
        if not 0 <= margin < 1:
            raise ValueError("backend margin must be between zero and one")
        inputs = [n for n in graph.live() if n.op == "input"]
        if not any(ROWS in n.axes for n in inputs) or any(ROWS in n.axes and n.axes[0] != ROWS for n in inputs):
            raise Unsupported("automatic selection requires row-leading inputs")
        if any(n.op == "scatter" for n in graph.live()):
            raise Unsupported("automatic backend selection requires pure graph outputs")
        self.inputs = inputs
        self.row_input = next(n.attr["name"] for n in inputs if ROWS in n.axes)
        self.graph, self.margin = graph, margin
        self.recipes = discover(graph, backends)
        self.identity = _identity(graph, self.recipes)
        self._states = {}
        self.report = {}

    def is_prepared(self, device):
        device = torch.device(device)
        if device.type != "cuda":
            return False
        index = device.index if device.index is not None else torch.cuda.current_device()
        return index in self._states

    def _build(self, recipe, device):
        try:
            with torch.cuda.device(device):
                return recipe.build(self.graph)
        except Exception as exc:
            self.report[recipe.name] = {"rejected": str(exc)}
            return None

    def prepare(self, device, *, examples=()):
        """Load saved choices, compiling only selected recipes; never benchmark."""
        device = torch.device(device)
        if device.type != "cuda":
            raise Unsupported("backend preparation requires a GPU")
        if torch.cuda.is_current_stream_capturing():
            raise Unsupported("prepare backends before graph capture")
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        key = _device_key(device)
        path = _cache_path(self.identity, key)
        payload = None
        if path.exists():
            try:
                candidate = json.loads(path.read_text())
                if (isinstance(candidate, dict) and candidate.get("identity") == self.identity
                        and candidate.get("device") == key and isinstance(candidate.get("rows"), dict)):
                    payload = candidate
            except (OSError, ValueError):
                self.report["cache"] = {"rejected": "unreadable backend decision cache"}
        state = {"device": device, "choices": {}, "legacy": {}, "warm": set()}
        if payload is not None:
            built = {}
            for row, record in payload.get("rows", {}).items():
                try:
                    row = int(row)
                    if row < 1 or not isinstance(record, dict) or not isinstance(record.get("candidates"), dict) or not isinstance(record.get("signature"), dict):
                        continue
                except (TypeError, ValueError):
                    continue
                eligible = []
                for name, entry in record.get("candidates", {}).items():
                    if not isinstance(entry, dict):
                        continue
                    us, library = entry.get("us", math.inf), entry.get("library_us", math.inf)
                    if not (isinstance(us, (int, float)) and isinstance(library, (int, float))
                            and entry.get("validated") and math.isfinite(us) and math.isfinite(library)
                            and 0 < us < library * (1 - self.margin)):
                        continue
                    recipe = next((r for r in self.recipes if r.name == name), None)
                    if recipe is None:
                        continue
                    eligible.append((us, name, entry, recipe))
                for _, name, entry, recipe in sorted(eligible, key=lambda c: c[0]):
                    if name not in built:
                        built[name] = self._build(recipe, device)
                    compiled = built[name]
                    if compiled is None or compiled.key != entry.get("key"):
                        continue
                    try:
                        configs = [KernelConfig(*c) for c in entry["configs"]]
                        if len(configs) != len(compiled.built) or any(
                            any(type(v) is not int or v <= 0 or v & (v - 1) for v in (c.num_warps, c.block_k, c.block_n))
                            or (c.block_m is not None and (type(c.block_m) is not int or c.block_m <= 0 or c.block_m & (c.block_m - 1)))
                            for c in configs):
                            continue
                    except (KeyError, TypeError, ValueError):
                        continue
                    state["choices"][int(row)] = compiled, configs, record["signature"]
                    break
            self.report["preparation"] = {"source": "cache", "selected_rows": sorted(state["choices"]), "compiled": [k for k, v in built.items() if v is not None]}
        else:
            # Existing source-keyed measurements bootstrap one default per backend.
            # Offline autotuning explores the full catalog and writes a manifest.
            seen = set()
            ranked = {}
            for recipe in self.recipes:
                if recipe.backend in seen:
                    continue
                seen.add(recipe.backend)
                compiled = self._build(recipe, device)
                if compiled is None:
                    continue
                for rows, entry in tune.tuned_rows(key[0], compiled).items():
                    if rows < 1 or (recipe.backend == "hip" and rows > 4):
                        continue
                    try:
                        us = entry["us"]
                        if us >= ranked.get(rows, math.inf):
                            continue
                        with torch.cuda.device(device):
                            choice = tune.select_measured(compiled, rows, device.index, self.margin)
                        if choice is not None and len(choice[1]) == len(choice[0].built):
                            state["legacy"][rows] = choice
                            ranked[rows] = us
                    except (Unsupported, KeyError, ValueError, TypeError, AssertionError):
                        continue
            self.report["preparation"] = {"source": "legacy", "selected_rows": sorted(state["legacy"])}
        self._states[device.index] = state
        for feeds in examples:
            self(feeds)
        return self

    def _valid_feeds(self, feeds):
        if set(feeds) != {n.attr["name"] for n in self.inputs} or not all(isinstance(t, torch.Tensor) for t in feeds.values()):
            return False
        device = next(iter(feeds.values())).device
        row_input = self.row_input
        if feeds[row_input].ndim == 0:
            return False
        rows = feeds[row_input].shape[0]
        types = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32, "i32": torch.int32, "i64": torch.int64}
        for n in self.inputs:
            tensor = feeds[n.attr["name"]]
            count = math.prod(self.graph.sizes[a] for a in n.axes if a != ROWS)
            if n.dtype in WEIGHT_BYTES:
                count = count // 32 * WEIGHT_BYTES[n.dtype]
            count *= rows if ROWS in n.axes else 1
            dtype = torch.uint8 if n.dtype in WEIGHT_BYTES else types[n.dtype]
            if tensor.device != device or tensor.dtype != dtype or tensor.numel() != count:
                return False
            if ROWS in n.axes and (tensor.ndim == 0 or tensor.shape[0] != rows):
                return False
        return True

    def choice(self, feeds):
        if not self._valid_feeds(feeds):
            return None
        device = next(iter(feeds.values())).device
        if device.type != "cuda" or device.index not in self._states:
            return None
        row_input = self.row_input
        rows = feeds[row_input].shape[0]
        state = self._states[device.index]
        selected = state["choices"].get(rows)
        if selected is not None:
            compiled, configs, signature = selected
            return (compiled, configs) if _signature(feeds) == signature else None
        if not all(t.is_contiguous() for t in feeds.values()):
            return None
        return state["legacy"].get(rows)

    def __call__(self, feeds):
        choice = self.choice(feeds)
        if choice is None:
            return None
        compiled, configs = choice
        if getattr(compiled.built[0], "native", False) and not all(t.is_contiguous() for t in feeds.values()):
            return None
        state = self._states[next(iter(feeds.values())).device.index]
        signature = repr((compiled.key, configs, _signature(feeds)))
        if torch.cuda.is_current_stream_capturing() and signature not in state["warm"]:
            return None
        result = compiled(feeds, configs)
        state["warm"].add(signature)
        return result

    def autotune(self, examples, fallback, **options):
        """Offline validation, paired tuning and persistence; never called by inference."""
        if not examples or any(not feeds for feeds in examples.values()):
            raise ValueError("autotuning needs nonempty row-count examples")
        device = next(iter(next(iter(examples.values()))[0].values())).device
        if device.type != "cuda":
            raise ValueError("autotuning requires GPU inputs")
        if torch.cuda.is_current_stream_capturing():
            raise Unsupported("autotune is offline work, never graph-capture work")
        with torch.cuda.device(device):
            return self._autotune(examples, fallback, **options)

    def _autotune(self, examples, fallback, *, runs=3, pairs=5, rtol=2e-3, atol=2e-3, log=None):
        """Validate and measure a bounded catalog, then atomically save exact decisions.

        ``examples`` maps row counts to rotating feed dictionaries. ``fallback``
        returns the same named outputs and must not mutate any input tensors.
        """
        if runs < 1 or pairs < 1:
            raise ValueError("autotuning needs positive runs and pairs")
        if torch.cuda.is_current_stream_capturing():
            raise Unsupported("autotune is offline work, never graph-capture work")
        first = next(iter(examples.values()))[0]
        device = next(iter(first.values())).device
        device_key = _device_key(device)
        compiled = {r.name: self._build(r, device) for r in self.recipes}
        payload = {"identity": self.identity, "device": device_key, "rows": {}}
        row_input = self.row_input
        for rows, feeds in examples.items():
            names = {n.attr["name"] for n in self.graph.live() if n.op == "input"}
            if (not isinstance(rows, int) or rows < 1 or any(set(f) != names or any(t.device != device for t in f.values())
                    or not self._valid_feeds(f) or f[row_input].shape[0] != rows or _signature(f) != _signature(feeds[0]) for f in feeds)):
                raise ValueError("examples must share a row count, dtype, shape and layout")
            batch = max(1, 64 // len(feeds))
            record = {"signature": _signature(feeds[0]), "captured_calls": batch * len(feeds), "candidates": {}}
            baseline = fallback(feeds[0])
            for name, candidate in compiled.items():
                if candidate is None:
                    continue
                try:
                    if log:
                        log(f"validate and tune {name}, rows={rows}")
                    start = tune.minimum_configs(candidate, rows)
                    for feed in feeds:
                        reference.check(self.graph, candidate(feed, start), feed, rtol=rtol, atol=atol)
                    configs, _ = tune.tune_variant(candidate, feeds, start=start, batch=batch)
                    for feed in feeds:
                        reference.check(self.graph, candidate(feed, configs), feed, rtol=rtol, atol=atol)
                    out = candidate(feeds[0], configs)
                    if set(out) != set(baseline) or any(out[k].shape != baseline[k].shape or out[k].dtype != baseline[k].dtype for k in out):
                        raise ValueError("fallback outputs must match graph names, shapes and dtypes")
                    trials = []
                    calls = {"generated": lambda: [candidate(f, configs) for f in feeds],
                             "library": lambda: [fallback(f) for f in feeds]}
                    for _ in range(runs):
                        measured = {"generated": [], "library": []}
                        for pair in range(pairs):
                            for arm in (("generated", "library") if pair % 2 == 0 else ("library", "generated")):
                                measured[arm].append(tune.time_us(calls[arm], batch=batch) / len(feeds))
                        trials.append(measured)
                    worst = max(trials, key=lambda t: statistics.median(t["generated"]) / statistics.median(t["library"]))
                    generated_us, library_us = statistics.median(worst["generated"]), statistics.median(worst["library"])
                    if not (math.isfinite(generated_us) and math.isfinite(library_us) and generated_us > 0 and library_us > 0):
                        raise ValueError("backend timing must be finite and positive")
                    if log:
                        log(f"{name}, rows={rows}: {generated_us:.2f} us / existing {library_us:.2f} us")
                    record["candidates"][name] = dict(key=candidate.key, validated=True,
                        configs=[[c.block_n, c.block_k, c.num_warps, c.block_m] for c in configs],
                        us=generated_us, library_us=library_us, trials=trials)
                except Exception as exc:
                    self.report[f"{name}:{rows}"] = {"rejected": str(exc)}
                    if log:
                        log(f"rejected {name}, rows={rows}: {exc}")
            payload["rows"][str(rows)] = record
        path = _cache_path(self.identity, device_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
                temporary = handle.name
                json.dump(payload, handle, indent=2)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
        self.prepare(device, examples=[feeds[0] for feeds in examples.values()])
        return payload


def prepare_model(root, dtype, device):
    """Prepare declarative regions advertised by model ops after weights are loaded."""
    from freetoken.layers.base import iter_ops

    reports = []
    for op in iter_ops(root):
        describe = getattr(op, "fusion_regions", None)
        if describe is not None:
            for name, region in describe(dtype, device):
                if not region.is_prepared(device):
                    region.prepare(device)
                reports.append((name, region.report))
    return reports
