"""Pick tile sizes for generated kernels by timing them, and remember the answer.

``tune`` times every variant of a graph (for example with and without ``split_stats``) inside a captured graph, the way decode runs
them, and searches each kernel's launch configuration by coordinate descent. Results are stored in ``tuned.json`` next to this file
(``FT_FUSION_TUNED`` overrides the path), keyed by GPU architecture, the compiled graph's key and the row count; ``best`` reads them
at run time and falls back to the caller's default when there is no entry. A change to the code generator changes the key, so a stale
tuning is never applied to different code.

An entry can also name a split-K derivative (``split_k``): ``tune`` times every variant with its deep contractions split 4, 8
and 16 ways (``FT_FUSION_SPLIT_K``, ``0`` to skip) and, when one wins, records it with the variant's own key; ``select`` and ``best``
then return that derivative, so a caller gets split-K without knowing about it.

An entry can also carry the library path's time at that row count (``library_us``, recorded by ``benchmarks/fusion_tune.py``).
``select`` then chooses per row count: the generated kernel where it was measured faster, the library where it was not, and for row
counts nobody tuned, the generated kernel only up to the caller's default limit. That is what lets a caller drop a fixed row cap.

Tuning never runs while serving: it compiles dozens of kernel variants. Run ``benchmarks/fusion_tune.py`` once per model and GPU.
"""

from __future__ import annotations

import functools
import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .compile import CompiledGraph, KernelConfig, Unsupported

_PATH = Path(os.environ.get("FT_FUSION_TUNED", Path(__file__).with_name("tuned.json")))


def device_arch(index: int | None = None) -> str:
    props = torch.cuda.get_device_properties(index if index is not None else torch.cuda.current_device())
    return getattr(props, "gcnArchName", "").split(":")[0] or props.name


@functools.cache
def _table() -> dict:
    return json.loads(_PATH.read_text()) if _PATH.exists() else {}


def _entry_key(arch: str, compiled: CompiledGraph, rows: int) -> str:
    return f"{arch}|{compiled.key}|{rows}"


@functools.cache
def _rows_tuned(arch: str, key: str) -> dict[int, dict]:
    prefix = f"{arch}|{key}|"
    return {int(k[len(prefix):]): e for k, e in _table().items() if k.startswith(prefix)}


def _explicit_rows(compiled: CompiledGraph, entry: dict) -> bool:
    """Whether ``entry`` names the row tile of every whole-row kernel, so it means the same under any default schedule."""
    configs = entry.get("configs", [])
    return len(configs) == len(compiled.built) and all(
        len(c) > 3 and c[3] is not None for b, c in zip(compiled.built, configs) if getattr(b, "row_block", None) is not None)


def tuned_rows(arch: str, compiled: CompiledGraph) -> dict[int, dict]:
    """Row count -> entry for ``compiled`` on ``arch``: its own, plus those recorded under its key from before the default row
    schedule entered the identity, where they are explicit about row tiles (an implicit one meant the old default)."""
    legacy = getattr(compiled, "legacy_key", None)
    found = {r: e for r, e in _rows_tuned(arch, legacy).items() if _explicit_rows(compiled, e)} if legacy else {}
    found.update(_rows_tuned(arch, compiled.key))
    return found


def entry(arch: str, compiled: CompiledGraph, rows: int) -> dict | None:
    return tuned_rows(arch, compiled).get(rows)


def _nearest(arch: str, variants: tuple[CompiledGraph, ...], rows: int, within: float | None = None):
    """``(entry, variant, tuned rows)`` of the fastest variant at the tuned row count nearest ``rows`` (by ratio, the larger on a
    tie), or ``None``; ``within`` bounds the ratio between the two row counts."""
    import math

    found = []
    for v in variants:
        tuned = tuned_rows(arch, v)
        if not tuned:
            continue
        r = min(tuned, key=lambda r: (abs(math.log(r / rows)), r < rows))
        if within is None or max(r, rows) / min(r, rows) <= within:
            found.append((tuned[r], v, r))
    return min(found, key=lambda f: f[0]["us"]) if found else None


untuned: list[tuple[str, tuple[str, ...], int, str]] = []  # (arch, the kernel's outputs, first row count seen, what ran instead)
_untuned_seen: set = set()


def _note_untuned(arch: str, variants: tuple[CompiledGraph, ...], rows: int, ran: str) -> None:
    """Say once, per kernel and outcome, that a generated kernel has no measurement for this GPU. A kernel whose identity changed
    (a different shape, dtype or constant than the one tuned, or a compiler change) lands here silently otherwise, and either
    runs on default tiles or leaves the library path in place while looking enabled."""
    key = (arch, variants[0].key, ran)
    if key in _untuned_seen:
        return
    _untuned_seen.add(key)
    outputs = tuple(variants[0].output_names)
    untuned.append((arch, outputs, rows, ran))
    if os.environ.get("FT_FUSION_QUIET", "0") != "1":
        import logging

        logging.getLogger("freetoken.fusion").warning(
            "fusion: no tuning for %s for the kernel writing %s (first seen at %d rows, key %s): %s. Run benchmarks/fusion_tune.py.",
            arch, ", ".join(outputs), rows, variants[0].key, ran)


def _resolve(v: CompiledGraph, entry: dict):
    """``(compiled, configs)`` an entry stands for: the variant itself, or its split-K derivative."""
    splits = entry.get("split_k")
    return (v.split(splits) if splits else v), [KernelConfig(*c) for c in entry["configs"]]


@functools.cache
def _best(arch: str, variants: tuple[CompiledGraph, ...], rows: int):
    hit = _nearest(arch, variants, rows)
    if hit is None:
        _note_untuned(arch, variants, rows, "the caller's default tiles run")
        return None
    entry, v, _ = hit
    return _resolve(v, entry)


@functools.cache
def _select(arch: str, variants: tuple[CompiledGraph, ...], rows: int, default_max_rows: int):
    hit = _nearest(arch, variants, rows, within=2.0)
    if hit is not None:
        entry, v, _ = hit
        library = entry.get("library_us")
        if library is not None and library < entry["us"] * 0.995:
            return None
        return _resolve(v, entry)
    if rows <= default_max_rows:
        _note_untuned(arch, variants, rows, "default tiles run")
        return "default"
    if not any(tuned_rows(arch, v) for v in variants):  # tuned at other sizes only is a decision, not an omission
        _note_untuned(arch, variants, rows, "the library path runs")
    return None


def select(variants: tuple[CompiledGraph, ...], rows: int, default_max_rows: int, default_configs,
           device_index: int | None = None):
    """``(compiled, configs)`` when the generated kernels should run at ``rows``, ``None`` when the library should.

    A tuned entry within 2x of ``rows`` decides (generated unless its recorded library time was faster); with none, the first
    variant and ``default_configs`` run up to ``default_max_rows``. ``default_configs`` may be a list or a callable of the variant."""
    choice = _select(device_arch(device_index), tuple(variants), rows, default_max_rows)
    if choice == "default":
        v = variants[0]
        return v, default_configs(v) if callable(default_configs) else default_configs
    return choice


def select_measured(compiled, rows: int, device_index: int | None = None, margin: float = 0.05):
    """Select only an exact row-count measurement that beats its recorded library time."""
    found = entry(device_arch(device_index), compiled, rows)
    if found is None:
        return None
    generated, library = found.get("us", float("inf")), found.get("library_us", float("inf"))
    if not (math.isfinite(generated) and math.isfinite(library) and 0 < generated < library * (1 - margin)):
        return None
    return _resolve(compiled, found)


def best(variants: tuple[CompiledGraph, ...], rows: int, device_index: int | None = None):
    """``(compiled, configs)`` of the fastest tuned variant for this GPU and row count, or ``None`` when nothing was tuned."""
    return _best(device_arch(device_index), tuple(variants), rows)


def _capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph


def time_us(fn, repeats: int = 100, trials: int = 3, *, batch: int = 1) -> float:
    """Median microseconds per call; ``batch`` amortizes host graph-submission overhead."""
    if min(repeats, trials, batch) < 1:
        raise ValueError("timing counts must be positive")
    def invoke():
        for _ in range(batch):
            fn()
    graph = _capture(invoke)
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(trials):
        for _ in range(3):
            graph.replay()
        start.record()
        for _ in range(repeats):
            graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1000 / (repeats * batch))
    return sorted(times)[len(times) // 2]


def _pow2_upto(lo: int, hi: int) -> list[int]:
    out, v = [], lo
    while v <= hi:
        out.append(v)
        v *= 2
    return out


def _space(b, rows: int) -> dict[str, list[int]]:
    """The launch parameters worth searching for one generated kernel."""
    if getattr(b, "native", False):
        return {"block_n": [1], "block_k": [512], "num_warps": [max(1, b.block_threads // b.warp_size)], "block_m": [None]}
    if b.chunk_size is not None:
        return {"block_k": _pow2_upto(32, max(32, 1 << (b.chunk_size - 1).bit_length())), "num_warps": [1, 2, 4],
                "block_m": _pow2_upto(1, min(16, 1 << (rows - 1).bit_length()))}
    if b.row_block is not None:
        space = {"num_warps": [1, 2, 4, 8], "block_m": _pow2_upto(1, min(16, 1 << (rows - 1).bit_length()))}
        if b.outer_size is not None:
            space = {"block_n": _pow2_upto(1, min(64, 1 << (b.outer_size - 1).bit_length())), **space}
        return space
    return {"block_k": _pow2_upto(32, min(4096, max(32, 1 << (b.k_size - 1).bit_length()))),
            "block_n": [n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n <= b.n_size and n % getattr(b, "n_multiple", 1) == 0],
            "num_warps": [1, 2, 4, 8]}


def _fits_budget(kernel, config, rows, warp_size, lane_budget):
    if getattr(kernel, "native", False):
        return True
    m = config.block_m or min(16, 1 << (rows - 1).bit_length())
    if kernel.row_block is not None or kernel.chunk_size is not None:
        elements = (kernel.row_block or config.block_k) * m * (config.block_n if kernel.outer_size else 1)
    else:
        elements = config.block_n * (config.block_m or (1 << (rows - 1).bit_length())) * config.block_k
    return elements <= lane_budget * config.num_warps * warp_size


def minimum_configs(compiled, rows):
    """Small validation tiles that fit the same resource bound as the search."""
    warp_size = torch.cuda.get_device_properties(torch.cuda.current_device()).warp_size
    budget = int(os.environ.get("FT_FUSION_TUNE_LANE_BUDGET", "128"))
    result = []
    for kernel in compiled.built:
        config = KernelConfig()
        space = _space(kernel, rows)
        for name, values in space.items():
            setattr(config, name, min(values))
        for warps in space.get("num_warps", [config.num_warps]):
            config.num_warps = warps
            if _fits_budget(kernel, config, rows, warp_size, budget):
                break
        else:
            raise Unsupported("no bounded validation tile fits this row count")
        result.append(config)
    return result


def tune_variant(compiled: CompiledGraph, feeds: list[dict], start: list[KernelConfig] | None = None,
                 rounds: int = 2, log=None, *, batch: int = 1) -> tuple[list[KernelConfig], float]:
    """Coordinate descent over each kernel's parameters; ``feeds`` rotate (several copies of the weights, so they stream from DRAM)."""
    from .ir import ROWS

    row_input = next(n.attr["name"] for n in compiled.plan.graph.live() if n.op == "input" and ROWS in n.axes)
    rows = feeds[0][row_input].shape[0]
    warp_size = torch.cuda.get_device_properties(feeds[0][row_input].device).warp_size
    lane_budget = int(os.environ.get("FT_FUSION_TUNE_LANE_BUDGET", "128"))
    configs = [replace(c) for c in (start or [KernelConfig() for _ in compiled.built])]
    for b, c in zip(compiled.built, configs):  # clamp the start into each kernel's space
        for name, values in _space(b, rows).items():
            if getattr(c, name) not in values:
                current = getattr(c, name)
                setattr(c, name, max(values) if current is None else min(values, key=lambda v: abs(v - current)))

    def run(cfgs):
        for b, cfg in zip(compiled.built, cfgs):
            if not _fits_budget(b, cfg, rows, warp_size, lane_budget):
                return float("inf")
        try:
            return time_us(lambda: [compiled(f, cfgs) for f in feeds], batch=batch) / len(feeds)
        except Exception as exc:  # a tile the compiler or the GPU rejects is just not a candidate
            if log:
                log(f"    rejected {[(c.block_n, c.block_k, c.num_warps) for c in cfgs]}: {type(exc).__name__}")
            return float("inf")

    best_us = run(configs)
    for _ in range(rounds):
        improved = False
        for i, b in enumerate(compiled.built):
            for name, values in _space(b, rows).items():
                for v in values:
                    if v == getattr(configs[i], name):
                        continue
                    trial = [replace(c) for c in configs]
                    setattr(trial[i], name, v)
                    us = run(trial)
                    if us < best_us * 0.995:  # ignore differences inside timer noise
                        best_us, configs, improved = us, trial, True
        if not improved:
            break
    return configs, run(configs)


def split_counts() -> tuple[int, ...]:
    value = os.environ.get("FT_FUSION_SPLIT_K", "4,8,16")
    return () if value in ("", "0") else tuple(int(s) for s in value.split(","))


def tune(variants: dict[str, CompiledGraph], feeds: list[dict], rows: int, starts: dict[str, list[KernelConfig]] | None = None,
         save: bool = True, log=print, splits: tuple[int, ...] | None = None) -> tuple[str, list[KernelConfig], float]:
    """Tune every variant and its split-K derivatives (``splits``, default ``split_counts()``), record the best of each variant's
    family under its own key, and return ``(name, configs, us)`` of the fastest. A derivative that wins is added to ``variants``
    under its name (``"<variant>, split-K <n>"``)."""
    results = {}
    for name, compiled in list(variants.items()):
        configs, us = tune_variant(compiled, feeds, (starts or {}).get(name), log=log)
        results[name] = (configs, us)
        if log:
            log(f"  {name}: {us:.2f} us with {[(c.block_n, c.block_k, c.num_warps) for c in configs]}")
        family = (None, configs, us)
        for s in (split_counts() if splits is None else splits):
            try:
                derived = compiled.split(s)
            except Unsupported:
                break  # nothing deep enough to split: no count will do
            dconfigs, dus = tune_variant(derived, feeds, log=log)
            if log:
                log(f"  {name}, split-K {s}: {dus:.2f} us with {[(c.block_n, c.block_k, c.num_warps) for c in dconfigs]}")
            if dus < family[2] * 0.99:
                family = (s, dconfigs, dus)
        if family[0] is not None:
            dname = f"{name}, split-K {family[0]}"
            variants[dname] = compiled.split(family[0])
            results[dname] = family[1:]
        if save and math.isfinite(family[2]):
            record(compiled, rows, family[1], family[2], split_k=family[0])
    if not any(math.isfinite(us) for _, us in results.values()):
        raise Unsupported("no generated configuration passed the tuning search")
    name = min(results, key=lambda n: results[n][1])
    return name, *results[name]


@dataclass
class TunedChoice:
    compiled: CompiledGraph
    configs: list[KernelConfig]
    fallback: object
    generated_us: float
    fallback_us: float

    @property
    def backend(self) -> str:
        return "generated" if self.generated_us <= self.fallback_us * 1.005 else "fallback"

    def __call__(self, inputs):
        return self.compiled(inputs, self.configs) if self.backend == "generated" else self.fallback(inputs)


def choose_with_fallback(compiled: CompiledGraph, feeds: list[dict], fallback) -> TunedChoice:
    """Offline selection against a same-contract library callable; retain the faster path.

    Both callables take an input dictionary and return the graph's named outputs.
    Keep one choice per graph shape, row count and GPU; this never tunes in serving.
    """
    batch = max(1, 64 // len(feeds)) if not any(n.op == "scatter" for n in compiled.plan.graph.live()) else 1
    configs, generated_us = tune_variant(compiled, feeds, batch=batch)
    fallback_us = time_us(lambda: [fallback(feed) for feed in feeds], batch=batch) / len(feeds)
    return TunedChoice(compiled, configs, fallback, generated_us, fallback_us)


def _write(table: dict) -> None:
    _PATH.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    for cached in (_table, _rows_tuned, _best, _select):
        cached.cache_clear()


def record(compiled: CompiledGraph, rows: int, configs: list[KernelConfig], us: float, split_k: int | None = None) -> None:
    """``split_k``: the configs and time are the variant's split-K derivative's (``CompiledGraph.split``)."""
    table = json.loads(_PATH.read_text()) if _PATH.exists() else {}
    entry = table.get(_entry_key(device_arch(), compiled, rows), {})
    entry.update({"configs": [[c.block_n, c.block_k, c.num_warps, c.block_m] for c in configs], "us": round(us, 2)})
    if split_k:
        entry["split_k"] = split_k
    else:
        entry.pop("split_k", None)
    table[_entry_key(device_arch(), compiled, rows)] = entry
    _write(table)


def record_library(variants, rows: int, library_us: float) -> None:
    """Note the library path's time at ``rows`` on every recorded variant, for ``select``."""
    table = json.loads(_PATH.read_text()) if _PATH.exists() else {}
    for v in variants:
        key = _entry_key(device_arch(), v, rows)
        if key in table:
            table[key]["library_us"] = round(library_us, 2)
    _write(table)


__all__ = ["TunedChoice", "best", "choose_with_fallback", "device_arch", "record", "record_library", "minimum_configs", "select", "select_measured", "time_us", "tune",
           "tune_variant"]
