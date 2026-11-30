"""Launch settings for hand-written kernels, searched and stored the way generated kernels' tiles are.

A generated kernel gets its tiles from ``tuned.json``; a hand-written kernel usually carries a table of launch settings somebody
measured on one GPU (the sparse attention kernel's came from a GB300). This module gives such a kernel the same treatment without
rewriting it as a graph: it declares what can be chosen at launch (tile widths, split counts, warps, pipeline stages, or a
compile-time variant of its own), ``search`` finds the fastest choice on this GPU by timing captured graphs, and ``lookup`` returns
it at run time.

Entries live in the same file, keyed ``arch|lib:<name>:<source hash>:<shape>|rows``. The hash is of the kernel's source, so an
edit to the kernel drops its tuning instead of applying settings measured on different code. ``lookup`` returns ``None`` when
nothing was measured within 2x of the row count, and the kernel then uses its own defaults.

Searching compiles a kernel per candidate, so it never runs while serving: ``benchmarks/fusion_tune.py`` does it.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from dataclasses import dataclass

from . import tune


@dataclass(frozen=True)
class Tunable:
    """A hand-written kernel's launch: ``sources`` are the Triton functions (or source strings) whose text identifies it."""

    name: str
    sources: tuple = ()

    @functools.cached_property
    def version(self) -> str:
        import inspect

        text = "\n".join(s if isinstance(s, str) else getattr(s, "src", None) or inspect.getsource(s) for s in self.sources)
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def key(self, shape: tuple) -> str:
        return f"lib:{self.name}:{self.version}:{'x'.join(str(s) for s in shape)}"


untuned: list[tuple[str, str, tuple, int]] = []  # (arch, kernel, shape, first row count seen)


@functools.cache
def _lookup(arch: str, key: str, rows: int, within: float):
    tuned = tune._rows_tuned(arch, key)
    if not tuned:
        return None
    r = min(tuned, key=lambda r: (abs(math.log(r / rows)), r < rows))
    if max(r, rows) / min(r, rows) > within:
        return None
    return dict(tuned[r]["params"])


_misses_seen: set = set()


def _record_miss(arch: str, name: str, shape: tuple, rows: int) -> None:
    """``FT_FUSION_MISSES=path``: append every (kernel, shape, row count) that ran without a measurement, one JSON line each, for
    ``benchmarks/fusion_tune.py --misses path`` to tune. A server run on a new model or GPU then says exactly what to measure."""
    path = os.environ.get("FT_FUSION_MISSES")
    key = (arch, name, shape, rows)
    if not path or key in _misses_seen:
        return
    _misses_seen.add(key)
    try:
        with open(path, "a") as handle:
            handle.write(json.dumps({"arch": arch, "kernel": name, "shape": list(shape), "rows": rows}) + "\n")
    except OSError:  # a diagnostic: never fail a launch over it
        pass


@functools.cache
def _note_untuned(arch: str, name: str, shape: tuple, rows: int) -> None:
    untuned.append((arch, name, shape, rows))
    if os.environ.get("FT_FUSION_QUIET", "0") != "1":
        import logging

        logging.getLogger("freetoken.fusion").warning(
            "fusion: no tuning for %s for the %s kernel at shape %s (first seen at %d rows): its built-in launch settings run. "
            "Run benchmarks/fusion_tune.py.", arch, name, "x".join(str(s) for s in shape), rows)


def lookup(tunable: Tunable, shape: tuple, rows: int, device_index: int | None = None, *, within: float = 2.0,
           warn_up_to: int = 0) -> dict | None:
    """The tuned launch settings of ``tunable`` at ``shape`` for this GPU, from the measured row count nearest ``rows`` (within a
    ratio of ``within``), or ``None``. Up to ``warn_up_to`` rows a miss is reported once, since those sizes are expected to be
    tuned."""
    arch = _arch(device_index)
    found = _lookup(arch, tunable.key(tuple(shape)), rows, within)
    if found is None and rows <= warn_up_to:
        _note_untuned(arch, tunable.name, tuple(shape), 1 << (rows - 1).bit_length())
        _record_miss(arch, tunable.name, tuple(shape), rows)
    return found


@functools.cache
def _arch(device_index: int | None) -> str:
    return tune.device_arch(device_index)


def search(tunable: Tunable, shape: tuple, rows: int, run, space: dict[str, list], start: dict, *, rounds: int = 2,
           save: bool = True, log=print, repeats: int = 100, check=None, calls: int = 1) -> tuple[dict, float, float]:
    """Coordinate descent over ``space`` from ``start``: ``run(params)`` launches the kernel once. Returns
    ``(params, microseconds, microseconds at start)`` and records them. ``check(params)`` may reject a candidate (return False)
    before it is timed, for example when its result is not within rounding of the start's. ``calls`` is how many launches one
    ``run`` makes (several layers' worth, on separate buffers, keeps the data cold): times are per launch."""

    def measure(params):
        try:
            if check is not None and not check(params):
                if log:
                    log(f"    rejected {params}: failed the check")
                return float("inf")
            return tune.time_us(lambda: run(params), repeats=repeats) / calls
        except Exception as exc:  # a setting the compiler or the GPU rejects is just not a candidate
            if log:
                log(f"    rejected {params}: {type(exc).__name__}")
            return float("inf")

    params = dict(start)
    start_us = best_us = measure(params)
    if log:
        log(f"    built-in {params}: {start_us:.1f} us")
    if not math.isfinite(start_us):
        raise RuntimeError(f"{tunable.name}: the starting launch settings do not run")
    for _ in range(rounds):
        improved = False
        for name, values in space.items():
            for value in values:
                if value == params[name]:
                    continue
                trial = {**params, name: value}
                us = measure(trial)
                if log:
                    log(f"    {name}={value}: {us:.1f} us" + ("  (kept)" if us < best_us * 0.99 else ""))
                if us < best_us * 0.99:  # ignore differences inside timer noise
                    best_us, params, improved = us, trial, True
        if not improved:
            break
    best_us = min(best_us, measure(params))
    start_us = min(start_us, measure(dict(start)))
    if save:
        record(tunable, shape, rows, params, best_us, start_us)
    return params, best_us, start_us


def record(tunable: Tunable, shape: tuple, rows: int, params: dict, us: float, default_us: float | None = None) -> None:
    path = tune._PATH
    table = json.loads(path.read_text()) if path.exists() else {}
    entry = {"params": params, "us": round(us, 2)}
    if default_us is not None:
        entry["default_us"] = round(default_us, 2)
    table[f"{tune.device_arch()}|{tunable.key(tuple(shape))}|{rows}"] = entry
    tune._write(table)
    _lookup.cache_clear()
