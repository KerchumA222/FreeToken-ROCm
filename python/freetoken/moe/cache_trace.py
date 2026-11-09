"""Opt-in JSONL trace of GPU expert-cache accesses (``FT_CACHE_TRACE=<path>``).

Taken at ``ensure_experts``, after routing (and the resident bias) and before the kernel rewrites the ids to slots, so the ids are the
ones the cache serves, with the per-call hit mask and the pool that served them: real cache outcomes for an offline allocation replay.
It reads the slot map back once per layer and forward, so it is for eager capture runs only (a graph replay never reaches this path).
"""

from __future__ import annotations

import atexit
import json
import os
from typing import Any

TRACE_ENV = "FT_CACHE_TRACE"

_path = os.environ.get(TRACE_ENV, "").strip()
_enabled = bool(_path)
_file = None
_header_written: set[int] = set()
_forward: dict[int, int] = {}


def enabled() -> bool:
    return _enabled


def _handle():
    global _file
    if _file is None:
        _file = open(_path, "a", buffering=1)
        atexit.register(_close)
    return _file


def _close() -> None:
    global _file
    if _file is not None:
        _file.close()
        _file = None


def _write(row: dict) -> None:
    _handle().write(json.dumps(row, separators=(",", ":")) + "\n")


def write_header(cache: Any) -> None:
    """One cache's geometry, once: its pools (slots, layers, expert bytes per slot) and each layer's pool."""
    if not _enabled or id(cache) in _header_written:
        return
    _header_written.add(id(cache))
    layout_bytes = [sum(int(r) for r in rows) for rows in cache._row_bytes]
    pools = []
    for p, size in enumerate(cache.pool_sizes):
        layers = [layer for layer in range(cache.num_layers) if cache.pool_of_layer[layer] == p]
        pools.append({"slots": int(size), "layers": layers, "nbytes": layout_bytes[cache.layer_layout[layers[0]]] if layers else 0})
    _write({
        "kind": "header",
        "cache": [int(cache.num_layers), int(cache.num_experts)],
        "banks": list(cache.bank_schema),
        "pools": pools,
        "layer_pool": [int(cache.pool_of_layer[layer]) for layer in range(cache.num_layers)],
        "layer_nbytes": [layout_bytes[g] for g in cache.layer_layout],
    })


def record(cache: Any, layer_id: int, ids, hit) -> None:
    """Append one ``ensure_experts`` call; ``ids`` / ``hit`` are host sequences. Layer 0 starts a new forward."""
    if not _enabled:
        return
    write_header(cache)
    if layer_id == 0:
        _forward[id(cache)] = _forward.get(id(cache), -1) + 1
    _write({
        "kind": "call",
        "forward": _forward.get(id(cache), 0),
        "layer": int(layer_id),
        "pool": int(cache.pool_of_layer[layer_id]),
        "ids": [int(x) for x in ids],
        "hit": [1 if x else 0 for x in hit],
    })


def record_invalidate(cache: Any, buffer_id: int, ids) -> None:
    """The flat ids (``layer * num_experts + expert``) a prefill staging buffer took out of the cache."""
    if not _enabled:
        return
    write_header(cache)
    _write({"kind": "invalidate", "buffer": int(buffer_id), "ids": [int(x) for x in ids]})
