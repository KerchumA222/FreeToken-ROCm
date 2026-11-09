"""Opt-in JSONL capture of the real expert copy plans (``FT_COPY_PLAN_TRACE=<path>``).

``cache_trace`` records what the slot cache held; it cannot reconstruct a copy plan, because ``evict_slots`` / ``src_indices`` are
produced on the device by the LRU kernel (and the disk tier's admission) and overwritten every layer. This records the index
tensors ``copy_missing`` hands the multi-bank gather, with the geometry it is called with (bank base addresses, row bytes), one line
per launch, and the row counts of the disk-tier prefill staging. Readback is synchronous: capture with eager decode; nothing is
recorded while a stream is being captured.
"""

from __future__ import annotations

import atexit
import json
import os

import torch

TRACE_ENV = "FT_COPY_PLAN_TRACE"
LIMIT_ENV = "FT_COPY_PLAN_TRACE_MAX_CALLS"

_path = os.environ.get(TRACE_ENV, "").strip()
_enabled = bool(_path)
_limit = int(os.environ.get(LIMIT_ENV, "200000") or 200000)
_file = None
_calls = 0
_headers: dict[int, int] = {}


def enabled() -> bool:
    return _enabled


def _handle():
    global _file
    if _file is None:
        _file = open(_path, "w", buffering=1)
        atexit.register(_close)
    return _file


def _close() -> None:
    global _file
    if _file is not None:
        _file.close()
        _file = None


def _capturing() -> bool:
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _write(row: dict) -> None:
    _handle().write(json.dumps(row, separators=(",", ":")) + "\n")


def write_header(cache) -> None:
    """One cache's static copy geometry, per layer: its pool, the pool's bank bases, the layer's source bases and row bytes."""
    if not _enabled or id(cache) in _headers or getattr(cache, "_copy_feat_bytes", None) is None:
        return
    _headers[id(cache)] = len(_headers)
    layers = []
    for layer in range(cache.num_layers):
        pool = cache.pool_of_layer[layer]
        layers.append({
            "pool": int(pool),
            "dst_ptrs": [int(x) for x in cache._copy_dst_ptrs_pool[pool].tolist()],
            "src_ptrs": [int(x) for x in cache._copy_src_ptrs[layer].tolist()],
            "feat": [int(x) for x in cache._copy_feat_bytes[cache.layer_layout[layer]].tolist()],
        })
    _write({
        "kind": "header",
        "cache_index": _headers[id(cache)],
        "cache": [int(cache.num_layers), int(cache.num_experts)],
        "banks": list(cache.bank_schema),
        "pool_sizes": [int(s) for s in cache.pool_sizes],
        "arena_bytes": [int(t.numel() * t.element_size()) for _, t in cache.banks],
        "layers": layers,
    })


def record_plan(cache, layer_id: int, phase: str, dst: torch.Tensor, src: torch.Tensor, n_tensor: torch.Tensor) -> None:
    """One multi-bank launch: its destination slots and source rows; ``n_tensor`` is the device miss count."""
    global _calls
    if not _enabled or _calls >= _limit or _capturing():
        return
    write_header(cache)
    n = int(n_tensor.reshape(-1)[0].item())
    _calls += 1
    _write({
        "kind": "plan",
        "call": _calls,
        "cache_index": _headers.get(id(cache), 0),
        "layer": int(layer_id),
        "phase": phase,
        "n": n,
        "dst": [int(x) for x in dst[:n].tolist()],
        "src": [int(x) for x in src[:n].tolist()],
    })


def record_counts(cache, layer_id: int, phase: str, **fields) -> None:
    """A copy that is not the multi-bank gather, by row count only."""
    global _calls
    if not _enabled or _calls >= _limit:
        return
    write_header(cache)
    _calls += 1
    row = {"kind": "counts", "call": _calls, "cache_index": _headers.get(id(cache), 0), "layer": int(layer_id), "phase": phase}
    row.update({k: int(v) for k, v in fields.items()})
    _write(row)
