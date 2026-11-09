"""Opt-in JSONL probe of prefill cache disruption (``FT_CACHE_PROBE=<path>``).

Prefill stages each layer's experts in slots it borrows from the GPU expert cache. This answers how much resident cache a prefill
chunk destroys that way and how much of it comes back during the decode that follows; unlike ``FT_CACHE_TRACE`` it can run with
CUDA graphs. Events:

``geometry``     once per cache: the slots the two staging buffers borrow and their expert bytes.
``prefill``      once per chunk, before its first staging: the borrowed slots that still held an expert (the destruction).
``prefill_end``  after the chunk's last layer: what the borrowed slots and the cache hold.
``step``         sampled decode / verify forwards: the LRU misses since the previous sample (the kernel's own counters), the bytes
                 they moved, how many destroyed experts are resident again, and the tokens committed in between.

Sampling reads the counters back, so never read serving latency off a probed run.
"""

from __future__ import annotations

import atexit
import json
import os
import time
from typing import Any

PROBE_ENV = "FT_CACHE_PROBE"
# decode forwards to sample: every one up to the transient window, then sparsely
TRANSIENT_STEPS = 32
STEADY_EVERY = 16

_path = os.environ.get(PROBE_ENV, "").strip()
_enabled = bool(_path)

_file = None
_geometry: dict[int, dict] = {}
_state: dict[int, dict] = {}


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
    # wall clock joins these events to the client's case windows; the chunk index cannot tell one prompt's chunks from the next's
    row.setdefault("t", time.time())
    _handle().write(json.dumps(row, separators=(",", ":")) + "\n")


def _slot_ids(sel, cache_size: int) -> list[int]:
    if isinstance(sel, slice):
        return list(range(*sel.indices(cache_size)))
    return [int(x) for x in sel.tolist()]


def geometry(cache: Any) -> dict | None:
    """Record the borrowed slot sets and the expert bytes behind each slot, once per cache."""
    if not _enabled:
        return None
    known = _geometry.get(id(cache))
    if known is not None or not getattr(cache, "_inval", None):
        return known
    layout_bytes = [sum(int(r) for r in rows) for rows in cache._row_bytes]
    slot_bytes: list[int] = []
    for p, size in enumerate(cache.pool_sizes):
        layers = [layer for layer in range(cache.num_layers) if cache.pool_of_layer[layer] == p]
        slot_bytes += [layout_bytes[cache.layer_layout[layers[0]]] if layers else 0] * int(size)
    borrowed = [_slot_ids(cache._inval[b], cache.cache_size) for b in range(2)]
    union = sorted({s for b in borrowed for s in b})
    known = {"slot_bytes": slot_bytes, "union": union, "layer_bytes": [layout_bytes[g] for g in cache.layer_layout]}
    _geometry[id(cache)] = known
    # the kernel accumulates its miss counters inside its own launch (graph-safe) once asked to
    cache.collect_stats = True
    _write({
        "kind": "geometry",
        "cache": [int(cache.num_layers), int(cache.num_experts)],
        "pool_sizes": [int(s) for s in cache.pool_sizes],
        "layer_bytes": known["layer_bytes"],
        "slots_total": len(slot_bytes),
        "slot_bytes_total": sum(slot_bytes),
        "borrowed_slot_count": [len(b) for b in borrowed],
        "borrowed_bytes": [sum(slot_bytes[s] for s in b) for b in borrowed],
        "borrowed_union_slots": len(union),
        "borrowed_union_bytes": sum(slot_bytes[s] for s in union),
    })
    return known


def _state_for(cache: Any) -> dict:
    return _state.setdefault(id(cache), {"chunk": 0, "decode_forward": 0, "prev_miss": None, "prev_tokens": None, "destroyed": None, "destroyed_bytes": 0})


def _miss_counts(cache: Any) -> list[int]:
    from flashlib.kernels.slot_cache import Stat

    return cache.lru_stats[:, Stat.MISS].to("cpu").tolist()


def prefill_begin(cache: Any) -> None:
    """Snapshot the borrowed slots before a chunk's first staging takes them."""
    if not _enabled:
        return
    import torch

    known = geometry(cache)
    if known is None:
        return
    st = _state_for(cache)
    slots = known["union"]
    flat_ids = cache.id_of_slot.index_select(0, torch.tensor(slots, dtype=torch.long, device=cache.device)).to("cpu").tolist() if slots else []
    occupied = [(s, e) for s, e in zip(slots, flat_ids) if e >= 0]
    per_layer: dict[int, int] = {}
    for _, e in occupied:
        per_layer[e // cache.num_experts] = per_layer.get(e // cache.num_experts, 0) + 1
    st["chunk"] += 1
    # a prefill ends the decode window; the miss counters are cumulative, so the next sample's baseline is here
    st["decode_forward"] = 0
    st["prev_miss"] = _miss_counts(cache)
    st["prev_tokens"] = None
    # slot ids are reused by the decode that follows; the flat expert id is the identity
    st["destroyed"] = torch.tensor([e for _, e in occupied], dtype=torch.long, device=cache.device)
    st["destroyed_bytes"] = sum(known["slot_bytes"][s] for s, _ in occupied)
    _write({
        "kind": "prefill",
        "chunk": st["chunk"],
        "borrowed_slots": len(slots),
        "occupied_slots": len(occupied),
        "occupied_bytes": st["destroyed_bytes"],
        "occupied_layers": {str(k): v for k, v in sorted(per_layer.items())},
        "cache_live_slots": int((cache.slot_for_id >= 0).sum()),
    })


def prefill_end(cache: Any) -> None:
    if not _enabled:
        return
    known = _geometry.get(id(cache))
    if known is None:
        return
    import torch

    slots = known["union"]
    borrowed = cache.id_of_slot[torch.tensor(slots, dtype=torch.long, device=cache.device)] if slots else torch.zeros(0)
    _write({
        "kind": "prefill_end",
        "chunk": _state_for(cache)["chunk"],
        "occupied_slots": int((borrowed >= 0).sum()),
        "cache_live_slots": int((cache.slot_for_id >= 0).sum()),
    })


def step(cache: Any, batch: Any) -> None:
    """Sample one decode / verify forward (skips prefill and graph capture)."""
    if not _enabled or cache is None or getattr(batch, "is_prefill", False):
        return
    import torch

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    if id(cache) not in _geometry:
        return
    st = _state_for(cache)
    if not st["chunk"]:
        return  # nothing prefilled yet: a cold cache is not this probe's subject
    st["decode_forward"] += 1
    n = st["decode_forward"]
    if n > TRANSIENT_STEPS and n % STEADY_EVERY:
        return
    miss = _miss_counts(cache)
    tokens = sum(int(getattr(req, "cached_len", 0)) for req in getattr(batch, "reqs", ()))
    prev = st["prev_miss"]
    delta = miss if prev is None else [a - b for a, b in zip(miss, prev)]
    # the first sample after a prefill has no token baseline
    tokens_out = 0 if st["prev_tokens"] is None else tokens - st["prev_tokens"]
    st["prev_miss"], st["prev_tokens"] = miss, tokens
    layer_bytes = _geometry[id(cache)]["layer_bytes"]
    destroyed = st["destroyed"]
    resident = int((cache.slot_for_id.view(-1).index_select(0, destroyed) >= 0).sum()) if destroyed is not None and destroyed.numel() else 0
    _write({
        "kind": "step",
        "chunk": st["chunk"],
        "decode_forward": n,
        "rows": int(getattr(batch, "size", 0)),
        "verify": getattr(batch, "spec", None) is not None,
        "tokens": tokens_out,
        "miss": delta,
        "miss_total": sum(delta),
        "bytes": sum(d * layer_bytes[layer] for layer, d in enumerate(delta)),
        "destroyed": 0 if destroyed is None else int(destroyed.numel()),
        "destroyed_bytes": st["destroyed_bytes"],
        "destroyed_resident": resident,
        "cache_live_slots": int((cache.slot_for_id >= 0).sum()),
    })
