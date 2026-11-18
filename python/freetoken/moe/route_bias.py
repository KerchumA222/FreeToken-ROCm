"""Selection-only bias toward experts that are cheap to run.

``FT_ROUTE_BIAS`` favours experts resident in the GPU cache for decode-sized batches (up to eight rows);
``FT_ROUTE_BIAS_PREFILL`` does the same for larger batches. ``FT_ROUTE_BIAS_HOST`` favours experts held in
the disk tier's pinned host pool (a miss there is a disk read) for decode-sized batches. All are zero by
default. The margins add to the scores the router selects on, so their scale is the router's: logits for
softmax routers, sigmoid probabilities for sigmoid routers. Routing weights are never biased.

``FT_ROUTE_PREFER_MAP=path`` names a JSON file ``{"layers": {"0": [expert ids], ...}}`` of experts to favour, and
``FT_ROUTE_BIAS_PREFER`` (decode-sized batches) / ``FT_ROUTE_BIAS_PREFER_PREFILL`` (larger ones) is the margin they get. The
use is running a full model with the experts a pruned variant kept: the margin sets how far the router may stray from them
(0 is the full model, a large one is the pruned model), and the disk tier prefills its host pool with them first.
"""

from __future__ import annotations

import functools
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_ROUTE_BIAS = float(os.environ.get("FT_ROUTE_BIAS", "0") or 0)
_PREFILL_BIAS = float(os.environ.get("FT_ROUTE_BIAS_PREFILL", "0") or 0)
_HOST_BIAS = float(os.environ.get("FT_ROUTE_BIAS_HOST", "0") or 0)
_PREFER_BIAS = float(os.environ.get("FT_ROUTE_BIAS_PREFER", "0") or 0)
_PREFER_PREFILL = float(os.environ.get("FT_ROUTE_BIAS_PREFER_PREFILL", "0") or 0)
_PREFER_MAP = os.environ.get("FT_ROUTE_PREFER_MAP", "")
_DECODE_MAX_ROWS = 8
exact_routing_enabled = ContextVar("exact_routing_enabled", default=False)


@contextmanager
def exact_routing():
    """Ignore cache-aware routing approximations for this eager forward."""
    token = exact_routing_enabled.set(True)
    try:
        yield
    finally:
        exact_routing_enabled.reset(token)


@functools.cache
def preferred_experts() -> dict[int, tuple[int, ...]]:
    """Layer -> favoured expert ids from ``FT_ROUTE_PREFER_MAP``; empty when no map is set."""
    if not _PREFER_MAP:
        return {}
    with open(_PREFER_MAP) as handle:
        data = json.load(handle)
    return {int(layer): tuple(ids) for layer, ids in data.get("layers", data).items()}


_prefer_rows: dict[tuple[int, str, int], torch.Tensor] = {}


def _prefer_row(layer_id: int, num_experts: int, device: torch.device) -> torch.Tensor | None:
    """1.0 for each favoured expert of the layer, 0.0 elsewhere, built once per layer and device (so a graph capture's warm-up
    pass makes it before the capture needs it); ``None`` for a layer the map does not list."""
    key = (layer_id, str(device), num_experts)
    row = _prefer_rows.get(key)
    if row is None:
        ids = preferred_experts().get(layer_id)
        if ids is None:
            return None
        row = torch.zeros(num_experts, dtype=torch.float32)
        row[list(ids)] = 1.0
        row = _prefer_rows[key] = row.to(device)
    return row


_STATS = os.environ.get("FT_ROUTE_PREFER_STATS", "0") == "1"
_outside: dict[str, torch.Tensor] = {}


def note_routes(experts, topk_ids: torch.Tensor) -> None:
    """``FT_ROUTE_PREFER_STATS=1``: count (on the device, so graphs can replay it) the selected routes that are not favoured."""
    if not _STATS or not _PREFER_MAP or experts.layer_id is None:
        return
    row = _prefer_row(experts.layer_id, experts.num_experts, topk_ids.device)
    if row is None:
        return
    counts = _outside.get(str(topk_ids.device))
    if counts is None:
        counts = _outside[str(topk_ids.device)] = torch.zeros(2, dtype=torch.int64, device=topk_ids.device)
    counts[0] += (row[topk_ids.long()] == 0).sum()
    counts[1] += topk_ids.numel()


def take_outside_stats() -> tuple[int, int] | None:
    """(routes outside the favoured set, routes) since the last call, or ``None`` when the counter is off."""
    if not _STATS or not _outside:
        return None
    total = [0, 0]
    for counts in _outside.values():
        out, n = (int(v) for v in counts.tolist())
        counts.zero_()
        total[0] += out
        total[1] += n
    return total[0], total[1]


def active() -> bool:
    """Whether any of the biases is set."""
    return bool(_ROUTE_BIAS or _PREFILL_BIAS or _HOST_BIAS or (_PREFER_MAP and (_PREFER_BIAS or _PREFER_PREFILL))) and not exact_routing_enabled.get()


def selection_bias(experts, num_rows: int, device: torch.device) -> torch.Tensor | None:
    """Return per-expert score offsets for the current layer, or ``None`` when disabled."""
    if exact_routing_enabled.get():
        return None
    decode = num_rows <= _DECODE_MAX_ROWS
    margin = _ROUTE_BIAS if decode else _PREFILL_BIAS
    host_margin = _HOST_BIAS if decode else 0.0
    prefer_margin = (_PREFER_BIAS if decode else _PREFER_PREFILL) if _PREFER_MAP else 0.0
    cache = getattr(experts, "offload_cache", None)
    if (not margin and not host_margin and not prefer_margin) or (cache is None and (margin or host_margin)):
        return None

    layer_id = experts.layer_id
    bias = None
    if prefer_margin and layer_id is not None and layer_id >= 0:
        row = _prefer_row(layer_id, experts.num_experts, device)
        if row is not None:
            bias = row * prefer_margin
    if not margin and not host_margin:
        return bias
    slot_for_id = cache.slot_for_id
    if layer_id < 0 or layer_id >= slot_for_id.shape[0]:
        return bias
    if margin:
        resident = (slot_for_id[layer_id] >= 0).to(device=device, dtype=torch.float32) * margin
        bias = resident if bias is None else bias + resident
    host_tier = getattr(cache, "host_tier", None)
    if host_margin and host_tier is not None:
        resident = host_tier.resident[layer_id]
        if resident.is_pinned():
            # pinned residency is the graph disk tier's: the copy is a graph node that reads it at replay, after the earlier layers' admissions
            host = resident.to(device, non_blocking=True).to(torch.float32) * host_margin
        else:
            host = resident.to(device=device, dtype=torch.float32) * host_margin
        bias = host if bias is None else bias + host
    return bias


def fused_terms(experts, num_rows: int):
    """``selection_bias`` as the router kernel's ``cache_terms`` -- ``(slot_row, margin, held_row, host_margin)`` -- so the bias is
    built inside the kernel, or ``None`` when it is off or its host row is not pinned (the copy there is the graph tier's)."""
    if exact_routing_enabled.get() or (_PREFER_MAP and (_PREFER_BIAS or _PREFER_PREFILL)):
        return None  # a preference margin is only built by selection_bias
    decode = num_rows <= _DECODE_MAX_ROWS
    margin = _ROUTE_BIAS if decode else _PREFILL_BIAS
    host_margin = _HOST_BIAS if decode else 0.0
    cache = getattr(experts, "offload_cache", None)
    if (not margin and not host_margin) or cache is None:
        return None
    layer_id = experts.layer_id
    slot_for_id = cache.slot_for_id
    if layer_id < 0 or layer_id >= slot_for_id.shape[0] or not slot_for_id.is_cuda:
        return None
    held = None
    host_tier = getattr(cache, "host_tier", None)
    if host_margin and host_tier is not None:
        resident = host_tier.resident[layer_id]
        if not resident.is_pinned():
            return None
        held = resident.view(torch.int8)
    return (slot_for_id[layer_id] if margin else None), margin, held, host_margin
