"""Selection-only bias toward experts that are cheap to run.

``FT_ROUTE_BIAS`` favours experts resident in the GPU cache for decode-sized batches (up to eight rows);
``FT_ROUTE_BIAS_PREFILL`` does the same for larger batches. ``FT_ROUTE_BIAS_HOST`` favours experts held in
the disk tier's pinned host pool (a miss there is a disk read) for decode-sized batches. All are zero by
default. The margins add to the scores the router selects on, so their scale is the router's: logits for
softmax routers, sigmoid probabilities for sigmoid routers. Routing weights are never biased.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_ROUTE_BIAS = float(os.environ.get("FT_ROUTE_BIAS", "0") or 0)
_PREFILL_BIAS = float(os.environ.get("FT_ROUTE_BIAS_PREFILL", "0") or 0)
_HOST_BIAS = float(os.environ.get("FT_ROUTE_BIAS_HOST", "0") or 0)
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


def active() -> bool:
    """Whether any of the three biases is set."""
    return bool(_ROUTE_BIAS or _PREFILL_BIAS or _HOST_BIAS) and not exact_routing_enabled.get()


def selection_bias(experts, num_rows: int, device: torch.device) -> torch.Tensor | None:
    """Return per-expert score offsets for the current layer, or ``None`` when disabled."""
    if exact_routing_enabled.get():
        return None
    decode = num_rows <= _DECODE_MAX_ROWS
    margin = _ROUTE_BIAS if decode else _PREFILL_BIAS
    host_margin = _HOST_BIAS if decode else 0.0
    cache = getattr(experts, "offload_cache", None)
    if (not margin and not host_margin) or cache is None:
        return None

    layer_id = experts.layer_id
    slot_for_id = cache.slot_for_id
    if layer_id < 0 or layer_id >= slot_for_id.shape[0]:
        return None
    bias = None
    if margin:
        bias = (slot_for_id[layer_id] >= 0).to(device=device, dtype=torch.float32) * margin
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
    if exact_routing_enabled.get():
        return None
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
