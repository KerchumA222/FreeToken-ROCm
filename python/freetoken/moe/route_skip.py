"""Drop low-weight routed experts from decode steps instead of biasing the router toward cached ones.

``FT_ROUTE_SKIP=r`` removes a route that carries less than ``r`` of its token's total routing weight, so each drop
removes at most ``r`` of the layer's routed output and the threshold means the same for models that scale their
weights (GLM, Laguna). Only routes to experts missing from the GPU cache are dropped (``FT_ROUTE_SKIP_MISS_ONLY=0``
drops every small route): a hit costs no fetch, so keeping it keeps its quality. ``FT_ROUTE_SKIP_HOST=1`` narrows that
to routes that also miss the disk tier's pinned host pool, the only ones that cost a disk read; a route found in the pool
costs a PCIe copy and is kept. The token's largest route is never dropped. A dropped route is never fetched, and on kernels that skip inactive slots it is not computed either.
``FT_ROUTE_SKIP_RENORM=1`` rescales the kept weights to the original sum, which measured worse. Decode-sized batches
only (up to eight rows). ``FT_ROUTE_SKIP_LAYERS=lo-hi`` restricts the skip to those layers (inclusive); ``FT_ROUTE_SKIP_BANDS=0-12:0.5,13-:0.15`` gives each layer range its own ratio. Skipping acts after selection, so it can stack with ``FT_ROUTE_BIAS``: the bias steers
selection toward resident experts and the skip then drops the small routes that still miss. Whether the two
approximations compound or help each other is measured in docs/investigations/route-skip.md.

The decision is one small kernel per layer (two with the deactivation after the cache lookup); the torch
functions are the same logic for CPU tensors and the oracle the kernel is tested against.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from freetoken.moe import route_bias

_SKIP = float(os.environ.get("FT_ROUTE_SKIP", "0") or 0)
_MISS_ONLY = os.environ.get("FT_ROUTE_SKIP_MISS_ONLY", "1") != "0"
_RENORM = os.environ.get("FT_ROUTE_SKIP_RENORM", "0") == "1"
_HOST_AWARE = os.environ.get("FT_ROUTE_SKIP_HOST", "0") == "1"
# FT_ROUTE_SKIP_WINDOW=1 decides over the whole batch (an MTP verify's rows): a dropped route whose expert another row keeps is
# restored, since that expert is fetched and its weights read anyway. FT_ROUTE_SKIP_WINDOW_RANK=R (with the window) also drops an
# expert missing from the GPU cache that every row routing it ranks R or lower (0-based by weight; Strata's route tail skip, R=7).
_WINDOW = os.environ.get("FT_ROUTE_SKIP_WINDOW", "0") == "1"
_WINDOW_RANK = int(os.environ.get("FT_ROUTE_SKIP_WINDOW_RANK", "0") or 0)
_DECODE_MAX_ROWS = 8


def _layer_range(spec: str) -> tuple[int, int]:
    """``FT_ROUTE_SKIP_LAYERS=lo-hi`` (inclusive; ``lo-`` and ``-hi`` leave one end open): only these layers drop routes."""
    if not spec:
        return 0, 1 << 30
    lo, _, hi = spec.partition("-")
    return int(lo or 0), int(hi or 1 << 30)


_LAYERS = _layer_range(os.environ.get("FT_ROUTE_SKIP_LAYERS", ""))


def _bands(spec: str) -> list[tuple[int, int, float]]:
    """``FT_ROUTE_SKIP_BANDS=0-12:0.5,13-27:0.15,28-:0.15``: a ratio per layer range (the first range holding a layer wins; layers in none do not skip)."""
    out = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        rng, _, ratio = part.partition(":")
        lo, hi = _layer_range(rng)
        out.append((lo, hi, float(ratio)))
    return out


_BANDS = _bands(os.environ.get("FT_ROUTE_SKIP_BANDS", ""))


def _ratio_for(layer_id: int) -> float:
    """The share below which this layer drops a route, 0 when the layer does not skip."""
    if _BANDS:
        return next((r for lo, hi, r in _BANDS if lo <= layer_id <= hi), 0.0)
    return _SKIP if _LAYERS[0] <= layer_id <= _LAYERS[1] else 0.0

for _r in ([_SKIP] if _SKIP else []) + [r for _, _, r in _BANDS]:
    if not 0.0 < _r <= 1.0:
        raise ValueError(f"FT_ROUTE_SKIP={_r}: expected a ratio in (0, 1]")


def enabled() -> bool:
    return bool(_SKIP or _BANDS)


@triton.jit
def _route_skip_kernel(
    ids_ptr, w_ptr, slot_ptr, host_ptr, ids_out_ptr, w_out_ptr, skip_ptr, counts_ptr,
    K, slot_base, ratio,
    MISS_ONLY: tl.constexpr, HOST: tl.constexpr, RENORM: tl.constexpr, COUNT: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    in_row = k < K
    ids = tl.load(ids_ptr + row * K + k, mask=in_row, other=0)
    w = tl.load(w_ptr + row * K + k, mask=in_row, other=0.0)
    wmax = tl.max(tl.where(in_row, w, float("-inf")), axis=0)
    top = tl.min(tl.where(in_row & (w == wmax), k, BLOCK_K), axis=0)
    anchor = tl.sum(tl.where(k == top, ids, 0), axis=0)
    drop = in_row & (k != top) & (w < tl.sum(w, axis=0) * ratio)
    if MISS_ONLY:
        # a padded row's id is negative; reading it as resident keeps its routes
        slot = tl.load(slot_ptr + slot_base + ids, mask=in_row & (ids >= 0), other=0)
        drop = drop & (slot < 0)
    if HOST:
        held = tl.load(host_ptr + ids, mask=in_row & (ids >= 0), other=1)
        drop = drop & (held == 0)
    new_w = tl.where(drop, 0.0, w)
    if RENORM:
        kept = tl.sum(new_w, axis=0)
        new_w = new_w * tl.where(kept > 0, tl.sum(w, axis=0) / kept, 1.0)
    tl.store(ids_out_ptr + row * K + k, tl.where(drop, anchor, ids), mask=in_row)
    tl.store(w_out_ptr + row * K + k, new_w, mask=in_row)
    tl.store(skip_ptr + row * K + k, drop.to(tl.int8), mask=in_row)
    if COUNT:
        tl.atomic_add(counts_ptr, tl.sum(drop.to(tl.int32), axis=0))
        tl.atomic_add(counts_ptr + 1, K)


@triton.jit
def _route_skip_window_kernel(
    ids_ptr, w_ptr, slot_ptr, host_ptr, ids_out_ptr, w_out_ptr, skip_ptr, counts_ptr,
    R, K, slot_base, ratio, tail_rank,
    MISS_ONLY: tl.constexpr, HOST: tl.constexpr, TAIL: tl.constexpr, COUNT: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """_route_skip_kernel's per-row rule for every row of the batch in one program, then the window rules (FT_ROUTE_SKIP_WINDOW)."""
    r = tl.arange(0, BLOCK_R)[:, None]
    k = tl.arange(0, BLOCK_K)[None, :]
    valid = (r < R) & (k < K)
    ids = tl.load(ids_ptr + r * K + k, mask=valid, other=-1)
    w = tl.load(w_ptr + r * K + k, mask=valid, other=0.0)
    wmax = tl.max(tl.where(valid, w, float("-inf")), axis=1)
    top = tl.min(tl.where(valid & (w == wmax[:, None]), k, BLOCK_K), axis=1)
    anchor = tl.sum(tl.where(k == top[:, None], ids, 0), axis=1)
    is_top = k == top[:, None]
    drop = valid & ~is_top & (w < tl.sum(w, axis=1)[:, None] * ratio)
    slot = tl.load(slot_ptr + slot_base + ids, mask=valid & (ids >= 0), other=0)
    missing = valid & (ids >= 0) & (slot < 0)
    if MISS_ONLY:
        drop = drop & missing
    if HOST:
        held = tl.load(host_ptr + ids, mask=valid & (ids >= 0), other=1)
        drop = drop & (held == 0)
        missing = missing & (held == 0)
    if TAIL:
        # rank of each route in its row by weight (0 = largest; ties by position), then the best rank of its expert over the window
        rank = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.int32)
        for j in tl.static_range(BLOCK_K):
            wj = tl.sum(tl.where(k == j, w, 0.0), axis=1)[:, None]
            rank += (valid & (j < K) & ((wj > w) | ((wj == w) & (j < k)))).to(tl.int32)
        best = tl.full((BLOCK_R, BLOCK_K), 1 << 20, dtype=tl.int32)
        for q in tl.static_range(BLOCK_R):
            ids_q = tl.sum(tl.where(r == q, ids, 0), axis=0)
            rank_q = tl.sum(tl.where(r == q, rank, 0), axis=0)
            ok_q = tl.sum(tl.where((r == q) & valid, 1, 0), axis=0) > 0
            same = (ids[:, :, None] == ids_q[None, None, :]) & ok_q[None, None, :]
            best = tl.minimum(best, tl.min(tl.where(same, rank_q[None, None, :], 1 << 20), axis=2))
        tail = missing & ~is_top & (best >= tail_rank)
        if COUNT:
            tl.atomic_add(counts_ptr + 3, tl.sum(tl.sum((tail & ~drop).to(tl.int32), axis=1), axis=0))
        drop = drop | tail
    # a dropped route whose expert another row keeps costs nothing to keep: restore it
    kept = valid & ~drop
    needed = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.int32)
    for q in tl.static_range(BLOCK_R):
        ids_q = tl.sum(tl.where((r == q) & kept, ids, 0), axis=0)
        kept_q = tl.sum(tl.where(r == q, kept.to(tl.int32), 0), axis=0) > 0
        needed = tl.maximum(needed, tl.max(((ids[:, :, None] == ids_q[None, None, :]) & kept_q[None, None, :]).to(tl.int32), axis=2))
    restore = drop & (needed > 0)
    drop = drop & (needed == 0)
    tl.store(ids_out_ptr + r * K + k, tl.where(drop, anchor[:, None], ids), mask=valid)
    tl.store(w_out_ptr + r * K + k, tl.where(drop, 0.0, w), mask=valid)
    tl.store(skip_ptr + r * K + k, drop.to(tl.int8), mask=valid)
    if COUNT:
        tl.atomic_add(counts_ptr, tl.sum(tl.sum(drop.to(tl.int32), axis=1), axis=0))
        tl.atomic_add(counts_ptr + 1, R * K)
        tl.atomic_add(counts_ptr + 2, tl.sum(tl.sum(restore.to(tl.int32), axis=1), axis=0))


@triton.jit
def _deactivate_kernel(slots_ptr, skip_ptr, n, inactive, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    skipped = tl.load(skip_ptr + i, mask=m, other=0)
    slot = tl.load(slots_ptr + i, mask=m, other=0)
    tl.store(slots_ptr + i, tl.where(skipped != 0, inactive, slot), mask=m)


def apply(cache, layer_id: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor):
    """Routes ready for ``ensure_experts`` and the dropped-route flags, or ``None`` when this step drops nothing.

    A dropped route repeats its token's top expert, which is fetched anyway, with weight 0: the cache kernel adds a
    per-layer base to every id, so a -1 would read another layer's slot."""
    if route_bias.exact_routing_enabled.get():
        return None
    ratio = _ratio_for(layer_id)
    if not ratio or topk_ids.shape[0] > _DECODE_MAX_ROWS:
        return None
    window = _WINDOW and not _RENORM  # restoring a route would break a renormalized row's sum
    if not topk_ids.is_cuda:
        skip = _skip_mask(cache, layer_id, topk_ids, topk_weights, ratio, window=window)
        ids, weights = _drop_routes(topk_ids, topk_weights, skip)
        return ids, weights, skip
    rows, k = topk_ids.shape
    topk_ids, topk_weights = topk_ids.contiguous(), topk_weights.contiguous()
    ids, weights = torch.empty_like(topk_ids), torch.empty_like(topk_weights)
    skip = torch.empty(topk_ids.shape, dtype=torch.int8, device=topk_ids.device)
    slot_for_id = cache.slot_for_id
    host = _host_row(cache, layer_id, topk_ids.device)
    if window:
        _route_skip_window_kernel[(1,)](
            topk_ids, topk_weights, slot_for_id, slot_for_id if host is None else host, ids, weights, skip, cache.skip_counts,
            rows, k, layer_id * slot_for_id.shape[1], ratio, _WINDOW_RANK,
            MISS_ONLY=_MISS_ONLY, HOST=host is not None, TAIL=_WINDOW_RANK > 0, COUNT=bool(cache.collect_stats),
            BLOCK_R=triton.next_power_of_2(max(rows, 2)), BLOCK_K=triton.next_power_of_2(k),
        )
        return ids, weights, skip
    _route_skip_kernel[(rows,)](
        topk_ids, topk_weights, slot_for_id, slot_for_id if host is None else host, ids, weights, skip, cache.skip_counts,
        k, layer_id * slot_for_id.shape[1], ratio,
        MISS_ONLY=_MISS_ONLY, HOST=host is not None, RENORM=_RENORM, COUNT=bool(cache.collect_stats), BLOCK_K=triton.next_power_of_2(k),
    )
    return ids, weights, skip


def _host_row(cache, layer_id: int, device: torch.device) -> torch.Tensor | None:
    """The layer's host-pool residency as int8 on ``device``, or ``None`` when the skip ignores the host pool."""
    host_tier = getattr(cache, "host_tier", None)
    if not _HOST_AWARE or host_tier is None:
        return None
    resident = host_tier.resident[layer_id]
    # a pinned row is the graph disk tier's: the copy is a graph node that reads it at replay
    return resident.to(device, non_blocking=resident.is_pinned()).to(torch.int8)


def deactivate(slots: torch.Tensor, skip: torch.Tensor, inactive_slot: int) -> torch.Tensor:
    """Mark the dropped routes inactive in place once ``ensure_experts`` has rewritten ids to slots (weight is already 0)."""
    if not slots.is_cuda:
        return slots.masked_fill(skip.bool(), inactive_slot)
    n = slots.numel()
    _deactivate_kernel[(triton.cdiv(n, 128),)](slots, skip, n, inactive_slot, BLOCK=128)
    return slots


def take_stats(cache) -> tuple[int, int]:
    """The (dropped, seen) route counts since the last call (``FT_MOE_STATS_EVERY``); see take_window_stats for the rest."""
    counts = cache.skip_counts.tolist()
    cache._skip_window_counts = counts[2:4]
    cache.skip_counts.zero_()
    return int(counts[0]), int(counts[1])


def take_window_stats(cache) -> tuple[int, int] | None:
    """FT_ROUTE_SKIP_WINDOW's (restored, tail-dropped) route counts read by the last take_stats, or ``None`` when it is off."""
    if not _WINDOW:
        return None
    counts = list(getattr(cache, "_skip_window_counts", None) or []) + [0, 0]
    return int(counts[0]), int(counts[1])


def _skip_mask(cache, layer_id: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor, ratio: float, *, window: bool = False) -> torch.Tensor:
    keep = torch.zeros_like(topk_weights, dtype=torch.bool).scatter_(1, topk_weights.argmax(dim=1, keepdim=True), True)
    skip = (topk_weights < topk_weights.sum(dim=1, keepdim=True) * ratio) & ~keep
    missing = (cache.slot_for_id[layer_id][topk_ids.long().clamp(min=0)] < 0) & (topk_ids >= 0)
    if _MISS_ONLY:
        skip &= missing
    host = _host_row(cache, layer_id, topk_ids.device)
    if host is not None:
        held = host.bool()[topk_ids.long().clamp(min=0)]
        skip &= ~held & (topk_ids >= 0)
        missing &= ~held
    restored = tail_added = 0
    if window:
        same = topk_ids[:, :, None, None] == topk_ids[None, None, :, :]  # [r, k, r2, k2]: route (r2, k2) uses the same expert
        if _WINDOW_RANK > 0:
            k = topk_ids.shape[1]
            pos = torch.arange(k)
            w = topk_weights
            rank = ((w[:, None, :] > w[:, :, None]) | ((w[:, None, :] == w[:, :, None]) & (pos[None, None, :] < pos[None, :, None]))).sum(-1)
            best = torch.where(same, rank[None, None, :, :], 1 << 20).amin(dim=(2, 3))
            tail = missing & ~keep & (best >= _WINDOW_RANK)
            tail_added = int((tail & ~skip).sum())
            skip = skip | tail
        needed = (same & ~skip[None, None, :, :]).any(dim=(2, 3))
        restored = int((skip & needed).sum())
        skip = skip & ~needed
    if cache.collect_stats:
        cache.skip_counts[0] += int(skip.sum())
        cache.skip_counts[1] += skip.numel()
        if window and cache.skip_counts.numel() >= 4:
            cache.skip_counts[2] += restored
            cache.skip_counts[3] += tail_added
    return skip


def _drop_routes(topk_ids: torch.Tensor, topk_weights: torch.Tensor, skip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    anchor = topk_ids.gather(1, topk_weights.argmax(dim=1, keepdim=True))
    ids = torch.where(skip, anchor, topk_ids)
    weights = topk_weights.masked_fill(skip, 0.0)
    if _RENORM:
        kept = weights.sum(dim=1, keepdim=True)
        weights = weights * torch.where(kept > 0, topk_weights.sum(dim=1, keepdim=True) / kept, 1.0)
    return ids, weights
