"""Decode-time prefetch from the pinned host pool into the GPU expert cache, overlapped with the layers that run in between.

Layer ``l``'s MoE input is run through layer ``l + 1``'s router as a guess of its experts. After layer ``l``'s own admission and copy, a side
stream installs the ``K`` best guesses that the host pool holds and the GPU cache lacks (one device kernel, no host round trip) and copies them
in while layer ``l``'s experts and layer ``l + 1``'s attention run. Layer ``l + 1`` joins the stream before its own admission, so the host thread
never recycles a host slot a prefetch is still reading, and its misses shrink to what the guess missed. A guess never changes which experts run.

``FT_GPU_PREFETCH=K`` turns it on (decode graphs and eager decode, one token at a time); ``FT_GPU_PREFETCH_BLOCKS`` sets the copy blocks per bank.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_USAGE_MAX = torch.iinfo(torch.int64).max


def gpu_prefetch_width() -> int:
    raw = os.environ.get("FT_GPU_PREFETCH", "").strip()
    if not raw:
        return 0
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"FT_GPU_PREFETCH must be a positive integer (experts per layer), got {raw!r}")
    return int(raw)


@triton.jit
def _prefetch_plan_kernel(
    ids_ptr, host_slot_ptr, slot_of_id_ptr, id_of_slot_ptr, usage_ptr, step_ptr, src_ptr, dst_ptr, num_ptr, stats_ptr,
    num_cached, id_base, K: tl.constexpr, BLOCK_C: tl.constexpr, USAGE_MAX: tl.constexpr,
):
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    c = tl.arange(0, BLOCK_C)
    cmask = c < num_cached
    umax = tl.full([BLOCK_C], USAGE_MAX, tl.int64)
    u = tl.load(usage_ptr + c, mask=cmask, other=USAGE_MAX)
    # the slots the previous admission touched may still be read by that layer's experts, which run concurrently with this kernel
    u = tl.where(u >= step - 1, umax, u)
    n = tl.sum(c * 0)
    hits = tl.sum(c * 0)
    absent = tl.sum(c * 0)
    for i in tl.static_range(K):
        e = tl.load(ids_ptr + i)
        g = tl.load(slot_of_id_ptr + id_base + e)
        h = tl.load(host_slot_ptr + e)
        if g >= 0:
            tl.store(usage_ptr + g, step)
            u = tl.where(c == g, umax, u)
            hits += 1
        elif h < 0:
            absent += 1
        else:
            victim = tl.argmin(u, axis=0).to(tl.int32)
            if tl.min(u, axis=0) < USAGE_MAX:
                old = tl.load(id_of_slot_ptr + victim)
                if old >= 0:
                    tl.store(slot_of_id_ptr + old, -1)
                tl.store(id_of_slot_ptr + victim, id_base + e)
                tl.store(slot_of_id_ptr + id_base + e, victim)
                tl.store(usage_ptr + victim, step)
                tl.store(dst_ptr + n, victim)
                tl.store(src_ptr + n, h)
                u = tl.where(c == victim, umax, u)
                n += 1
        tl.debug_barrier()
    tl.store(num_ptr, n.to(tl.int64))
    tl.atomic_add(stats_ptr, n.to(tl.int64))
    tl.atomic_add(stats_ptr + 1, hits.to(tl.int64))
    tl.atomic_add(stats_ptr + 2, absent.to(tl.int64))
    tl.atomic_add(stats_ptr + 3, 1)


def prefetch_plan(
    ids: torch.Tensor, host_slots: torch.Tensor, slot_of_id: torch.Tensor, id_of_slot: torch.Tensor, usage: torch.Tensor, step: torch.Tensor,
    src: torch.Tensor, dst: torch.Tensor, num: torch.Tensor, id_base: int, stats: torch.Tensor,
) -> None:
    """Install the experts ``ids`` (int32 [K], layer-local) that ``host_slots`` (int32 [num_experts], -1 = absent) holds and the cache lacks.

    Hits are only touched. Each install takes the least recently used slot that this and the previous call did not touch, and appends
    ``(host slot, cache slot)`` to ``src`` / ``dst``; ``num`` gets the count. An install with no evictable slot left is skipped.
    ``stats`` (int64 [4]) accumulates installs, ids already cached, ids the host pool lacks and calls."""
    k, cached = ids.numel(), id_of_slot.numel()
    _prefetch_plan_kernel[(1,)](
        ids, host_slots, slot_of_id, id_of_slot, usage, step, src, dst, num, stats, cached, id_base,
        K=k, BLOCK_C=triton.next_power_of_2(cached), USAGE_MAX=_USAGE_MAX, num_warps=4,
    )


class GpuPrefetch:
    def __init__(self, cache, width: int):
        self.cache = cache
        self.width = width
        device = cache.device
        self.side = torch.cuda.Stream(device)
        self.ids = torch.zeros(width, dtype=torch.int32, device=device)
        self.src = torch.zeros(width, dtype=torch.int32, device=device)
        self.dst = torch.zeros(width, dtype=torch.int32, device=device)
        self.num = torch.zeros(1, dtype=torch.int64, device=device)
        self.stats = torch.zeros(4, dtype=torch.int64, device=device)
        self.blocks = int(os.environ.get("FT_GPU_PREFETCH_BLOCKS", "2"))
        self._mode = os.environ.get("FT_GPU_PREFETCH_MODE", "full")  # diagnostics: "predict" keeps the guess and the forks but installs nothing
        self._staged: int | None = None  # layer the ids guess
        self._join_for: int | None = None  # layer that must wait for the side stream

    def predict(self, x: torch.Tensor, nxt) -> None:
        """Guess ``nxt``'s experts from this layer's MoE input ``x`` (one decode token) on the side stream."""
        from freetoken.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32
        from freetoken.moe.route_bias import selection_bias

        main = torch.cuda.current_stream(x.device)
        self.side.wait_stream(main)
        if not torch.cuda.is_current_stream_capturing():
            x.record_stream(self.side)
        with torch.cuda.stream(self.side):
            sel = torch.sqrt(torch.nn.functional.softplus(bf16_linear_fp32(x, nxt.gate.weight))) + nxt.gate.bias
            bias = selection_bias(nxt.experts, 1, x.device)
            if bias is not None:
                sel = sel + bias
            self.ids.copy_(torch.topk(sel.view(-1), self.width).indices)
        self._staged = nxt.layer_id

    def issue(self, layer_id: int) -> None:
        """Layer ``layer_id`` has admitted and copied its own experts: start installing its successor's guesses behind them."""
        nxt = layer_id + 1
        if self._staged != nxt:
            return
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

        cache, tier = self.cache, self.cache.host_tier
        main = torch.cuda.current_stream(cache.device)
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            row = tier.slot_map.view(len(tier.layer_layout), cache.num_experts)[nxt].to(cache.device, non_blocking=True)
            id_of_slot, usage = cache.pool_state(nxt)
            if self._mode == "predict":
                self._staged, self._join_for = None, nxt
                return
            prefetch_plan(self.ids, row, cache.slot_for_id.view(-1), id_of_slot, usage, cache.step, self.src, self.dst, self.num, nxt * cache.num_experts, self.stats)
            fast_index_copy_multi_jit(
                cache._copy_dst_ptrs_pool[cache.pool_of_layer[nxt]],
                cache._copy_src_ptrs[nxt],
                cache._copy_feat_bytes[cache.layer_layout[nxt]],
                self.dst,
                self.src,
                self.num,
                blocks_per_bank=self.blocks,
            )
        self._staged, self._join_for = None, nxt

    def join(self, layer_id: int) -> None:
        """Before layer ``layer_id`` touches the cache maps or the host thread admits its misses: wait for its prefetch."""
        if self._join_for == layer_id:
            torch.cuda.current_stream(self.cache.device).wait_stream(self.side)
            self._join_for = None


__all__ = ["GpuPrefetch", "gpu_prefetch_width", "prefetch_plan"]
