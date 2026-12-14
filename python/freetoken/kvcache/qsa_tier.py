"""Host-RAM tier for QSA K/V pages (FT_QSA_KV_TIER_MB=N): the pages live in pinned host RAM, the GPU keeps an N MiB cache.

QSA attention reads only the tokens its indexer selects (``index_budget`` per row and layer), so a step touches a small,
slowly drifting subset of a long context. Measured on Qwen4-35B-A3B (RX 6800, 2026-12-13): with one LRU over every
QSA layer's 64-token pages, ~630 MiB of GPU cache serves a 104k-token decode with well under 1 MB of host reads per
step, against 1.58 GiB for the whole 262k-token pool. The freed VRAM goes to the MoE expert cache (the engine prices
only the cache through ``QSAKVCache.kv_cost``).

Per QSA layer forward, all on device and graph capturable (no host sync, fixed shapes):

1. ``prepare``: mark the pages this layer reads (the selected tokens' pages and the pages the forward writes), compact
   them in one mask, admit the misses into the least recently used cache slots (``_admit``),
   copy the misses host -> GPU in one ``fast_index_copy_multi`` launch, and return the block table and ``out_loc``
   rewritten to cache slots.
2. the backend stores this forward's K/V into the cache and attends against it;
3. ``write_through``: copy the written pages GPU -> host, so the host copy is always current and an evicted slot is
   simply dropped (no dirty state, no write-back on eviction).

Cache keys are ``layer * num_pages + page``; slot contents are one layer's page of every K/V buffer. Host writes that
bypass the cache (a durable-prefix restore) must call :meth:`invalidate_pages`.
"""

from __future__ import annotations

import os

import torch

TIER_ENV = "FT_QSA_KV_TIER_MB"
WINDOW_ENV = "FT_QSA_KV_TIER_WINDOW"  # layer steps a used slot stays protected from eviction (default: 11, ~one token)
TORCH_ENV = "FT_QSA_KV_TIER_TORCH"  # 1: the unfused torch reference path (exact LRU, ~50 launches per layer)


def tier_mb() -> int:
    return int(os.environ.get(TIER_ENV, "0") or 0)


def page_bytes(page_size: int, kv_heads: int, head_dim: int) -> int:
    """One layer's page of turboquant_4bit_nc K/V: K and V codes (head_dim / 2 bytes each) + fp16 K norm, V scale, V zero."""
    return page_size * kv_heads * (head_dim + 6)


class QSAKVTier:
    def __init__(self, host: dict[str, torch.Tensor], cache_slots: int, num_layers: int, num_pages: int,
                 device: torch.device) -> None:
        from freetoken.kernel.pinned import device_ptr

        if cache_slots < num_pages + 1:
            raise ValueError(f"{TIER_ENV}: {cache_slots} cache pages cannot hold one layer's {num_pages} pages; raise it")
        self.host = host  # name -> [layers, pages, page_size, ...] pinned
        self.num_layers, self.num_pages, self.cache_slots, self.device = num_layers, num_pages, cache_slots, device
        self.cache = {name: torch.zeros((cache_slots, *t.shape[2:]), dtype=t.dtype, device=device) for name, t in host.items()}
        rows = [t[0, 0].numel() * t.element_size() for t in host.values()]
        if any(r % 16 for r in rows):
            raise ValueError(f"QSA KV tier: page rows must be 16-byte multiples, got {rows}")
        i64 = dict(dtype=torch.int64, device=device)
        self._host_ptrs = torch.tensor([device_ptr(t) for t in host.values()], **i64)
        self._cache_ptrs = torch.tensor([t.data_ptr() for t in self.cache.values()], **i64)
        self._row_bytes = torch.tensor(rows, **i64)
        i32 = dict(dtype=torch.int32, device=device)
        # one dummy entry past the end of each map absorbs the masked-off scatters of a fixed-shape update
        self.slot_of_id = torch.full((num_layers * num_pages + 1,), -1, **i32)
        self.id_of_slot = torch.full((cache_slots + 1,), -1, **i32)
        self.usage = torch.zeros(cache_slots + 1, **i64)
        self.step = torch.zeros((), **i64)
        self._mark = torch.zeros(num_pages + 1, **i32)  # last entry absorbs invalid indices
        self._arange = torch.arange(num_pages, **i64)
        self._src = torch.zeros(num_pages, **i32)
        self._dst = torch.zeros(num_pages, **i32)
        self._num_copy = torch.zeros(1, **i64)
        self.bytes_per_slot = sum(rows)
        self._fused = os.environ.get(TORCH_ENV, "0") != "1"
        self._window = int(os.environ.get(WINDOW_ENV, "11") or 11)
        self._state = torch.zeros(2, **i64)  # fused path: [step, ring hand]
        self._list = torch.zeros(num_pages, **i32)  # fused path: the pages tier_mark flagged, each once
        self._list_n = torch.zeros(1, **i32)
        self._wsrc = torch.zeros(0, **i32)
        self._wdst = torch.zeros(0, **i32)
        self._wnum = torch.zeros(1, **i64)
        self._retired = []  # superseded plan buffers, kept alive: graphs bake in their device pointers
        self._write_plan(4096)  # sized before any graph capture; only an eager prefill chunk past it grows it

    def _write_plan(self, n: int) -> None:
        if self._wsrc.numel() < n:
            # decode graphs baked in the old buffers' pointers: retiring them instead of dropping them keeps
            # pre-growth replays writing to memory the tier still owns (a replay plans at most a batch of entries)
            self._retired.append((self._wsrc, self._wdst))
            self._wsrc = torch.zeros(max(n, 64), dtype=torch.int32, device=self.device)
            self._wdst = torch.zeros(max(n, 64), dtype=torch.int32, device=self.device)

    # ------------------------------------------------------------------ per layer
    def prepare(self, layer: int, indices: torch.Tensor, block_table: torch.Tensor, token_to_req: torch.Tensor,
                out_loc: torch.Tensor, page_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Make layer ``layer``'s pages for this forward resident; returns (block table, out_loc) in cache coordinates.

        ``indices`` [rows, width]: request-relative token positions (-1 pads); ``block_table`` [bs, pages] physical pages."""
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

        if self._fused:
            return self._prepare_fused(layer, indices, block_table, token_to_req, out_loc, page_size)
        p = self.num_pages
        mark = self._mark
        mark.zero_()
        bt = block_table.long().clamp_min(0)
        valid = indices >= 0
        req = token_to_req.long().unsqueeze(1).expand_as(indices)
        col = (indices.clamp_min(0) // page_size).long().clamp_max(bt.shape[1] - 1)
        pages = bt[req, col]
        mark.index_fill_(0, torch.where(valid, pages, p).flatten(), 1)
        out_page = out_loc.long() // page_size
        mark.index_fill_(0, out_page, 1)
        self._admit(layer, mark[:p] > 0)
        fast_index_copy_multi_jit(self._cache_ptrs, self._host_ptrs, self._row_bytes, self._dst, self._src, self._num_copy)
        slot = self.slot_of_id
        bt_c = slot.index_select(0, (bt + layer * p).flatten()).view(bt.shape).clamp_min(0).to(torch.int32)
        loc_c = slot.index_select(0, out_page + layer * p).long() * page_size + out_loc.long() % page_size
        return bt_c, loc_c

    def _prepare_fused(self, layer, indices, block_table, token_to_req, out_loc, page_size):
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
        from freetoken.kernel.triton.qsa_tier import tier_admit, tier_mark, tier_remap

        p = self.num_pages
        bt = block_table if block_table.is_contiguous() else block_table.contiguous()
        tier_mark(indices.contiguous(), token_to_req, bt, out_loc, self._mark, self._list, self._list_n, self.slot_of_id,
                  self.usage, self._state, layer, p, page_size)
        tier_admit(self._mark, self._list, self._list_n, self.slot_of_id, self.id_of_slot, self.usage, self._state, self._src, self._dst,
                   self._num_copy, layer, p, self.cache_slots, self._window)
        fast_index_copy_multi_jit(self._cache_ptrs, self._host_ptrs, self._row_bytes, self._dst, self._src, self._num_copy)
        bt_c = torch.empty(bt.shape, dtype=torch.int32, device=bt.device)
        loc_c = torch.empty(out_loc.shape, dtype=torch.int64, device=out_loc.device)
        self._write_plan(out_loc.numel())
        tier_remap(bt, self.slot_of_id, bt_c, out_loc, loc_c, self._wsrc, self._wdst, self._wnum, layer, p, page_size)
        return bt_c, loc_c

    def _admit(self, layer: int, need: torch.Tensor) -> None:
        """LRU admission of layer ``layer``'s pages ``need`` [num_pages] bool; leaves the copy plan in _src/_dst/_num_copy.

        flashlib's lru_ensure dedups its query in a [K, K] block (MoE top-k sizes); a page set runs to thousands, and the
        mark already deduplicates, so admission works on the mask: hits take this step's stamp, misses take the least
        recently used slots in order (a slot stamped this step sorts last, and |need| <= num_pages < cache_slots)."""
        p, c = self.num_pages, self.cache_slots
        self.step.add_(1)
        ids = self._arange + layer * p
        cur = self.slot_of_id[:-1].narrow(0, layer * p, p).long()
        hit = need & (cur >= 0)
        self.usage.index_put_((torch.where(hit, cur, c),), self.step.expand(p))
        miss = need & (cur < 0)
        n = miss.sum()
        pages = torch.argsort(miss.to(torch.int8), descending=True, stable=True)  # missing pages first
        victims = torch.argsort(self.usage[:c], stable=True)[:p]  # oldest slots first
        valid = self._arange < n
        vic = torch.where(valid, victims, c)  # c = the dummy slot
        new_id = torch.where(valid, ids.index_select(0, pages), self.slot_of_id.numel() - 1)
        old_id = self.id_of_slot.index_select(0, vic).long()
        self.slot_of_id.index_put_((torch.where(old_id >= 0, old_id, self.slot_of_id.numel() - 1),), torch.full_like(old_id, -1, dtype=torch.int32))
        self.slot_of_id.index_put_((new_id,), vic.to(torch.int32))
        self.id_of_slot.index_put_((vic,), new_id.to(torch.int32))
        self.usage.index_put_((vic,), self.step.expand(p))
        self.slot_of_id[-1:].fill_(-1)
        self.id_of_slot[-1:].fill_(-1)
        self._src.copy_(new_id.to(torch.int32))
        self._dst.copy_(vic.to(torch.int32))
        self._num_copy.copy_(n.view(1))

    def write_through(self, layer: int, out_loc: torch.Tensor, loc_c: torch.Tensor, page_size: int) -> None:
        """Copy the pages this forward wrote (cache -> host); consecutive tokens of one page copy it once."""
        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

        n = out_loc.numel()
        if n == 0:
            return
        if self._fused:  # tier_remap planned it in prepare
            fast_index_copy_multi_jit(self._host_ptrs, self._cache_ptrs, self._row_bytes, self._wdst[:n], self._wsrc[:n], self._wnum)
            return
        slots = (loc_c // page_size).to(torch.int32)
        ids = (out_loc.long() // page_size + layer * self.num_pages).to(torch.int32)
        first = torch.ones(n, dtype=torch.bool, device=slots.device)
        if n > 1:
            first[1:] = slots[1:] != slots[:-1]
        pos = torch.cumsum(first, 0) - 1
        dst = torch.full((n + 1,), 0, dtype=torch.int32, device=slots.device)
        src = torch.full((n + 1,), 0, dtype=torch.int32, device=slots.device)
        at = torch.where(first, pos, n)
        dst.index_copy_(0, at, ids)
        src.index_copy_(0, at, slots)
        count = first.sum().view(1)
        fast_index_copy_multi_jit(self._host_ptrs, self._cache_ptrs, self._row_bytes, dst[:n], src[:n], count)

    # ------------------------------------------------------------------ host-side writes
    def invalidate_pages(self, pages: torch.Tensor) -> None:
        """Drop every layer's cached copy of ``pages`` (their host rows were rewritten outside the cache)."""
        pages = pages.to(self.device, torch.int64)
        ids = (torch.arange(self.num_layers, device=self.device, dtype=torch.int64)[:, None] * self.num_pages + pages[None]).flatten()
        slots = self.slot_of_id.index_select(0, ids)
        hit = slots >= 0
        self.id_of_slot.index_fill_(0, torch.where(hit, slots, 0).long()[hit], -1)
        self.slot_of_id.index_fill_(0, ids[hit], -1)

    def reset(self) -> None:
        self.slot_of_id.fill_(-1)
        self.id_of_slot.fill_(-1)
        self.usage.zero_()
        self.step.zero_()
        self._state.zero_()
        self._mark.zero_()
        self._list_n.zero_()


__all__ = ["QSAKVTier", "TIER_ENV", "TORCH_ENV", "WINDOW_ENV", "page_bytes", "tier_mb"]
