"""Triton kernels of the host-RAM QSA K/V tier (kvcache/qsa_tier.py): mark, admit, remap.

Per QSA layer forward: ``tier_mark`` stamps the resident pages that the selected and written tokens live on with this
step and lists each missing page once; ``tier_admit`` (one program) gives the listed pages slots from a ring hand that
skips slots used in the last ``window`` layer steps (a CLOCK-like approximation of LRU) and leaves the copy plan;
``tier_remap`` rewrites the block table and ``out_loc`` into cache coordinates and plans the write-through of the
written pages. Every cost follows the pages touched, not the pool size, so a 1M-token pool costs a short request what
a 262k one does. All fixed-shape, no host sync: graph capturable.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _touch(mark_ptr, list_ptr, cnt_ptr, slot_of_id_ptr, stamp_ptr, base, step, page, valid):
    """A resident page takes this step's stamp; a missing one is flagged and listed once (any order)."""
    cur = tl.load(slot_of_id_ptr + base + page, mask=valid, other=-1)
    tl.store(stamp_ptr + cur, step, mask=valid & (cur >= 0))
    miss = valid & (cur < 0)
    old = tl.atomic_xchg(mark_ptr + page, 1, mask=miss)
    first = miss & (old == 0)
    at = tl.atomic_add(cnt_ptr, tl.sum(first.to(tl.int32), 0))
    rank = at + tl.cumsum(first.to(tl.int32), 0) - 1
    tl.store(list_ptr + rank, page, mask=first)


@triton.jit
def _mark_kernel(indices_ptr, rows_w, width, t2r_ptr, bt_ptr, bt_stride, bt_cols, out_ptr, n_out, mark_ptr, list_ptr,
                 cnt_ptr, slot_of_id_ptr, stamp_ptr, state_ptr, layer, P, PAGE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = layer * P
    step = tl.load(state_ptr) + 1  # tier_admit commits it
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < rows_w
    idx = tl.load(indices_ptr + offs, mask=m, other=-1)
    row = offs // width
    req = tl.load(t2r_ptr + row, mask=m, other=0)
    col = tl.minimum(tl.maximum(idx, 0) // PAGE, bt_cols - 1)
    page = tl.load(bt_ptr + req.to(tl.int64) * bt_stride + col, mask=m & (idx >= 0), other=-1)
    _touch(mark_ptr, list_ptr, cnt_ptr, slot_of_id_ptr, stamp_ptr, base, step, page, m & (idx >= 0) & (page >= 0))
    if pid == 0:
        for start in range(0, n_out, BLOCK):
            o = start + tl.arange(0, BLOCK)
            om = o < n_out
            loc = tl.load(out_ptr + o, mask=om, other=0)
            _touch(mark_ptr, list_ptr, cnt_ptr, slot_of_id_ptr, stamp_ptr, base, step, (loc // PAGE).to(tl.int32), om)


@triton.jit
def _admit_kernel(mark_ptr, list_ptr, cnt_ptr, slot_of_id_ptr, id_of_slot_ptr, stamp_ptr, state_ptr, src_ptr, dst_ptr, num_ptr,
                  layer, P, C, window, BLOCK: tl.constexpr):
    # state: [0] step, [1] ring hand. All scalars load up front: in steady decode nothing misses and the kernel is these
    # three loads and two stores (each dependent global access or store-draining barrier costs ~1 us on RDNA2).
    step = tl.load(state_ptr) + 1
    hand = tl.load(state_ptr + 1)
    n = tl.load(cnt_ptr)
    tl.store(state_ptr, step)
    tl.store(num_ptr, n.to(tl.int64))
    if n > 0:
        base = layer * P
        ar = tl.arange(0, BLOCK)
        tl.store(cnt_ptr, 0)
        # pass 1: tier_mark stamped the hits and listed each missing page once; clear their flags (nothing below reads
        # them; the list itself stays for pass 3, the next tier_mark is a later launch)
        for start in range(0, n, BLOCK):
            i = start + ar
            im = i < n
            p = tl.load(list_ptr + i, mask=im, other=0)
            tl.store(mark_ptr + p, 0, mask=im)
        # pass 2: victims = the next n ring slots not used in the last `window` steps; a second round, if the first comes
        # up short, protects only this step (enough: n + hits <= num_pages < cache_slots). Taken slots are stamped at once.
        hand_out = hand
        found = 0
        for rnd in tl.static_range(2):
            lim = step - window * (1 - rnd) - rnd  # round 0: step - window, round 1: step - 1
            scanned = 0
            while (found < n) & (scanned < C):
                cand = (hand + scanned + ar) % C
                cm = (scanned + ar) < C
                st = tl.load(stamp_ptr + cand, mask=cm, other=step)
                ok = cm & (st <= lim)
                rank = found + tl.cumsum(ok.to(tl.int32), 0) - 1
                take = ok & (rank < n)
                tl.store(dst_ptr + rank, cand.to(tl.int32), mask=take)
                tl.store(stamp_ptr + cand, step, mask=take)
                last = tl.max(tl.where(take, scanned + ar, -1), 0)
                hand_out = tl.where(last >= 0, (hand + last + 1) % C, hand_out)
                found += tl.sum(take.to(tl.int32), 0)
                scanned += BLOCK
            tl.debug_barrier()
        tl.store(state_ptr + 1, hand_out)
        # pass 3: rebind the victims to the missing pages
        for start in range(0, n, BLOCK):
            i = start + ar
            im = i < n
            page = tl.load(list_ptr + i, mask=im, other=0)
            slot = tl.load(dst_ptr + i, mask=im, other=0)
            old = tl.load(id_of_slot_ptr + slot, mask=im, other=-1)
            tl.store(slot_of_id_ptr + old, -1, mask=im & (old >= 0))
            new = base + page
            tl.store(slot_of_id_ptr + new, slot, mask=im)
            tl.store(id_of_slot_ptr + slot, new, mask=im)
            tl.store(src_ptr + i, new, mask=im)


@triton.jit
def _remap_kernel(bt_ptr, bt_numel, slot_of_id_ptr, bt_out_ptr, out_ptr, n_out, loc_out_ptr, wsrc_ptr, wdst_ptr, wnum_ptr,
                  layer, P, PAGE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = layer * P
    ar = tl.arange(0, BLOCK)
    offs = pid * BLOCK + ar
    m = offs < bt_numel
    page = tl.maximum(tl.load(bt_ptr + offs, mask=m, other=0), 0)
    slot = tl.load(slot_of_id_ptr + base + page, mask=m, other=0)
    tl.store(bt_out_ptr + offs, tl.maximum(slot, 0), mask=m)
    if pid == 0:
        k = 0
        for start in range(0, n_out, BLOCK):
            o = start + ar
            om = o < n_out
            loc = tl.load(out_ptr + o, mask=om, other=0)
            pg = loc // PAGE
            s = tl.load(slot_of_id_ptr + base + pg, mask=om, other=0)
            tl.store(loc_out_ptr + o, s.to(tl.int64) * PAGE + loc % PAGE, mask=om)
            before = tl.load(out_ptr + o - 1, mask=om & (o > 0), other=-PAGE) // PAGE
            first = om & (pg != before)
            rank = k + tl.cumsum(first.to(tl.int32), 0) - 1
            tl.store(wdst_ptr + rank, (base + pg).to(tl.int32), mask=first)
            tl.store(wsrc_ptr + rank, s.to(tl.int32), mask=first)
            k += tl.sum(first.to(tl.int32), 0)
        tl.store(wnum_ptr, k.to(tl.int64))


def tier_mark(indices: torch.Tensor, token_to_req: torch.Tensor, block_table: torch.Tensor, out_loc: torch.Tensor,
              mark: torch.Tensor, page_list: torch.Tensor, count: torch.Tensor, slot_of_id: torch.Tensor, stamp: torch.Tensor,
              state: torch.Tensor, layer: int, num_pages: int, page_size: int) -> None:
    rows_w = indices.numel()
    block = 1024
    grid = (max(1, triton.cdiv(rows_w, block)),)
    _mark_kernel[grid](indices, rows_w, indices.shape[1], token_to_req, block_table, block_table.stride(0), block_table.shape[1],
                       out_loc, out_loc.numel(), mark, page_list, count, slot_of_id, stamp, state, layer, num_pages,
                       PAGE=page_size, BLOCK=block)


def tier_admit(mark, page_list, count, slot_of_id, id_of_slot, stamp, state, src, dst, num, layer: int,
               num_pages: int, slots: int, window: int) -> None:
    _admit_kernel[(1,)](mark, page_list, count, slot_of_id, id_of_slot, stamp, state, src, dst, num, layer, num_pages, slots, window,
                        BLOCK=1024, num_warps=16)


def tier_remap(block_table, slot_of_id, bt_out, out_loc, loc_out, wsrc, wdst, wnum, layer: int, num_pages: int,
               page_size: int) -> None:
    block = 1024
    n = block_table.numel()
    _remap_kernel[(max(1, triton.cdiv(n, block)),)](block_table, n, slot_of_id, bt_out, out_loc, out_loc.numel(), loc_out,
                                                     wsrc, wdst, wnum, layer, num_pages, PAGE=page_size, BLOCK=block)


__all__ = ["tier_admit", "tier_mark", "tier_remap"]
