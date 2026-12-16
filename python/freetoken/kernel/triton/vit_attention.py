"""Fused bidirectional attention for vision towers: one image's queries over all of its keys, flash-style.

The scores never reach memory: each program holds a block of query rows of one head and walks every key block with an
online softmax. Unfused, a 4K image's [heads, L, L] scores are written, read and rewritten several times (the RX 6800
spent ~17 s of a 17 s encode on that), and the query-row chunking that bounds their size re-reads all of K and V once
per chunk, which grows as L^3.

A head size that is no power of two (72 in the Qwen3-VL tower) runs as two dot products, its largest power of two and
the rest padded to 16, instead of one padded to the next power of two (128 would waste 44% of the work).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _vit_attn_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    Lq, Lk, qk_scale,
    sq_h, sq_l, sk_h, sk_l, sv_h, sv_l, so_l, so_h,
    HEAD_DIM: tl.constexpr, D_LO: tl.constexpr, D_HI: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < Lq
    d_lo = tl.arange(0, D_LO)
    q_base = q_ptr + h * sq_h + rows[:, None] * sq_l
    q_lo = tl.load(q_base + d_lo[None, :], mask=row_ok[:, None], other=0.0)
    if D_HI > 0:
        d_hi = D_LO + tl.arange(0, D_HI)
        hi_ok = d_hi < HEAD_DIM
        q_hi = tl.load(q_base + d_hi[None, :], mask=row_ok[:, None] & hi_ok[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_M, D_LO], dtype=tl.float32)
    if D_HI > 0:
        acc_hi = tl.zeros([BLOCK_M, D_HI], dtype=tl.float32)
    for n0 in tl.range(0, Lk, BLOCK_N):
        keys = n0 + tl.arange(0, BLOCK_N)
        key_ok = keys < Lk
        k_base = k_ptr + h * sk_h + keys[:, None] * sk_l
        v_base = v_ptr + h * sv_h + keys[:, None] * sv_l
        k_lo = tl.load(k_base + d_lo[None, :], mask=key_ok[:, None], other=0.0)
        s = tl.dot(q_lo, tl.trans(k_lo))
        if D_HI > 0:
            k_hi = tl.load(k_base + d_hi[None, :], mask=key_ok[:, None] & hi_ok[None, :], other=0.0)
            s += tl.dot(q_hi, tl.trans(k_hi))
        # base-2 softmax: qk_scale carries log2(e)
        s = tl.where(key_ok[None, :], s * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p = p.to(k_lo.dtype)
        v_lo = tl.load(v_base + d_lo[None, :], mask=key_ok[:, None], other=0.0)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p, v_lo)
        if D_HI > 0:
            v_hi = tl.load(v_base + d_hi[None, :], mask=key_ok[:, None] & hi_ok[None, :], other=0.0)
            acc_hi = acc_hi * alpha[:, None] + tl.dot(p, v_hi)
        m_i = m_new

    o_base = o_ptr + rows[:, None] * so_l + h * so_h
    tl.store(o_base + d_lo[None, :], (acc_lo / l_i[:, None]).to(o_ptr.dtype.element_ty), mask=row_ok[:, None])
    if D_HI > 0:
        tl.store(
            o_base + d_hi[None, :], (acc_hi / l_i[:, None]).to(o_ptr.dtype.element_ty),
            mask=row_ok[:, None] & hi_ok[None, :],
        )


def _split_head_dim(head_dim: int) -> tuple[int, int]:
    lo = 1 << (head_dim.bit_length() - 1)
    rest = head_dim - lo
    return lo, (max(16, triton.next_power_of_2(rest)) if rest else 0)


def vit_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_m: int = 64, block_n: int = 64, num_warps: int = 4
) -> torch.Tensor:
    """softmax(q k^T / sqrt(d)) v of ``[heads, Lq, d]`` queries over ``[heads, Lk, d]`` keys and values (unit stride
    along d, any head and row strides): a block of an image's query rows against all of its keys.

    Returns ``[Lq, heads, d]`` contiguous, the layout the output projection reads as ``[Lq, heads * d]``.
    """
    heads, L, d = q.shape
    assert k.shape == v.shape and k.shape[0] == heads and k.shape[2] == d, (q.shape, k.shape)
    assert q.stride(2) == k.stride(2) == v.stride(2) == 1
    assert d >= 16, "tl.dot needs a 16-wide reduction"
    d_lo, d_hi = _split_head_dim(d)
    out = torch.empty(L, heads, d, dtype=q.dtype, device=q.device)
    _vit_attn_kernel[(triton.cdiv(L, block_m), heads)](
        q, k, v, out,
        L, k.shape[1], d**-0.5 * 1.4426950408889634,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), out.stride(0), out.stride(1),
        HEAD_DIM=d, D_LO=d_lo, D_HI=d_hi, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=num_warps,
    )
    return out


__all__ = ["vit_attention"]
