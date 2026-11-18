"""Decode-sized GEMV over a packed ggml Q5_K weight with fp16 activations: the weights are dequantized in the kernel, the activations stay unquantized.

llama.cpp's MMVQ quantizes the activation to int8 blocks first, which costs about 2% per call on DeepSeek-V4.1's attention output and,
repeated through 40 layers, wrecks the answers; reading the packed rows while keeping the activation exact needs 3x fewer weight bytes than fp16.

A Q5_K block holds 256 values in 176 bytes: fp16 d, fp16 dmin, 12 bytes of 6-bit sub-block scales/mins, 32 bytes of fifth bits, 128 bytes of nibbles.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

Q5K_BLOCK_VALUES = 256
Q5K_BLOCK_BYTES = 176
Q5K_GEMV_MAX_M = 4

_TL_DTYPE = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}


@triton.jit
def _scale_min(s_ptrs, k: tl.constexpr, mask):
    """ggml's get_scale_min_k4 for sub-block ``k`` of one block's 12 scale bytes (one value per row)."""
    if k < 4:
        sc = tl.load(s_ptrs + k, mask=mask, other=0).to(tl.int32) & 63
        mn = tl.load(s_ptrs + k + 4, mask=mask, other=0).to(tl.int32) & 63
    else:
        hi = tl.load(s_ptrs + k + 4, mask=mask, other=0).to(tl.int32)
        sc = (hi & 15) | ((tl.load(s_ptrs + k - 4, mask=mask, other=0).to(tl.int32) >> 6) << 4)
        mn = (hi >> 4) | ((tl.load(s_ptrs + k, mask=mask, other=0).to(tl.int32) >> 6) << 4)
    return sc.to(tl.float32), mn.to(tl.float32)


@triton.jit
def _q5k_gemv_kernel(
    x_ptr, w_ptr, out_ptr, M, N, NB, stride_xm, stride_wn, stride_om,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, OUT: tl.constexpr,
):
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    rows = tl.arange(0, BLOCK_M)
    lane = tl.arange(0, 32)
    row_ptr = w_ptr + offs_n * stride_wn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for b in range(NB):
        blk = row_ptr + b * 176
        d = ((tl.load(blk, mask=n_mask, other=0).to(tl.uint16) | (tl.load(blk + 1, mask=n_mask, other=0).to(tl.uint16) << 8))
             .to(tl.float16, bitcast=True).to(tl.float32))
        dmin = ((tl.load(blk + 2, mask=n_mask, other=0).to(tl.uint16) | (tl.load(blk + 3, mask=n_mask, other=0).to(tl.uint16) << 8))
                .to(tl.float16, bitcast=True).to(tl.float32))
        qh = tl.load(blk[:, None] + 16 + lane[None, :], mask=n_mask[:, None], other=0).to(tl.int32)
        for j in tl.static_range(4):  # four runs of 32 bytes: the low nibbles are sub-block 2j, the high nibbles 2j + 1
            qs = tl.load(blk[:, None] + 48 + j * 32 + lane[None, :], mask=n_mask[:, None], other=0).to(tl.int32)
            lo = ((qs & 15) + 16 * ((qh >> (2 * j)) & 1)).to(tl.float32)
            hi = ((qs >> 4) + 16 * ((qh >> (2 * j + 1)) & 1)).to(tl.float32)
            sc0, mn0 = _scale_min(blk + 4, 2 * j, n_mask)
            sc1, mn1 = _scale_min(blk + 4, 2 * j + 1, n_mask)
            for m in tl.static_range(BLOCK_M):
                if m < M:
                    x_lo = tl.load(x_ptr + m * stride_xm + b * 256 + j * 64 + lane).to(tl.float32)
                    x_hi = tl.load(x_ptr + m * stride_xm + b * 256 + j * 64 + 32 + lane).to(tl.float32)
                    part = (d * sc0 * tl.sum(lo * x_lo[None, :], axis=1) - dmin * mn0 * tl.sum(x_lo, axis=0)
                            + d * sc1 * tl.sum(hi * x_hi[None, :], axis=1) - dmin * mn1 * tl.sum(x_hi, axis=0))
                    acc = tl.where(rows[:, None] == m, acc + part[None, :], acc)
    tl.store(out_ptr + rows[:, None] * stride_om + offs_n[None, :], acc.to(OUT), mask=(rows < M)[:, None] & n_mask[None, :])


def _launch(x: torch.Tensor, weight: torch.Tensor, rows: int, block_n: int, num_warps: int) -> torch.Tensor:
    t, k = x.shape
    out = torch.empty((t, rows), dtype=x.dtype, device=x.device)
    _q5k_gemv_kernel[(triton.cdiv(rows, block_n),)](
        x, weight, out, t, rows, k // Q5K_BLOCK_VALUES, x.stride(0), weight.stride(0), out.stride(0),
        BLOCK_M=triton.next_power_of_2(t), BLOCK_N=block_n, OUT=_TL_DTYPE[x.dtype], num_warps=num_warps,
    )
    return out


def q5k_gemv(x: torch.Tensor, weight: torch.Tensor, rows: int | None = None) -> torch.Tensor:
    """``x [t, K]`` (``t <= Q5K_GEMV_MAX_M``, ``K`` a multiple of 256) times the packed Q5_K ``weight [rows(+pad), K / 256 * 176]``, transposed -> ``[t, rows]``."""
    t, k = x.shape
    rows = weight.shape[0] if rows is None else rows
    assert k % Q5K_BLOCK_VALUES == 0 and weight.shape[1] == k // Q5K_BLOCK_VALUES * Q5K_BLOCK_BYTES and 1 <= t <= Q5K_GEMV_MAX_M
    return _launch(x, weight, rows, 2, 1)  # swept cold under CUDA-graph replay on gfx1030
