"""Decode-sized GEMV over a packed ggml MXFP4 weight, dequantized in the kernel.

A ggml MXFP4 block holds 32 values in 17 bytes: one E8M0 byte (the scale is 2 ** (e - 128) over the integer code values
0 1 2 3 4 6 8 12, with bit 3 the sign), then 16 bytes whose low nibbles are values 0-15 and high nibbles values 16-31.
Reading the packed rows moves 3.8x fewer bytes than fp16 and skips the separate dequantize pass that a draft expert fetch
otherwise pays (about 1.2 ms per 6 MiB matrix through torch ops).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MXFP4_BLOCK_VALUES = 32
MXFP4_BLOCK_BYTES = 17
MXFP4_GEMV_MAX_M = 8


@triton.jit
def _code_value(code):
    """The integer value of a 4-bit MXFP4 code (before the block scale)."""
    mag = code & 7
    value = tl.where(mag < 5, mag, tl.where(mag == 5, 6, tl.where(mag == 6, 8, 12)))
    return tl.where((code & 8) != 0, -value, value).to(tl.float32)


@triton.jit
def _mxfp4_gemv_kernel(
    x_ptr, w_ptr, out_ptr, M, N, NB, stride_xm, stride_wn, stride_om,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, OUT: tl.constexpr,
):
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    rows = tl.arange(0, BLOCK_M)
    lane = tl.arange(0, 16)
    row_ptr = w_ptr + offs_n * stride_wn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for b in range(NB):
        blk = row_ptr + b * 17
        scale = tl.exp2(tl.load(blk, mask=n_mask, other=0).to(tl.int32).to(tl.float32) - 128.0)
        qs = tl.load(blk[:, None] + 1 + lane[None, :], mask=n_mask[:, None], other=0).to(tl.int32)
        lo = _code_value(qs & 15)
        hi = _code_value(qs >> 4)
        for m in tl.static_range(BLOCK_M):
            if m < M:
                x_lo = tl.load(x_ptr + m * stride_xm + b * 32 + lane).to(tl.float32)
                x_hi = tl.load(x_ptr + m * stride_xm + b * 32 + 16 + lane).to(tl.float32)
                part = scale * (tl.sum(lo * x_lo[None, :], axis=1) + tl.sum(hi * x_hi[None, :], axis=1))
                acc = tl.where(rows[:, None] == m, acc + part[None, :], acc)
    tl.store(out_ptr + rows[:, None] * stride_om + offs_n[None, :], acc.to(OUT), mask=(rows < M)[:, None] & n_mask[None, :])


def mxfp4_gemv(x: torch.Tensor, weight: torch.Tensor, block_n: int = 8, num_warps: int = 2) -> torch.Tensor:
    """``x [t, K]`` (``t <= MXFP4_GEMV_MAX_M``, ``K`` a multiple of 32) times the packed weight ``[N, K / 32 * 17]`` uint8, transposed -> ``[t, N]`` fp32."""
    t, k = x.shape
    n = weight.shape[0]
    assert k % MXFP4_BLOCK_VALUES == 0 and weight.shape[1] == k // MXFP4_BLOCK_VALUES * MXFP4_BLOCK_BYTES
    assert 1 <= t <= MXFP4_GEMV_MAX_M and weight.dtype == torch.uint8 and weight.is_contiguous()
    out = torch.empty((t, n), dtype=torch.float32, device=x.device)
    _mxfp4_gemv_kernel[(triton.cdiv(n, block_n),)](
        x, weight, out, t, n, k // MXFP4_BLOCK_VALUES, x.stride(0), weight.stride(0), out.stride(0),
        BLOCK_M=triton.next_power_of_2(t), BLOCK_N=block_n, OUT=tl.float32, num_warps=num_warps,
    )
    return out
