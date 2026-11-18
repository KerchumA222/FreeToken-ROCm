"""Decode-sized grouped GEMV over a block-diagonal fp16 / bf16 weight: ``tgd,grd->tgr`` for a few rows.

The reference runs this as a grouped einsum; for one token that is a skinny batched matmul that hipBLASLt tiles
poorly (1.7 ms per layer on gfx1030 for the 8192 x 4096 ``wo_a``), where the weight read alone takes about 0.15 ms.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

GROUPED_GEMV_MAX_M = 4  # bound the unrolled row loop's register footprint

_TL_DTYPE = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}


@triton.jit
def _grouped_gemv_kernel(
    x_ptr, w_ptr, out_ptr, M, N, K, stride_xm, stride_xg, stride_wn, stride_om,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, OUT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    rows = tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    w_row = (g * N + offs_n)[:, None] * stride_wn
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + w_row + offs_k[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
        for m in tl.static_range(BLOCK_M):
            if m < M:
                x = tl.load(x_ptr + m * stride_xm + g * stride_xg + offs_k).to(tl.float32)
                part = tl.sum(w * x[None, :], axis=1)
                acc = tl.where(rows[:, None] == m, acc + part[None, :], acc)
    out_ptrs = out_ptr + rows[:, None] * stride_om + (g * N + offs_n)[None, :]
    tl.store(out_ptrs, acc.to(OUT), mask=(rows < M)[:, None] & n_mask[None, :])


def _launch(x: torch.Tensor, weight: torch.Tensor, block_n: int, block_k: int, num_warps: int) -> torch.Tensor:
    t, groups, k = x.shape
    n = weight.shape[0] // groups
    out = torch.empty((t, weight.shape[0]), dtype=x.dtype, device=x.device)
    _grouped_gemv_kernel[(triton.cdiv(n, block_n), groups)](
        x, weight, out, t, n, k, x.stride(0), x.stride(1), weight.stride(0), out.stride(0),
        BLOCK_M=triton.next_power_of_2(t), BLOCK_N=block_n, BLOCK_K=block_k, OUT=_TL_DTYPE[x.dtype], num_warps=num_warps,
    )
    return out


def grouped_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x [t, G, K]`` and ``weight [G * N, K]`` (``t <= GROUPED_GEMV_MAX_M``) -> ``[t, G * N]`` in ``x.dtype``."""
    t, groups, k = x.shape
    gn, k_w = weight.shape
    assert k == k_w and gn % groups == 0 and 1 <= t <= GROUPED_GEMV_MAX_M, (x.shape, weight.shape)
    # swept cold (weights read from VRAM, not cache) on gfx1030: 4 rows x 1024 values with 8 warps is 1.9x the old 8 x 512 x 4
    block_k = next(b for b in (1024, 512, 256, 128, 64) if k % b == 0)
    return _launch(x.contiguous(), weight, 4, block_k, 8)
