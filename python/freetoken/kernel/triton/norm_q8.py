"""RMSNorm that also writes its output as the q8_1 blocks the quantized GEMV kernels read (``ggml.quantize_q8_1``), in one launch.

Each decode GEMV over a normalized activation needs that activation quantized to q8_1 first; ``ggml.mul_mat`` accepts it pre-made
(``xq=``), so a norm that emits both saves the separate quantize launch (a captured graph pays a dispatch gap for each).

A q8_1 block is 36 bytes for 32 values: ``d`` (fp16, amax / 127), ``s`` (fp16, the sum of the 32 inputs) and 32 int8 ``round(x / d)``;
a row is zero padded to a multiple of 512 values (``MATRIX_ROW_PADDING``). The quotient is taken as a multiply by the hardware reciprocal, which is what
the C++ quantizer's rounding matches best: 2 int8 values in 127,872 differ by one, against 28 with a correctly rounded divide. The input to the quantizer is the norm output as it is
stored, rounded to ``out_dtype``, which is what the separate kernel would have read.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

QK8_1 = 32
ROW_PADDING = 512
BLOCK_BYTES = 36


def q8_1_row_bytes(k: int) -> int:
    return -(-k // ROW_PADDING) * ROW_PADDING // QK8_1 * BLOCK_BYTES


@triton.jit
def _rmsnorm_q8_kernel(
    OUT, XQ, X, W, eps: tl.constexpr, H: tl.constexpr, ROW_BYTES: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    x = tl.load(X + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    y = (x * inv * w).to(OUT.dtype.element_ty)
    tl.store(OUT + row * H + cols, y, mask=mask)
    # quantize what was stored, 32 values per block; columns past H are zero, like the padded tail of the separate kernel
    v = tl.where(mask, y.to(tl.float32), 0.0)
    v2 = tl.reshape(v, (BLOCK // 32, 32))
    amax = tl.max(tl.abs(v2), axis=1)
    total = tl.sum(v2, axis=1)
    d = amax / 127.0
    q = tl.where(amax[:, None] == 0.0, 0.0, libdevice.round(v2 * libdevice.fast_dividef(1.0, d[:, None]))).to(tl.int8)
    blk = tl.arange(0, BLOCK // 32)
    live = blk < H // 32  # BLOCK is a power of two past H: its extra blocks lie beyond the row
    base = XQ + row * ROW_BYTES + blk * 36
    tl.store(base.to(tl.pointer_type(tl.float16), bitcast=True), d.to(tl.float16), mask=live)
    tl.store((base + 2).to(tl.pointer_type(tl.float16), bitcast=True), total.to(tl.float16), mask=live)
    j = tl.arange(0, 32)
    tl.store(XQ + row * ROW_BYTES + blk[:, None] * 36 + 4 + j[None, :], q, mask=live[:, None])


def rmsnorm_q8_1(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype, xq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(rmsnorm(x) in out_dtype, its q8_1 blocks)`` for ``x [M, H]`` contiguous; the blocks are ``[M, q8_1_row_bytes(H)]`` uint8
    (``xq`` supplies a zeroed buffer of that shape, for a caller that wants to check the kernel stays inside it)."""
    m, h = x.shape
    assert x.is_contiguous() and h % QK8_1 == 0
    row_bytes = q8_1_row_bytes(h)
    out = torch.empty((m, h), dtype=out_dtype, device=x.device)
    if xq is None:
        xq = torch.zeros((m, row_bytes), dtype=torch.uint8, device=x.device)  # the padded tail stays zero
    block = max(triton.next_power_of_2(h), QK8_1)
    _rmsnorm_q8_kernel[(m,)](out, xq, x, weight, eps, h, row_bytes, block, num_warps=8 if m < 1024 else 4)
    return out, xq
