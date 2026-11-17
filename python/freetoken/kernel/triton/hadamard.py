"""Rows times a randomized Hadamard rotation, as a fast Walsh-Hadamard transform instead of a dense product.

TurboQuant's rotation is ``R = diag(signs) @ H / sqrt(d)``, ``H`` the Sylvester Hadamard matrix (``turboquant.hadamard_rotation``).
Multiplying rows by it as a dense ``d x d`` fp32 matrix reads the 1 MiB matrix (``d = 512``) and does ``d^2`` multiply-adds a row;
the transform does ``d log2 d`` additions and reads nothing but the rows. On the RX 6800, 64 rows of 512: 3.5 us against 28 us
(``x @ R.T``) and 18 us (``x @ R``) for the tuned dense kernel, with the same error against fp64.

Each stage pairs element ``j`` with ``j + d/2`` and interleaves their sum and difference, so every stage has the same shape;
``log2 d`` stages give ``x @ H`` in Sylvester order. Sums are fp32 and the result is rounded once.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("FT_FAST_HADAMARD", "1") != "0"  # 0: rotations run as dense products


@triton.jit
def _hadamard_rows_kernel(x_ptr, signs_ptr, out_ptr, M, stride_xm, stride_om, scale, D: tl.constexpr, LOG_D: tl.constexpr,
                          SIGN_FIRST: tl.constexpr, BLOCK_M: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask = offs_m[:, None] < M
    x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
    s = tl.load(signs_ptr + offs_d)
    if SIGN_FIRST:
        x = x * s[None, :]
    for _ in tl.static_range(LOG_D):
        a, b = tl.permute(tl.reshape(x, (BLOCK_M, 2, D // 2)), (0, 2, 1)).split()
        x = tl.interleave(a + b, a - b)
    x = x * scale
    if not SIGN_FIRST:
        x = x * s[None, :]
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_d[None, :], x.to(out_ptr.dtype.element_ty), mask=mask)


def signs_of(rotation: torch.Tensor) -> torch.Tensor | None:
    """The sign vector of a rotation built by ``turboquant.hadamard_rotation`` (it records it), or ``None`` for any other matrix."""
    signs = getattr(rotation, "_ft_hadamard_signs", None)
    return signs if ENABLED and signs is not None and signs.device == rotation.device else None


def hadamard_rows(x: torch.Tensor, signs: torch.Tensor, *, transpose: bool, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """``x @ R.T`` (``transpose``) or ``x @ R`` over the last axis, for ``R = diag(signs) @ H / sqrt(d)``, in fp32, written in
    ``out_dtype`` (default ``x.dtype``)."""
    d = x.shape[-1]
    assert d >= 2 and d & (d - 1) == 0 and signs.shape == (d,) and signs.dtype == torch.float32
    x2 = x.reshape(-1, d)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    out = torch.empty((m, d), dtype=out_dtype or x.dtype, device=x.device)
    if m:
        # x @ R.T = (x @ H) * signs / sqrt(d); x @ R = ((x * signs) @ H) / sqrt(d)   (H is symmetric)
        _hadamard_rows_kernel[(m,)](x2, signs, out, m, x2.stride(0), out.stride(0), d ** -0.5, D=d, LOG_D=d.bit_length() - 1,
                                    SIGN_FIRST=not transpose, BLOCK_M=1, num_warps=4 if d >= 512 else 1)
    return out.view(*x.shape[:-1], d)


def rotate_f32(x: torch.Tensor, rotation: torch.Tensor, *, transpose: bool = True) -> torch.Tensor:
    """``x.float() @ rotation.T`` (or ``@ rotation``), contiguous fp32: the fast transform for a Hadamard rotation, the dense product
    for any other."""
    signs = signs_of(rotation) if x.is_cuda else None
    if signs is not None and x.shape[-1] == signs.numel():
        return hadamard_rows(x, signs, transpose=transpose, out_dtype=torch.float32)
    return torch.matmul(x.float(), rotation.T if transpose else rotation).contiguous()


__all__ = ["ENABLED", "hadamard_rows", "rotate_f32", "signs_of"]
