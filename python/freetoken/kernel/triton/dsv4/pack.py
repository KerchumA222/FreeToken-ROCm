"""Quantize rows into a packed pool and read them back (DeepSeek-V4 / V4.1 KV storage formats).

``pack_rows`` reproduces the reference quantizers (``inference/kernel.py``) exactly:

* fp8_e8m0_b32  ``act_quant(x, 32, "ue8m0", e8m0)``: per 32-group ``s = 2**ceil(log2(max(amax, 1e-4) / 448))``,
                ``q = round_e4m3(clamp(x / s, +-448))``
* fp4_e4m3_b16  ``fp4_act_quant(x, 16, scale_dtype=e4m3)``: ``s = e4m3(max(amax, 6 * 2^-9) / 6)`` (round to
                nearest e4m3), ``q = round_e2m1(clamp(x / s, +-6))``
* fp4_e8m0_b32  ``fp4_act_quant(x, 32)``: ``s = 2**ceil(log2(max(amax, 6 * 2^-126) / 6))``, same e2m1 rounding
* fp8_e8m0_b64_rope  DeepSeek-V4 ``act_quant(x[:, :-64], 64, "ue8m0", e8m0)`` on the non-rope channels; the rope channels are
                stored as bf16
* bf16          a plain byte copy

Rows land at ``pool[row_ids[m]]`` (or ``pool[m]`` without ids), so the same launch serves the KV write
path (scatter into slots) and plain buffer conversion. ``unpack_rows`` is the inverse gather + dequant
(bf16-rounded like the reference cache); the kernels decode in-line instead of materializing rows:
``row_format.load_rows``, or ``row_format.load_rope_split`` for fp8_e8m0_b64_rope in the DeepSeek-V4 attention kernel.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.dsv4.fp8_linear import _log2_ceil
from freetoken.kernel.triton.fp4_codec import e4m3_codes, fp4_e4m3_scale, fp4_pack_pairs
from freetoken.kvcache.dsv4.row_format import BF16, RowFormat

from .row_format import ROPE_DIM, load_rows


@triton.jit
def _pack_turboquant_rows_kernel(x_ptr, pool_ptr, indices, norms_ptr, midpoints_ptr,
                                 stride_xm, D: tl.constexpr, ROW_BYTES: tl.constexpr,
                                 HALF_D: tl.constexpr, BLOCK: tl.constexpr):
    row_i = tl.program_id(0).to(tl.int64)
    byte_d = tl.arange(0, BLOCK)
    valid = byte_d < HALF_D
    d0, d1 = byte_d * 2, byte_d * 2 + 1
    x0 = tl.load(x_ptr + row_i * stride_xm + d0, valid, 0).to(tl.float32)
    x1 = tl.load(x_ptr + row_i * stride_xm + d1, valid, 0).to(tl.float32)
    r0, r1 = x0, x1
    # The caller supplies vectors already rotated by the shared TurboQuant basis.
    c0_lo, c0_hi = tl.full((BLOCK,), 0, tl.int32), tl.full((BLOCK,), 15, tl.int32)
    c1_lo, c1_hi = tl.full((BLOCK,), 0, tl.int32), tl.full((BLOCK,), 15, tl.int32)
    for _ in range(4):
        m0, m1 = (c0_lo + c0_hi) // 2, (c1_lo + c1_hi) // 2
        b0, b1 = tl.load(midpoints_ptr + m0), tl.load(midpoints_ptr + m1)
        a0, a1 = r0 >= b0, r1 >= b1
        c0_lo, c0_hi = tl.where(a0, m0 + 1, c0_lo), tl.where(a0, c0_hi, m0)
        c1_lo, c1_hi = tl.where(a1, m1 + 1, c1_lo), tl.where(a1, c1_hi, m1)
    packed = (c0_lo | (c1_lo << 4)).to(tl.uint8)
    slot = tl.load(indices + row_i).to(tl.int64)
    dst = pool_ptr + slot * ROW_BYTES
    tl.store(dst + byte_d, packed, valid)
    norm_bits = tl.load(norms_ptr + row_i).to(tl.float16).to(tl.uint16, bitcast=True)
    tl.store(dst + HALF_D, (norm_bits & 0xFF).to(tl.uint8))
    tl.store(dst + HALF_D + 1, (norm_bits >> 8).to(tl.uint8))


@triton.jit
def _pack_turboquant_hadamard_kernel(x_ptr, signs_ptr, pool_ptr, indices, midpoints_ptr, stride_xm, scale,
                                     D: tl.constexpr, LOG_D: tl.constexpr, ROW_BYTES: tl.constexpr, HALF_D: tl.constexpr):
    """One program per row, for a Hadamard rotation (``turboquant.hadamard_rotation``): the norm, the normalized row through a fast
    Walsh-Hadamard transform (``d log d`` additions, nothing read but the row), and the 4-bit codes. The dense fused kernel reads the
    whole ``d x d`` rotation for every row."""
    row_i = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, D)
    x = tl.load(x_ptr + row_i * stride_xm + k).to(tl.float32)
    norm = tl.maximum(tl.sqrt(tl.sum(x * x, axis=0)), 1.0e-12)
    v = tl.reshape(x / norm, (1, D))
    for _ in tl.static_range(LOG_D):  # pair j with j + D/2, interleave sum and difference: x @ H in Sylvester order
        a, b = tl.permute(tl.reshape(v, (1, 2, D // 2)), (0, 2, 1)).split()
        v = tl.interleave(a + b, a - b)
    rotated = tl.reshape(v, (D,)) * scale * tl.load(signs_ptr + k)  # x @ R.T = (x @ H) * signs / sqrt(d)
    r0, r1 = tl.reshape(rotated, (HALF_D, 2)).split()  # the even and the odd elements of each byte
    c0_lo, c0_hi = tl.full((HALF_D,), 0, tl.int32), tl.full((HALF_D,), 15, tl.int32)
    c1_lo, c1_hi = tl.full((HALF_D,), 0, tl.int32), tl.full((HALF_D,), 15, tl.int32)
    for _ in range(4):
        m0, m1 = (c0_lo + c0_hi) // 2, (c1_lo + c1_hi) // 2
        b0, b1 = tl.load(midpoints_ptr + m0), tl.load(midpoints_ptr + m1)
        a0, a1 = r0 >= b0, r1 >= b1
        c0_lo, c0_hi = tl.where(a0, m0 + 1, c0_lo), tl.where(a0, c0_hi, m0)
        c1_lo, c1_hi = tl.where(a1, m1 + 1, c1_lo), tl.where(a1, c1_hi, m1)
    dst = pool_ptr + tl.load(indices + row_i).to(tl.int64) * ROW_BYTES
    tl.store(dst + tl.arange(0, HALF_D), (c0_lo | (c1_lo << 4)).to(tl.uint8))
    norm_bits = norm.to(tl.float16).to(tl.uint16, bitcast=True)
    tl.store(dst + HALF_D, (norm_bits & 0xFF).to(tl.uint8))
    tl.store(dst + HALF_D + 1, (norm_bits >> 8).to(tl.uint8))


@triton.jit
def _pack_turboquant_fused_kernel(x_ptr, rot_ptr, pool_ptr, indices, midpoints_ptr, stride_xm,
                                  D: tl.constexpr, ROW_BYTES: tl.constexpr, HALF_D: tl.constexpr, BB: tl.constexpr):
    """One program per (row, tile of ``BB`` output bytes): the row's norm, the normalized row times the rotation, and the 4-bit codes of the
    tile's elements, so the decode-sized store is one launch instead of a cast, a norm, a divide, a GEMM and the pack."""
    row_i = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    k = tl.arange(0, D)
    x = tl.load(x_ptr + row_i * stride_xm + k).to(tl.float32)
    norm = tl.maximum(tl.sqrt(tl.sum(x * x, axis=0)), 1.0e-12)
    xn = x / norm
    byte_d = tile * BB + tl.arange(0, BB)
    valid = byte_d < HALF_D
    # rotated[j] = sum_k xn[k] * rotation[j, k] for the tile's even and odd elements
    r0 = tl.sum(tl.load(rot_ptr + (byte_d * 2)[:, None] * D + k[None, :], mask=valid[:, None], other=0.0) * xn[None, :], axis=1)
    r1 = tl.sum(tl.load(rot_ptr + (byte_d * 2 + 1)[:, None] * D + k[None, :], mask=valid[:, None], other=0.0) * xn[None, :], axis=1)
    c0_lo, c0_hi = tl.full((BB,), 0, tl.int32), tl.full((BB,), 15, tl.int32)
    c1_lo, c1_hi = tl.full((BB,), 0, tl.int32), tl.full((BB,), 15, tl.int32)
    for _ in range(4):
        m0, m1 = (c0_lo + c0_hi) // 2, (c1_lo + c1_hi) // 2
        b0, b1 = tl.load(midpoints_ptr + m0), tl.load(midpoints_ptr + m1)
        a0, a1 = r0 >= b0, r1 >= b1
        c0_lo, c0_hi = tl.where(a0, m0 + 1, c0_lo), tl.where(a0, c0_hi, m0)
        c1_lo, c1_hi = tl.where(a1, m1 + 1, c1_lo), tl.where(a1, c1_hi, m1)
    packed = (c0_lo | (c1_lo << 4)).to(tl.uint8)
    dst = pool_ptr + tl.load(indices + row_i).to(tl.int64) * ROW_BYTES
    tl.store(dst + byte_d, packed, valid)
    if tile == 0:
        norm_bits = norm.to(tl.float16).to(tl.uint16, bitcast=True)
        tl.store(dst + HALF_D, (norm_bits & 0xFF).to(tl.uint8))
        tl.store(dst + HALF_D + 1, (norm_bits >> 8).to(tl.uint8))



@triton.jit
def _fp8_e8m0_groups(x):
    """``[NG, GROUP]`` fp32 -> (e4m3 codes, ue8m0 exponents per group), as ``act_quant(..., "ue8m0")``."""
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    e = _log2_ceil(amax * (1.0 / 448.0))
    s = tl.exp2(e.to(tl.float32))
    q = tl.clamp(tl.math.div_rn(x, s[:, None]), -448.0, 448.0)
    return e4m3_codes(q), e


@triton.jit
def _pack_rows_kernel(
    x_ptr, out_ptr, idx_ptr, stride_xm,
    D: tl.constexpr, GROUP: tl.constexpr, ROW_BYTES: tl.constexpr, FMT: tl.constexpr, HAS_IDX: tl.constexpr,
):
    """One program per input row ``m``; writes packed bytes to pool row ``idx[m]`` (or ``m``). Negative ids are skipped."""
    m = tl.program_id(0).to(tl.int64)
    if HAS_IDX:
        row = tl.load(idx_ptr + m).to(tl.int64)
        if row < 0:
            return
    else:
        row = m
    dst = out_ptr + row * ROW_BYTES
    src = x_ptr + m * stride_xm

    if FMT == 0:
        offs_d = tl.arange(0, D)
        bits = tl.load(src + offs_d).to(tl.bfloat16).to(tl.uint16, bitcast=True)
        tl.store(dst + 2 * offs_d, (bits & 0xFF).to(tl.uint8))
        tl.store(dst + 2 * offs_d + 1, (bits >> 8).to(tl.uint8))
    elif FMT == 1:
        NG: tl.constexpr = D // GROUP
        offs_d = tl.arange(0, D)
        offs_g = tl.arange(0, NG)
        codes, e = _fp8_e8m0_groups(tl.reshape(tl.load(src + offs_d).to(tl.float32), [NG, GROUP]))
        tl.store(dst + offs_d, tl.reshape(codes, [D]))
        tl.store(dst + D + offs_g, (e + 127).to(tl.uint8))
    elif FMT == 4:
        # the rope channels form the last group: quantize all D / GROUP groups, then store that one raw
        NOPE: tl.constexpr = D - ROPE_DIM
        offs_d = tl.arange(0, D)
        offs_g = tl.arange(0, D // GROUP)
        xr = tl.load(src + offs_d)
        codes, e = _fp8_e8m0_groups(tl.reshape(xr.to(tl.float32), [D // GROUP, GROUP]))
        tl.store(dst + offs_d, tl.reshape(codes, [D]), mask=offs_d < NOPE)
        rope_dst = (dst + NOPE).to(tl.pointer_type(tl.bfloat16))
        tl.store(rope_dst + (offs_d - NOPE), xr.to(tl.bfloat16), mask=offs_d >= NOPE)
        # the rope group's scale slot is the first pad byte (the only one at D = 512); write 0 there
        tl.store(dst + NOPE + 2 * ROPE_DIM + offs_g, tl.where(offs_g < NOPE // GROUP, e + 127, 0).to(tl.uint8))
    else:
        # e2m1 pairs: even channels from one strided load, odd from another, so a byte is (lo | hi << 4)
        NG: tl.constexpr = D // GROUP
        HALF: tl.constexpr = GROUP // 2
        offs_h = tl.arange(0, D // 2)
        offs_g = tl.arange(0, NG)
        xe = tl.reshape(tl.load(src + 2 * offs_h).to(tl.float32), [NG, HALF])
        xo = tl.reshape(tl.load(src + 2 * offs_h + 1).to(tl.float32), [NG, HALF])
        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        if FMT == 2:
            s = fp4_e4m3_scale(amax)
            tl.store(dst + D // 2 + offs_g, e4m3_codes(s))
        else:
            amax = tl.maximum(amax, 6.0 * (2.0 ** -126))
            e = _log2_ceil(amax * (1.0 / 6.0))
            s = tl.exp2(e.to(tl.float32))
            tl.store(dst + D // 2 + offs_g, (e + 127).to(tl.uint8))
        tl.store(dst + offs_h, tl.reshape(fp4_pack_pairs(xe, xo, s), [D // 2]))


@triton.jit
def _unpack_rows_kernel(
    pool_ptr, idx_ptr, out_ptr, M,
    D: tl.constexpr, ROW_BYTES: tl.constexpr, FMT: tl.constexpr, BLOCK_T: tl.constexpr, HAS_IDX: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    valid = offs_t < M
    if HAS_IDX:
        rows = tl.load(idx_ptr + offs_t, mask=valid, other=0)
    else:
        rows = offs_t
    offs_d = tl.arange(0, D)
    vals = load_rows(pool_ptr, rows, valid, offs_d, D, ROW_BYTES, FMT)
    tl.store(
        out_ptr + offs_t[:, None].to(tl.int64) * D + offs_d[None, :],
        vals.to(out_ptr.dtype.element_ty), mask=valid[:, None],
    )


def pack_rows(
    x: torch.Tensor, fmt: RowFormat, pool: torch.Tensor | None = None, row_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize ``x [M, D]`` (bf16 / fp16 / fp32) into packed rows.

    With ``pool [rows, row_bytes] uint8`` and ``row_ids [M]``, row ``m`` is written to ``pool[row_ids[m]]``
    (the KV write path). Without a pool a fresh ``[M, row_bytes]`` uint8 tensor is returned.
    """
    assert x.dim() == 2, x.shape
    m, d = x.shape
    if fmt.code == 5:  # TurboQuant (kvcache.dsv4.v41_row_format)
        raise ValueError("TurboQuant rows require pack_turboquant_rows with the model's rotation and codebook")
    fmt.validate_dim(d)
    row_bytes = fmt.row_bytes(d)
    assert d & (d - 1) == 0 and d >= 16, f"pack_rows wants a power-of-two D >= 16, got {d}"
    assert fmt.rope in (0, fmt.group), f"pack_rows stores the rope channels as the last scale group, got {fmt}"
    if pool is None:
        assert row_ids is None
        pool = torch.empty((m, row_bytes), dtype=torch.uint8, device=x.device)
    else:
        assert pool.dtype == torch.uint8 and pool.shape[1] == row_bytes and pool.is_contiguous(), (pool.shape, row_bytes)
        assert row_ids is not None and row_ids.shape == (m,), (None if row_ids is None else row_ids.shape, m)
        row_ids = row_ids.contiguous()
    if m == 0:
        return pool
    if x.stride(1) != 1:
        x = x.contiguous()
    _pack_rows_kernel[(m,)](
        x, pool, row_ids if row_ids is not None else pool, x.stride(0),
        D=d, GROUP=fmt.group or d, ROW_BYTES=row_bytes, FMT=fmt.code, HAS_IDX=row_ids is not None,
        num_warps=4,
    )
    return pool


# FT_FUSE_TQ_PACK=1: decode-sized TurboQuant stores (up to 16 rows) run as one kernel
_FUSED_PACK = os.environ.get("FT_FUSE_TQ_PACK", "0") == "1"
_FUSED_PACK_MAX_ROWS = 16


def pack_turboquant_rows(
    x: torch.Tensor, pool: torch.Tensor, row_ids: torch.Tensor, rotation: torch.Tensor, midpoints: torch.Tensor,
) -> torch.Tensor:
    """Store one DSV41 shared K/V latent per TurboQuant row (codes plus an fp16 norm)."""
    assert x.ndim == 2 and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    rows, dim = x.shape
    row_bytes = dim // 2 + 2
    assert dim >= 2 and dim & (dim - 1) == 0
    assert pool.dtype == torch.uint8 and pool.shape[1] == row_bytes and pool.is_contiguous()
    assert row_ids.shape == (rows,) and rotation.shape == (dim, dim) and midpoints.shape == (15,)
    if not rows:
        return pool
    from freetoken.kernel.triton.hadamard import signs_of

    signs = signs_of(rotation) if x.is_cuda else None
    if signs is not None and rows <= _FUSED_PACK_MAX_ROWS and x.stride(1) == 1:
        _pack_turboquant_hadamard_kernel[(rows,)](
            x, signs, pool, row_ids, midpoints, x.stride(0), dim ** -0.5, dim, dim.bit_length() - 1, row_bytes, dim // 2,
            num_warps=4 if dim >= 512 else 1,
        )
        return pool
    if _FUSED_PACK and rows <= _FUSED_PACK_MAX_ROWS and x.is_cuda and rotation.dtype == torch.float32 and rotation.is_contiguous():
        bb = 16
        _pack_turboquant_fused_kernel[(rows, triton.cdiv(dim // 2, bb))](
            x, rotation, pool, row_ids, midpoints, x.stride(0), dim, row_bytes, dim // 2, bb, num_warps=4,
        )
        return pool
    x32 = x.float()
    norms = torch.linalg.vector_norm(x32, dim=-1).clamp_min(1.0e-12)
    from freetoken.kernel.triton.hadamard import rotate_f32  # noqa: F811

    rotated = rotate_f32(x32 / norms.unsqueeze(-1), rotation)
    norms = norms.contiguous()
    _pack_turboquant_rows_kernel[(rows, 1)](
        rotated, pool, row_ids, norms, midpoints, rotated.stride(0), dim, row_bytes, dim // 2,
        triton.next_power_of_2(dim // 2), num_warps=4,
    )
    return pool


def unpack_rows(
    pool: torch.Tensor, fmt: RowFormat, dim: int, row_ids: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16, *, rotation: torch.Tensor | None = None,
    centroids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather ``pool[row_ids]`` (or every row) and dequantize to ``[M, dim]`` in ``out_dtype``."""
    fmt.validate_dim(dim)
    assert pool.dtype == torch.uint8 and pool.shape[1] == fmt.row_bytes(dim) and pool.is_contiguous(), pool.shape
    m = pool.shape[0] if row_ids is None else row_ids.numel()
    out = torch.empty((m, dim), dtype=out_dtype, device=pool.device)
    if m == 0:
        return out
    if fmt.code == 5:  # TurboQuant
        if rotation is None or centroids is None:
            raise ValueError("TurboQuant row reads require the rotation and centroid table")
        rows = torch.arange(pool.shape[0], device=pool.device) if row_ids is None else row_ids.to(torch.long)
        packed = pool.index_select(0, rows).contiguous()
        codes = torch.empty((m, dim), dtype=torch.long, device=pool.device)
        bytes_ = packed[:, : dim // 2]
        codes[:, 0::2] = (bytes_ & 0xF).long()
        codes[:, 1::2] = (bytes_ >> 4).long()
        norm = packed[:, dim // 2 : dim // 2 + 2].contiguous().view(torch.float16).reshape(m).float()
        rotated = centroids[codes] * norm.unsqueeze(-1)
        return (rotated @ rotation).to(out_dtype)
    block_t = 16
    _unpack_rows_kernel[(triton.cdiv(m, block_t),)](
        pool, row_ids if row_ids is not None else pool, out, m,
        D=dim, ROW_BYTES=fmt.row_bytes(dim), FMT=fmt.code, BLOCK_T=block_t, HAS_IDX=row_ids is not None,
        num_warps=4,
    )
    return out


def quant_roundtrip(x: torch.Tensor, fmt: RowFormat) -> torch.Tensor:
    """``unpack(pack(x))`` -- the value the cache will hand back; the reference's ``inplace=True`` semantics."""
    if fmt is BF16:
        return x.to(torch.bfloat16)
    return unpack_rows(pack_rows(x, fmt), fmt, x.shape[1], out_dtype=torch.bfloat16)


__all__ = ["pack_rows", "unpack_rows", "quant_roundtrip"]
