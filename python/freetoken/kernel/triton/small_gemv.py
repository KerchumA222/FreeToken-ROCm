"""``x @ W.T`` for a handful of rows against a small dense weight (MoE routers).

rocBLAS runs these as large Tensile GEMM tiles on RDNA, and a broadcast multiply-and-sum
materializes an ``[M, N, K]`` temporary. This reads each weight row once for every
activation row, accumulates in fp32, and is graph-capturable.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

# A speculative verify at depth k presents k + 1 rows to every one of these GEMVs. Past this
# they would go to rocBLAS, which runs an M <= 8 fp16 GEMV as a large Tensile tile (a depth-4
# verify, 5 rows, cost 109 ms a round against 73 ms at depth 3).
MAX_ROWS = 8
_LEGACY_ROWS = 4


@triton.jit
def _small_gemv_kernel(
    x_ptr, w_ptr, o_ptr, side_w_ptr, side_o_ptr, M, N, K,
    stride_xm, stride_wn, stride_om,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_SIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    side_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
        if HAS_SIDE and pid == 0:
            side_w = tl.load(side_w_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            side_acc += tl.sum(x * side_w[None, :], axis=1)
    tl.store(o_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
             acc.to(o_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])
    if HAS_SIDE and pid == 0:
        tl.store(side_o_ptr + offs_m, tl.sigmoid(side_acc), mask=mask_m)


def small_gemv(x: torch.Tensor, w: torch.Tensor, block_n: int = 4, block_k: int = 256,
               num_warps: int = 2, side_weight: torch.Tensor | None = None,
               side_output: torch.Tensor | None = None,
               block_m: int | None = None) -> torch.Tensor:
    """``x [M, K] @ w [N, K].T -> [M, N]`` in ``x.dtype``, for ``M <= MAX_ROWS``.

    Optionally calculate ``sigmoid(x @ side_weight)`` into ``side_output`` in the same
    launch. The auxiliary reduction is assigned to the first expert tile only.
    ``block_m`` can reduce the row tile for decode-sized inputs; by default the legacy
    four-row tile is retained up to four rows, an eight-row tile above that.
    """
    M, K = x.shape
    N = w.shape[0]
    assert M <= MAX_ROWS and w.shape[1] == K and x.stride(1) == 1 and w.stride(1) == 1
    if block_m is None:
        if M == 1 and x.is_cuda and _is_gfx1030(x.device.index):
            block_m = 1
        else:
            block_m = _LEGACY_ROWS if M <= _LEGACY_ROWS else MAX_ROWS
    if block_m not in (1, 2, 4, 8) or block_m < triton.next_power_of_2(M):
        raise ValueError("block_m must be 1, 2, 4 or 8 and cover every input row")
    if (side_weight is None) != (side_output is None):
        raise ValueError("side_weight and side_output must be provided together")
    if side_weight is not None:
        if side_weight.shape != (K,) or side_weight.stride(0) != 1:
            raise ValueError("side_weight must be a contiguous vector matching the input width")
        if side_weight.device != x.device:
            raise ValueError("side_weight must be on the input device")
        if side_output.shape != (M,) or side_output.dtype != torch.float32:
            raise ValueError("side_output must be a float32 vector with one value per input row")
        if side_output.device != x.device or side_output.stride(0) != 1:
            raise ValueError("side_output must be contiguous and on the input device")
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    _small_gemv_kernel[(triton.cdiv(N, block_n),)](
        x, w, out,
        side_weight if side_weight is not None else w,
        side_output if side_output is not None else out,
        M, N, K, x.stride(0), w.stride(0), out.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        HAS_SIDE=side_weight is not None,
        num_warps=num_warps,
    )
    return out


@functools.lru_cache(maxsize=None)
def _is_gfx1030(device_index: int | None) -> bool:
    return (torch.version.hip is not None
            and torch.cuda.get_device_properties(device_index).gcnArchName.startswith("gfx1030"))


def flash_next_gemv_config(rows: int, n: int, k: int, device_index: int | None = None) -> tuple[int, int, int]:
    """Decode configurations measured on the RX 6800; other shapes keep the old launch."""
    if rows == 1 and _is_gfx1030(device_index):
        if (n, k) == (336, 10240):
            return 2, 2048, 4
        if (n, k) == (512, 2560):
            return 2, 1024, 2
        if (n, k) == (640, 2560):
            return 2, 1024, 2
    if rows == 4 and (n, k) == (256, 2560) and _is_gfx1030(device_index):
        return 2, 2048, 4
    if _is_gfx1030(device_index):
        # RX 6800 sweep over 1-8 rows (benchmarks/bench_small_gemv_rows.py): the hyper-connection
        # up projection is 2-3x faster with narrow k tiles at every row count, the others at 2+ rows
        if (n, k) == (10240, 320):
            return 2, 512, 2
        if rows > 1 and (n, k) in ((256, 2560), (512, 2560)):
            return 2, 1024, 2
        if rows > _LEGACY_ROWS and (n, k) == (320, 10240):
            return 2, 1024, 2
    if rows > _LEGACY_ROWS:
        return 1, 1024, 2   # the eight-row activation tile is held in registers: keep it narrow
    return 1, 2048, 2


# Bigger weights are left to rocBLAS: the lm_head class of GEMV is bandwidth-bound there too.
_DENSE_MAX_ELEMS = 64 << 20


def _pick_orientation(x: torch.Tensor, w: torch.Tensor) -> bool:
    from freetoken.env import ENV

    return (ENV.PREFILL_GEMM_PICK and x.is_cuda and w.dim() == 2 and w.dtype == x.dtype
            and not torch.cuda.is_current_stream_capturing())


@functools.cache
def gemv_tunable():
    """The small GEMV's entry in the launch-settings table (``freetoken.fusion.library``): ``backend`` (``small``: this kernel,
    ``library``: ``F.linear``, hipBLASLt / rocBLAS) and this kernel's tiles, per weight shape and row count."""
    from freetoken.fusion.library import Tunable

    return Tunable("small_gemv", (_small_gemv_kernel,))


def gemv_shape(w: torch.Tensor) -> tuple:
    return (w.shape[0], w.shape[1], str(w.dtype).removeprefix("torch."))


def gemv_default(rows: int, n: int, k: int, device_index: int | None = None) -> dict:
    """The hand-measured policy as launch settings: where a search starts."""
    block_n, block_k, warps = flash_next_gemv_config(rows, n, k, device_index)
    return {"backend": "small", "block_n": block_n, "block_k": block_k, "warps": warps}


def _measured(rows: int, w: torch.Tensor, x: torch.Tensor) -> dict | None:
    from freetoken.fusion import library

    return library.lookup(gemv_tunable(), gemv_shape(w), rows, x.device.index, warn_up_to=MAX_ROWS)


def dense_linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None, *, untuned: str = "small",
                 tuning: dict | None = None) -> torch.Tensor:
    """``F.linear`` for a dense weight, through :func:`small_gemv` at decode sizes on HIP.

    rocBLAS runs an M<=4 fp16 GEMV as a large Tensile tile on RDNA: 85-540 us for weights
    a few MB wide (Qwen3.8-Flash-Next's QSA indexer, a dense GDN out_proj). This reads
    the weight once in a few us.

    Which of the two runs, and with which tiles, is measured per GPU, weight shape and row count (``fusion.library``, case
    ``small_gemv``; ``FT_FUSION_MISSES`` lists the shapes a run met without a measurement). Unmeasured shapes run this kernel with
    the hand policy (``untuned="small"``) or the library (``"library"``). ``tuning`` overrides both."""
    rows = x.numel() // x.shape[-1] if x.dim() else 0
    if rows > MAX_ROWS and _pick_orientation(x, w):
        from freetoken.kernel.gemm_pick import flipped_linear, pick, row_bucket

        x2 = x.reshape(rows, -1)
        out = pick(("dense", row_bucket(rows), w.shape[0], w.shape[1], w.dtype),
                   (lambda: torch.nn.functional.linear(x2, w), lambda: flipped_linear(x2, w)))
        out = out.reshape(*x.shape[:-1], w.shape[0])
        return out + b.to(out.dtype) if b is not None else out
    if (torch.version.hip is None or not x.is_cuda or rows == 0 or rows > MAX_ROWS
            or w.dim() != 2 or w.dtype != x.dtype or w.stride(1) != 1
            or w.numel() > _DENSE_MAX_ELEMS):
        return torch.nn.functional.linear(x, w, b)
    s = tuning or _measured(rows, w, x)
    if s is None:
        if untuned == "library":
            return torch.nn.functional.linear(x, w, b)
        s = gemv_default(rows, w.shape[0], w.shape[1], x.device.index)
    if s["backend"] == "library":
        return torch.nn.functional.linear(x, w, b)
    out = small_gemv(x.reshape(rows, -1).contiguous(), w,
                     block_n=s["block_n"], block_k=s["block_k"], num_warps=s["warps"])
    out = out.reshape(*x.shape[:-1], w.shape[0])
    return out + b.to(out.dtype) if b is not None else out


__all__ = ["small_gemv", "dense_linear", "flash_next_gemv_config", "gemv_default", "gemv_shape", "gemv_tunable", "MAX_ROWS"]
