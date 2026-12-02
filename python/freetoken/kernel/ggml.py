"""llama.cpp's ggml-cuda kernels (vendored under ``csrc/ggml``) as a tvm-ffi module: prebuilt in the kernel cache, else compiled on first use.

Weights stay in their packed ggml blocks. ``mul_mat`` / ``mul_mat_id`` pick MMVQ or MMQ the way llama.cpp's mul_mat / mul_mat_id do.
Activations are fp32, bf16 or fp16 and are quantized to q8_1 first; results come out in the activation dtype and are accumulated in fp32.
"""

from __future__ import annotations

import functools
import pathlib
from typing import TYPE_CHECKING

import torch

from .utils import _is_rocm, load_aot

if TYPE_CHECKING:
    from tvm_ffi import Module

_ROOT = pathlib.Path(__file__).parent / "csrc" / "ggml"


def load_module(build_directory: str | None = None) -> Module:
    cuda_dir = _ROOT / "ggml-cuda"
    sources = [
        _ROOT / "freetoken" / "ggml_shim.cu",
        _ROOT / "freetoken" / "ggml_ops.cu",
        *(cuda_dir / f for f in ("mmvq.cu", "mmq.cu", "mmid.cu", "quantize.cu", "convert.cu", "getrows.cu")),
        *sorted((cuda_dir / "template-instances").glob("mmq-instance-*.cu")),
    ]
    if _is_rocm():
        flags = ["-ffast-math", "-DGGML_USE_HIP"]
    else:
        # a multi-arch kernel-cache build is ~6x smaller with compressed SASS
        flags = ["-use_fast_math", "--extended-lambda", "--compress-mode=size"]
    return load_aot(
        "ggml",
        cuda_files=[str(s) for s in sources],
        extra_cuda_cflags=flags,
        extra_include_paths=[str(_ROOT / "include"), str(_ROOT / "src"), str(cuda_dir)],
        build_directory=build_directory,
    )


@functools.cache
def _module() -> Module:
    return load_module()


@functools.cache
def _mmq_tail_bytes(ggml_type: int, k: int) -> int:
    return _module().mmq_tail_bytes(ggml_type, k)


def _check_mmq_tail(w: torch.Tensor, ggml_type: int, k: int) -> None:
    """MMQ tiles read up to MATRIX_ROW_PADDING values past the last row of ``w``, so its storage must hold them."""
    tail = _mmq_tail_bytes(ggml_type, k)
    if tail == 0 or w.numel() == 0:
        return
    end = w.storage_offset() + sum((n - 1) * s for n, s in zip(w.shape, w.stride())) + 1
    if end + tail > w.untyped_storage().nbytes():
        raise ValueError(f"ggml type {ggml_type} K={k} weight needs {tail} bytes of zero padding after its last row for MMQ")


def mul_mat(w: torch.Tensor, ggml_type: int, x: torch.Tensor, *, out: torch.Tensor | None = None, xq: torch.Tensor | None = None) -> torch.Tensor:
    """``x[M, K] @ w[N, K]^T`` in ``x``'s dtype with ``w`` packed as ``[N, row_bytes]`` uint8, or written into the ``[M, N]`` view ``out``.

    Batched over a leading dim, ``x[G, M, K]`` and ``w[G, N, row_bytes]`` give ``[G, M, N]``, channel ``g`` by weight ``g``, in one launch.
    ``x`` and ``out`` may be views with strided rows and channels (``[M, G, K]`` transposed, say) as long as the last dim is contiguous.
    ``xq`` is ``quantize_q8_1(x)`` of a 2D ``x``: the vector kernel reads it instead of quantizing ``x`` again.
    """
    *lead, m, k = x.shape
    if out is None:
        out = torch.empty(*lead, m, w.shape[-2], dtype=x.dtype, device=x.device)
    if not uses_mmvq(ggml_type, m):
        if not uses_mmq(ggml_type, m, 0):
            # no matrix kernel for this type (IQ1_M): llama.cpp's fallback, dequantize and run a dense GEMM
            return torch.mm(x, dequantize(w.contiguous(), ggml_type, k, x.dtype).t(), out=out)
        _check_mmq_tail(w, ggml_type, k)
        if m >= _PICK_MIN_ROWS and _pick_enabled():
            return _mul_mat_pick(w, ggml_type, x, out)
    # the kernels read strided rows that start 16-byte aligned (MMQ's quantizer loads 4 values at a time)
    if not x.is_contiguous() and (x.stride(-1) != 1 or x.data_ptr() % 16 or any(s * x.element_size() % 16 for s in x.stride()[:-1])):
        x = x.contiguous()
    _module().mul_mat(w, ggml_type, x, out, xq)
    return out


# FREETOKEN_PREFILL_GEMM_PICK: from this many rows MMQ competes with dequantize + rocBLAS GEMM
_PICK_MIN_ROWS = 256


def _pick_enabled() -> bool:
    from freetoken.env import ENV

    return ENV.PREFILL_GEMM_PICK and not torch.cuda.is_current_stream_capturing()


def _mul_mat_pick(w: torch.Tensor, ggml_type: int, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``mul_mat`` at prefill sizes: MMQ, or the dequantized weight through either GEMM orientation, whichever
    ran fastest for this shape (:mod:`freetoken.kernel.gemm_pick`)."""
    from .gemm_pick import flipped_linear, pick, row_bucket

    m, k = x.shape
    x = x.contiguous()

    def mmq():
        _module().mul_mat(w, ggml_type, x, out, None)
        return out

    def dense(flip):
        def run():
            wd = dequantize(w.contiguous(), ggml_type, k, x.dtype)
            if flip:
                out.copy_(flipped_linear(x, wd))
            else:
                torch.mm(x, wd.t(), out=out)
            return out
        return run

    return pick(("ggml", ggml_type, row_bucket(m), w.shape[0], k, x.dtype), (mmq, dense(False), dense(True)))


def quantize_q8_1(x: torch.Tensor) -> torch.Tensor:
    """``x[M, K]`` as the vector kernel's q8_1 blocks, to share among GEMVs that read the same ``x``."""
    m, k = x.shape
    out = torch.empty(m, _q8_1_row_bytes(k), dtype=torch.uint8, device=x.device)
    _module().quantize_q8_1(x.contiguous(), out)
    return out


@functools.cache
def _q8_1_row_bytes(k: int) -> int:
    return _module().q8_1_row_bytes(k)


@functools.cache
def uses_mmq(ggml_type: int, m: int, n_experts: int = 0) -> bool:
    """Whether ggml's matrix kernel takes ``m`` rows on this GPU (``n_experts`` > 0 for the expert GEMM): ``mul_mat`` runs it where ``uses_mmvq`` is false and has no kernel where both are."""
    return _module().uses_mmq(ggml_type, m, n_experts)


@functools.cache
def uses_mmvq(ggml_type: int, m: int) -> bool:
    """Whether ``mul_mat`` of ``m`` rows on this GPU runs the vector kernel, the one that reads ``xq``."""
    return _module().uses_mmvq(ggml_type, m)


_SHARE_Q8 = __import__("os").environ.get("FT_SHARE_Q8", "1") != "0"
_q8_scope: dict | None = None


@__import__("contextlib").contextmanager
def shared_q8():
    """Inside this block, every quantized GEMV that reads the same activation shares one ``quantize_q8_1`` of it (``q8_of``): the
    caller promises that no activation it reads changes inside the block (a MoE block's input, read by its shared expert and its
    routed experts). The blocks are dropped when it exits. ``FT_SHARE_Q8=0`` turns the sharing off."""
    global _q8_scope
    outer = _q8_scope
    if outer is None and _SHARE_Q8:
        _q8_scope = {}
    try:
        yield
    finally:
        if outer is None:
            _q8_scope = None


def q8_of(x: torch.Tensor) -> torch.Tensor:
    """``quantize_q8_1(x)`` for ``x[M, K]``; inside :func:`shared_q8`, made once per activation (keyed by address, shape, strides,
    dtype and version) for every GEMV that reads it."""
    made = getattr(x, "_ft_q8", None)  # blocks its producer wrote with it (kernel/triton/norm_q8.py, generated norms)
    if made is not None and made.shape[0] == x.shape[0]:
        return made
    if _q8_scope is None:
        return quantize_q8_1(x)
    base = x._base if x._base is not None else x
    try:
        version = base._version
    except RuntimeError:  # an inference-mode tensor has no version counter: the block's promise is all there is
        version = None
    key = (x.data_ptr(), tuple(x.shape), tuple(x.stride()), x.dtype, version)
    xq = _q8_scope.get(key)
    if xq is None:
        xq = _q8_scope[key] = quantize_q8_1(x)
    return xq


@functools.cache
def _has(name: str) -> bool:
    """Whether the loaded extension exports ``name`` (a prebuilt library from before an op was added does not)."""
    try:
        getattr(_module(), name)
        return True
    except (AttributeError, RuntimeError):
        return False


def mul_mat_id(
    w: torch.Tensor, ggml_type: int, x: torch.Tensor, ids: torch.Tensor, scale: torch.Tensor | None = None, inactive: bool = False,
    xq: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-route expert GEMM over ``w[E, N, row_bytes]``: returns ``[T, k, N]`` in ``x``'s dtype; ``x`` is ``[T, K]`` (shared by the k routes) or ``[T, k, K]``.

    ``scale`` is an fp32 ``[E]`` view (strided is fine) that multiplies each NVFP4 expert's rows; it needs ``T <= mmvq_max_tokens``.
    ``inactive`` says ``ids`` may hold -1 (hybrid decode's CPU routes, route skip's dropped routes): those rows come back zero. Above ``mmvq_max_tokens`` it costs a memset and a zeroing pass; without it a -1 there writes out of bounds.
    """
    t, top_k = ids.shape
    out = torch.empty(t, top_k, w.shape[1], dtype=x.dtype, device=x.device)
    if t > mmvq_max_tokens(ggml_type):
        if not uses_mmq(ggml_type, t, w.shape[0]):
            return _mul_mat_id_dequant(w, ggml_type, x, ids, out)
        _check_mmq_tail(w, ggml_type, x.shape[-1])
    x3 = (x.unsqueeze(1) if x.dim() == 2 else x).contiguous()
    if xq is not None and t <= mmvq_max_tokens(ggml_type) and _has("mul_mat_id_q8"):
        _module().mul_mat_id_q8(w, ggml_type, x3, ids, out, scale, inactive, xq)
    else:
        _module().mul_mat_id(w, ggml_type, x3, ids, out, scale, inactive)
    return out


def _mul_mat_id_dequant(w: torch.Tensor, ggml_type: int, x: torch.Tensor, ids: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``mul_mat_id`` for a type with no matrix kernel (IQ1_M): one dense GEMM per routed expert over its dequantized rows."""
    k = x.shape[-1]
    for e in ids.unique().tolist():
        t_idx, j_idx = (ids == e).nonzero(as_tuple=True)
        if e < 0:  # an inactive route (route skip, the other expert bank): zero
            out[t_idx, j_idx] = 0
            continue
        a = x[t_idx] if x.dim() == 2 else x[t_idx, j_idx]
        out[t_idx, j_idx] = a @ dequantize(w[e].contiguous(), ggml_type, k, x.dtype).t()
    return out


def mul_mat_id_glu(
    w: torch.Tensor,
    ggml_type: int,
    x: torch.Tensor,
    ids: torch.Tensor,
    glu: str,
    limit: float = 0.0,
    gate_scale: torch.Tensor | None = None,
    up_scale: torch.Tensor | None = None,
    xq: torch.Tensor | None = None,
) -> torch.Tensor:
    """``glu(gate, up)`` per route in one pass for small ``T``: ``w[E, 2I, row_bytes]`` holds gate rows then up rows; returns ``[T, k, I]`` in ``x``'s dtype.

    ``glu`` is one of ``swiglu``, ``geglu`` (tanh GELU), ``swiglu_oai`` (alpha 1.702, limit 7) and ``swiglu_clamp`` (alpha 1, clamped at ``limit``).
    ``gate_scale`` / ``up_scale`` are fp32 ``[E]`` views that multiply each NVFP4 expert's gate / up results before the glu.
    """
    t, top_k = ids.shape
    out = torch.empty(t, top_k, w.shape[1] // 2, dtype=x.dtype, device=x.device)
    if xq is not None and _has("mul_mat_id_glu_q8"):
        _module().mul_mat_id_glu_q8(w, ggml_type, x.contiguous(), ids, out, glu, limit, gate_scale, up_scale, xq)
    else:
        _module().mul_mat_id_glu(w, ggml_type, x.contiguous(), ids, out, glu, limit, gate_scale, up_scale)
    return out


def moe_weighted_sum(y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``sum_j weights[t, j] * y[t, j, :]`` over ``y[T, k, N]``, accumulated in fp32 and returned in ``y``'s dtype."""
    out = torch.empty(y.shape[0], y.shape[2], dtype=y.dtype, device=y.device)
    _module().moe_weighted_sum(y.contiguous(), weights.float().contiguous(), out)
    return out


@functools.cache
def mmvq_max_tokens(ggml_type: int) -> int:
    """Largest token count the small-batch MoE kernels take on this GPU."""
    return _module().mmvq_max_tokens(ggml_type)


def dequantize(w: torch.Tensor, ggml_type: int, k: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    out = torch.empty(w.numel() // w.shape[-1], k, dtype=dtype, device=w.device)
    _module().dequantize(w, ggml_type, k, out)
    return out


def get_rows(w: torch.Tensor, ggml_type: int, k: int, ids: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    out = torch.empty(ids.shape[0], k, dtype=dtype, device=ids.device)
    _module().get_rows(w, ggml_type, k, ids, out)
    return out


__all__ = [
    "dequantize",
    "get_rows",
    "load_module",
    "mmvq_max_tokens",
    "moe_weighted_sum",
    "mul_mat",
    "mul_mat_id",
    "mul_mat_id_glu",
    "quantize_q8_1",
    "q8_of",
    "uses_mmq",
    "uses_mmvq",
]
