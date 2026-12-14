"""GGUF Linear: packed ggml rows multiplied by llama.cpp's MMVQ / MMQ kernels; a fused module runs one GEMM per ggml type, float parts as plain bf16 rows."""

from __future__ import annotations

import functools
from typing import Any

import torch

from ..ggml_types import is_quantized, pad_rows, row_bytes, segment_param, segments
from ..registry import LayerKind, register_method
from ..scheme import QuantKind, gguf_types
from .base import LinearConfig, LinearKernel, LinearMethod
from freetoken.env import ENV

_SMALL_ROWS = 8  # kernel/triton/small_gemv.py MAX_ROWS


def _dense_linear(x, w, b, untuned):
    from freetoken.kernel.triton.small_gemv import dense_linear

    return dense_linear(x, w, b, untuned=untuned)


class GgmlLinearKernel(LinearKernel):
    name = "ggml"

    def unusable_reason(self, cfg: LinearConfig) -> str | None:
        return None

    def finalize(self, layer: Any) -> None:
        requantize_segments(layer)

    def apply(self, layer: Any, x: torch.Tensor, xq: torch.Tensor | None = None) -> torch.Tensor:
        from freetoken.kernel import ggml

        x2 = x.reshape(-1, x.shape[-1])
        segs = layer._ggml_segments
        m = x2.shape[0]
        y = torch.empty(m, sum(s.rows for s in segs), dtype=x.dtype, device=x.device)
        # quantize x once for every vector-kernel segment, and for any other GEMV that reads the same x (ggml.q8_of keeps it on x)
        if xq is None and any(is_quantized(s.ggml_type) and ggml.uses_mmvq(s.ggml_type, m) for s in segs) and x2.stride(1) == 1:
            made = getattr(x, "_ft_q8", None)  # written by x's producer; x2 is a new tensor object (an inference-mode view has no _base)
            xq = made if made is not None and made.shape[0] == m and x.dim() == 2 else ggml.q8_of(x2)
        for i, s in enumerate(segs):
            w = getattr(layer, segment_param(i))[: s.rows]
            out = y[:, s.out_start : s.out_start + s.rows]
            if is_quantized(s.ggml_type):
                ggml.mul_mat(w, s.ggml_type, x2, out=out, xq=xq)
            elif torch.version.hip is not None and x2.is_cuda and m <= _SMALL_ROWS and w.dtype == x2.dtype:
                # a float run beside packed ones (Qwen4 GSQ-RCO: IQ4_XS q + BF16 k/v): rocBLAS runs a <=8-row mm into a strided
                # slice as a large Tensile tile plus copies (~55 us for 4 MiB on the RX 6800); the small GEMV reads it in ~12
                out.copy_(_dense_linear(x2, w, None, untuned="small" if (ENV.SMALL_GEMV or ENV.PREFILL_GEMM_PICK) else "library"))
            else:
                torch.mm(x2, w.t(), out=out)
        # llama.cpp multiplies an NVFP4 result by the tensor's weight_scale_2 (build_lora_mm)
        if getattr(layer, "ggml_scale", None) is not None:
            y.mul_(layer.ggml_scale)
        if layer.bias is not None:
            y = y + layer.bias
        return y.reshape(*x.shape[:-1], y.shape[-1])


REQUANT_ENV = "FT_GGUF_REQUANT"


@functools.cache
def _requant_plan() -> tuple[dict[int, int], float, bool]:
    """``FT_GGUF_REQUANT=q6_k:iq4_nl[,q5_k:iq4_nl]``: serve packed linears of the first format from a copy in the second, made at
    load and kept on disk (layers/quantization/requant.py). ``FT_GGUF_REQUANT_MIN_MB`` (default 4) leaves small matrices alone,
    where the launch and not the bytes sets the time; ``FT_GGUF_REQUANT_HEAD=1`` includes the output head, off by default."""
    import os

    from ..ggml_types import gguf
    from ..requant import FORMATS

    plan = {}
    for pair in filter(None, os.environ.get(REQUANT_ENV, "").split(",")):
        src, _, dst = pair.partition(":")
        if dst not in FORMATS:
            raise ValueError(f"{REQUANT_ENV}: unknown target format {dst!r}; one of {sorted(FORMATS)}")
        plan[int(gguf.GGMLQuantizationType[src.upper()])] = FORMATS[dst]
    return plan, float(os.environ.get("FT_GGUF_REQUANT_MIN_MB", "4")), os.environ.get("FT_GGUF_REQUANT_HEAD", "0") == "1"


def requantize_segments(layer: Any) -> int:
    """Replace ``layer``'s packed segments named by ``FT_GGUF_REQUANT`` with requantized copies; returns how many changed."""
    plan, min_mb, with_head = _requant_plan()
    segs = getattr(layer, "_ggml_segments", None)
    if not plan or segs is None or getattr(layer, "tied_embedding", None) is not None:
        return 0
    if not with_head and type(layer).__name__ == "ParallelLMHead":
        return 0
    import dataclasses

    from ..requant import cached_requantize

    k, changed = int(layer.quant_method.cfg.in_features), 0
    for i, s in enumerate(segs):
        w = getattr(layer, segment_param(i))
        dst = plan.get(int(s.ggml_type))
        if dst is None or not w.is_cuda or s.rows * w.shape[1] < min_mb * 1e6:
            continue
        setattr(layer, segment_param(i), cached_requantize(w[: s.rows], int(s.ggml_type), k, dst))
        segs[i] = dataclasses.replace(s, ggml_type=dst)
        changed += 1
    return changed


def apply_shared(layers: list[Any], x: torch.Tensor) -> list[torch.Tensor]:
    """The outputs of linears that all read ``x``. When two or more are GGUF layers that run the vector kernel at this row count, ``x``
    is quantized to q8_1 once for them instead of once each: in a captured graph every launch is also a few microseconds of dispatch gap."""
    from freetoken.kernel import ggml

    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    shared = [
        isinstance(getattr(layer, "quant_method", None), GGUFLinearMethod)
        and all(is_quantized(s.ggml_type) and ggml.uses_mmvq(s.ggml_type, m) for s in layer._ggml_segments)
        for layer in layers
    ]
    xq = getattr(x, "_ft_q8", None)  # made by the norm that produced x (kernel/triton/norm_q8.py)
    if xq is not None and (xq.shape[0] != m or not any(shared)):
        xq = None
    if xq is None and sum(shared) > 1:
        xq = ggml.q8_of(x2)
    return [layer.quant_method.kernel.apply(layer, x, xq=xq) if xq is not None and use else layer.forward(x) for layer, use in zip(layers, shared)]


@register_method(QuantKind.GGUF, LayerKind.LINEAR)
class GGUFLinearMethod(LinearMethod):
    candidates = (GgmlLinearKernel,)

    def create_weights(self, layer: Any) -> None:
        g = self.cfg
        segs = segments(gguf_types(g.scheme), g.output_sizes)
        layer._ggml_segments = segs
        k = g.in_features
        for i, s in enumerate(segs):
            if is_quantized(s.ggml_type):
                setattr(layer, segment_param(i), torch.empty(s.rows + pad_rows(s.ggml_type, k), row_bytes(s.ggml_type, k), dtype=torch.uint8))
            else:
                setattr(layer, segment_param(i), torch.empty(s.rows, k))
        if g.scheme.weight.scale is not None:
            # one value per output row: each part's weight_scale_2, 1 for parts without one
            layer.ggml_scale = torch.empty(sum(s.rows for s in segs), dtype=torch.float32)
