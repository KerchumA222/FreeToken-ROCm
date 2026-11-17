"""GGUF Linear: packed ggml rows multiplied by llama.cpp's MMVQ / MMQ kernels; a fused module runs one GEMM per ggml type, float parts as plain bf16 rows."""

from __future__ import annotations

from typing import Any

import torch

from ..ggml_types import is_quantized, pad_rows, row_bytes, segment_param, segments
from ..registry import LayerKind, register_method
from ..scheme import QuantKind, gguf_types
from .base import LinearConfig, LinearKernel, LinearMethod



class GgmlLinearKernel(LinearKernel):
    name = "ggml"

    def unusable_reason(self, cfg: LinearConfig) -> str | None:
        return None

    def apply(self, layer: Any, x: torch.Tensor, xq: torch.Tensor | None = None) -> torch.Tensor:
        from freetoken.kernel import ggml

        x2 = x.reshape(-1, x.shape[-1])
        segs = layer._ggml_segments
        m = x2.shape[0]
        y = torch.empty(m, sum(s.rows for s in segs), dtype=x.dtype, device=x.device)
        # quantize x once for every vector-kernel segment, and for any other GEMV that reads the same x (ggml.q8_of keeps it on x)
        if xq is None and any(is_quantized(s.ggml_type) and ggml.uses_mmvq(s.ggml_type, m) for s in segs) and x2.stride(1) == 1:
            xq = ggml.q8_of(x2)
        for i, s in enumerate(segs):
            w = getattr(layer, segment_param(i))[: s.rows]
            out = y[:, s.out_start : s.out_start + s.rows]
            if is_quantized(s.ggml_type):
                ggml.mul_mat(w, s.ggml_type, x2, out=out, xq=xq)
            else:
                torch.mm(x2, w.t(), out=out)
        # llama.cpp multiplies an NVFP4 result by the tensor's weight_scale_2 (build_lora_mm)
        if getattr(layer, "ggml_scale", None) is not None:
            y.mul_(layer.ggml_scale)
        if layer.bias is not None:
            y = y + layer.bias
        return y.reshape(*x.shape[:-1], y.shape[-1])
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
