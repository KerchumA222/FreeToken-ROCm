"""The GatedDeltaNet output tail as a fusion graph: gated RMSNorm, head re-tiling and the q8_1 quantize for ``out_proj``.

Unfused (``layers/linear_attn/gdn.py``) this is the fla gated norm (two launches), a transpose copy when the checkpoint's ``out_proj``
columns are tiled, and the quantizer inside the GEMV. Here it is one row kernel, one program per value head::

    y  = cast(core * rsqrt(mean_v core^2 + eps) * w * gate(z))        gate: sigmoid or silu
    xq = q8_1(y) laid out [rows, r, k_heads, v]  (tiled)  or  [rows, k_heads, r, v]

The float ``y`` is never stored: the quantized GEMV reads only the blocks.
"""

from __future__ import annotations

import functools

import torch

from .compile import CompiledGraph, KernelConfig, compile_graph
from .ir import Graph

_DT = {torch.float16: "f16", torch.bfloat16: "bf16"}


def build_tail_graph(*, k_heads: int, ratio: int, head_dim: int, eps: float, dtype: str, gate: str, tiled: bool) -> Graph:
    g = Graph({"kh": k_heads, "ri": ratio, "v": head_dim})
    core = g.input("core", ("m", "kh", "ri", "v"), dtype)  # value heads grouped by key head, as the recurrence writes them
    z = g.input("z", ("m", "kh", "ri", "v"), dtype)
    w = g.input("w", ("v",), dtype)
    stat = g.reduce(g.mul(core, core), "v", "mean")
    y = g.mul(g.mul(core, g.rsqrt(g.add(stat, eps))), w)
    y = g.cast(g.mul(y, g.sigmoid(z) if gate == "sigmoid" else g.silu(z)), dtype)
    g.output_q8("xq", y, ("m", "ri", "kh", "v") if tiled else ("m", "kh", "ri", "v"))
    return g


@functools.cache
def tail_kernel(k_heads: int, ratio: int, head_dim: int, eps: float, dtype: torch.dtype, gate: str, tiled: bool) -> CompiledGraph:
    return compile_graph(build_tail_graph(k_heads=k_heads, ratio=ratio, head_dim=head_dim, eps=eps, dtype=_DT[dtype],
                                          gate=gate, tiled=tiled))


TAIL_CONFIG = [KernelConfig(num_warps=2)]  # RX 6800: 3.6 us at 4 rows, 3.4 at 1 (10.3 unfused)


def tail_configs(kernel: CompiledGraph, rows: int, device_index: int | None = None) -> list[KernelConfig]:
    """The tuner's tiles for this GPU and row count (fusion/tuned.json), else the default."""
    from . import tune

    tuned = tune.best((kernel,), rows, device_index)
    return tuned[1] if tuned is not None else TAIL_CONFIG

__all__ = ["TAIL_CONFIG", "build_tail_graph", "tail_configs", "tail_kernel"]
