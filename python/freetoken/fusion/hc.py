"""The Qwen3.8-Flash-Next hyper-connection boundary as a fusion graph.

One boundary is the previous block's ``combine`` followed by the next block's ``mix`` (``models/qwen4_exp/hc.py``), which the
unfused path runs as six launches: combine, grouped RMSNorm, down GEMV, SiLU, up GEMV, gate mix. Every rounding point of that path is a
``cast`` here, so the fused kernels round where it stores::

    R'  = cast(R + y * 2 sigmoid(s_prev / hc))                      (absent on a boundary without a combine)
    rn  = cast(R' * rsqrt(mean_h R'^2 + eps) * (1 + w_norm))        per stream
    D   = cast(contract_{s,h}(rn, W_down))                           [lowrank | hc inject logits | pad]
    la  = cast(silu(D[:lowrank] / hc))
    G   = cast(contract_r(la, W_up))
    x   = cast(mean_s(sigmoid(G) * rn))

The compiler turns this into three kernels: a row kernel for the combine and the norm statistics, the down GEMV with the norm in its
prologue and the SiLU in its epilogue, and the up GEMV with the gate mix in its epilogue. ``rn`` is never stored; both GEMVs recompute it
from ``R'`` and the statistic. With ``split_stats=False`` the statistics run as a pre-pass inside the down GEMV instead (two kernels),
which every one of its programs repeats; on the RX 6800 that costs more than the extra launch.
"""

from __future__ import annotations

import functools

import torch

from .compile import CompiledGraph, KernelConfig, compile_graph
from .ir import Graph

_DT = {torch.float16: "f16", torch.bfloat16: "bf16"}


def build_boundary_graph(*, hidden: int, hc: int, lowrank: int, pad: int, eps: float, dtype: str,
                         combine: bool, inject: bool, weight_dtype: str | None = None, quantize: bool = False,
                         tail: int = 0, tail_weight_dtype: str = "f32") -> Graph:
    """``combine``: the boundary starts with the previous block's combine. ``inject``: the mix has a block-inject slice (``use_combine``).
    ``weight_dtype``: the two GEMVs' weights, the activation dtype (dense) by default or ``"q8_0"`` (packed ggml blocks, as the
    MTP draft head ships them)."""
    weight_dtype = weight_dtype or dtype
    n_down = lowrank + (hc + pad if inject else 0)
    g = Graph({"s": hc, "h": hidden, "r": lowrank, "j": n_down})
    R = g.input("R", ("m", "s", "h"), dtype)
    if combine and tail:
        # The block was a MoE: its output is still in pieces, ``tail`` routed expert outputs with their routing weights and the
        # gated shared expert. Summing them here (with the rounding points of the two kernels that would have done it,
        # ggml.moe_weighted_sum and shared_gate_mul_add) saves both launches.
        g.sizes["k"] = tail
        routes = g.input("routes", ("m", "k", "h"), dtype)
        weights = g.input("weights", ("m", "k"), tail_weight_dtype)
        routed = g.cast(g.reduce(g.mul(routes, weights), "k", "sum"), dtype)
        y = g.cast(g.add(routed, g.mul(g.input("gate", ("m",), "f32"), g.input("shared", ("m", "h"), dtype))), dtype)
    elif combine:
        y = g.input("y", ("m", "h"), dtype)
    if combine:
        s_prev = g.input("s_prev", ("m", "s"), dtype)
        inj = g.mul(2.0, g.sigmoid(g.div(s_prev, float(hc))))
        R = g.output("R_out", g.cast(g.add(R, g.mul(y, inj)), dtype))
    w_norm = g.input("w_norm", ("s", "h"), dtype)
    stat = g.reduce(g.mul(R, R), "h", "mean")
    t = g.mul(R, g.rsqrt(g.add(stat, eps)))
    rn = g.cast(g.add(t, g.mul(t, w_norm)), dtype)  # y = x * rrms; y += y * w, as the norm kernel writes it
    w_down = g.input("w_down", ("j", "s", "h"), weight_dtype)
    D = g.cast(g.contract(rn, w_down, ("s", "h")), dtype)
    la = g.cast(g.silu(g.div(g.slice(D, "j", 0, lowrank, "r"), float(hc))), dtype)
    if inject:
        g.output("s_out", g.slice(D, "j", lowrank, lowrank + hc, "s"))
    w_up = g.input("w_up", ("s", "h", "r"), weight_dtype)
    G = g.cast(g.contract(la, w_up, ("r",)), dtype)
    x = g.output("x", g.cast(g.reduce(g.mul(g.sigmoid(G), rn), "s", "mean"), dtype))
    if quantize:  # the block input also as q8_1 blocks, for the quantized GEMVs that read it (ggml.mul_mat's xq=)
        g.output_q8("xq", x)
    return g


@functools.cache
def boundary_kernels(hidden: int, hc: int, lowrank: int, pad: int, eps: float, dtype: torch.dtype,
                     combine: bool, inject: bool, split_stats: bool = True, weight_dtype: str | None = None,
                     quantize: bool = False, tail: int = 0, tail_weight_dtype: str = "f32") -> CompiledGraph:
    """``split_stats``: combine and norm statistics in a row kernel ahead of the down GEMV (three kernels), else in its prologue (two)."""
    return compile_graph(build_boundary_graph(hidden=hidden, hc=hc, lowrank=lowrank, pad=pad, eps=eps, dtype=_DT[dtype],
                                              combine=combine, inject=inject, weight_dtype=weight_dtype, quantize=quantize, tail=tail,
                                              tail_weight_dtype=tail_weight_dtype),
                         split_stats)


# RX 6800 graph-replay sweep (benchmarks/bench_fusion_hc.py): the row kernel (split only), the down kernel, the up kernel
ROW_CONFIG = KernelConfig(num_warps=4)
DOWN_CONFIG = KernelConfig(block_n=2, block_k=2048, num_warps=2)  # coalesced 10240-wide K loop: 17.8 us at 4 rows
DOWN_CONFIG_1ROW = KernelConfig(block_n=2, block_k=1024, num_warps=4)  # per-stream loop after the statistics pre-pass
UP_CONFIG = KernelConfig(block_n=4, block_k=64, num_warps=1)  # 4 rows, three kernels
UP_CONFIG_1ROW = KernelConfig(block_n=8, block_k=64, num_warps=1)  # 1 row, two kernels


def default_configs(compiled: CompiledGraph) -> list[KernelConfig]:
    if len(compiled.built) == 3:
        return [ROW_CONFIG, DOWN_CONFIG, UP_CONFIG]
    return [DOWN_CONFIG_1ROW, UP_CONFIG_1ROW]


def pick(hidden: int, hc: int, lowrank: int, pad: int, eps: float, dtype: torch.dtype, combine: bool, inject: bool,
         rows: int, device_index: int | None = None, weight_dtype: str | None = None, tail: int = 0,
         tail_weight_dtype: str = "f32") -> tuple[CompiledGraph, list[KernelConfig]] | None:
    """The boundary kernels and tiles for ``rows``: what the tuner recorded for this GPU (fusion/tuned.json), else the RX 6800
    hand rule for dense weights. Packed weights require a measured choice or return ``None`` for the library path."""
    from . import tune

    args = (hidden, hc, lowrank, pad, eps, dtype, combine, inject)
    variants = (boundary_kernels(*args, True, weight_dtype, False, tail, tail_weight_dtype),
                boundary_kernels(*args, False, weight_dtype, False, tail, tail_weight_dtype))
    tuned = tune.best(variants, rows, device_index)
    if weight_dtype is not None:
        return tune.select(variants, rows, 0, default_configs, device_index)
    if tuned is not None:
        return tuned
    compiled = variants[0] if rows > 1 else variants[1]
    return compiled, default_configs(compiled)


# At prefill sizes the two GEMVs are GEMMs the library already runs well, and what is left of a boundary is its glue: the combine and
# norm ahead of the down GEMM, and the gate mix after the up GEMM. These are the same formulas as above, without the contractions.


@functools.cache
def combine_norm_kernel(hidden: int, hc: int, eps: float, dtype: torch.dtype, weight_dtype: torch.dtype) -> CompiledGraph | None:
    """``R' = R + y * 2 sigmoid(s_prev / hc)`` and ``rn = norm(R')`` per stream, as ``R_out`` and ``rn`` (hand: ``hc_combine_norm``)."""
    from .compile import Unsupported
    from .trace import TensorSpec, trace

    def formula(R, y, s_prev, w_norm):
        inj = 2.0 * torch.sigmoid(s_prev.float() / hc)
        combined = (R.float() + y.float().unsqueeze(1) * inj.unsqueeze(-1)).to(R.dtype)
        t = combined.float() * torch.rsqrt(combined.float().square().mean(-1, keepdim=True) + eps)
        return {"R_out": combined, "rn": (t + t * w_norm.float()).to(R.dtype)}

    try:
        return compile_graph(trace(formula, sizes={"s": hc, "h": hidden}, inputs={
            "R": TensorSpec(("m", "s", "h"), dtype), "y": TensorSpec(("m", "h"), dtype),
            "s_prev": TensorSpec(("m", "s"), dtype), "w_norm": TensorSpec(("s", "h"), weight_dtype)}))
    except Unsupported:
        return None


@functools.cache
def gate_mix_kernel(hidden: int, hc: int, dtype: torch.dtype) -> CompiledGraph | None:
    """``x = mean_s(sigmoid(gate) * rn)`` (hand: ``hc_gate_mix``)."""
    from .compile import Unsupported
    from .trace import TensorSpec, trace

    def formula(gate, rn):
        return {"x": (torch.sigmoid(gate.float()) * rn.float()).mean(1).to(rn.dtype)}

    try:
        return compile_graph(trace(formula, sizes={"s": hc, "h": hidden}, inputs={
            "gate": TensorSpec(("m", "s", "h"), dtype), "rn": TensorSpec(("m", "s", "h"), dtype)}))
    except Unsupported:
        return None


@functools.cache
def quantized_glue_kernels(hidden: int, hc: int, lowrank: int, n_down: int, eps: float, dtype: torch.dtype,
                           norm_dtype: torch.dtype, combine: bool, tail: int = 0,
                           tail_weight_dtype: str = "f32") -> tuple[CompiledGraph, CompiledGraph, CompiledGraph] | None:
    """The boundary around two packed GEMVs that ggml's vector kernel runs, as three generated kernels that also write the q8_1
    blocks each GEMV reads: ``pre`` (the MoE tail sum, the combine and the norm: ``R_out``, ``rn``, ``rnq``), ``mid`` (the SiLU
    of the down GEMV's first ``lowrank`` columns: ``laq``) and ``post`` (the gate mix: ``x`` and ``xq``, the next block's GEMV
    input). The library path runs the same rounding points as up to nine launches: tail sum and gate, combine + norm, quantize, SiLU,
    quantize, gate mix, and the next block's quantize. Packed weights in DRAM are read faster by ggml's vector kernel than by the
    generated GEMVs of :func:`boundary_kernels` on the RX 6800, so this keeps the GEMVs in ggml and only fuses the glue."""
    from .compile import Unsupported

    dt = _DT[dtype]
    try:
        g = Graph({"s": hc, "h": hidden})
        R = g.input("R", ("m", "s", "h"), dt)
        if combine and tail:
            g.sizes["k"] = tail
            routes = g.input("routes", ("m", "k", "h"), dt)
            weights = g.input("weights", ("m", "k"), tail_weight_dtype)
            routed = g.cast(g.reduce(g.mul(routes, weights), "k", "sum"), dt)
            y = g.cast(g.add(routed, g.mul(g.input("gate", ("m",), "f32"), g.input("shared", ("m", "h"), dt))), dt)
        elif combine:
            y = g.input("y", ("m", "h"), dt)
        if combine:
            s_prev = g.input("s_prev", ("m", "s"), dt)
            inj = g.mul(2.0, g.sigmoid(g.div(s_prev, float(hc))))
            R = g.output("R_out", g.cast(g.add(R, g.mul(y, inj)), dt))
        w_norm = g.input("w_norm", ("s", "h"), _DT.get(norm_dtype, "f32"))
        t = g.mul(R, g.rsqrt(g.add(g.reduce(g.mul(R, R), "h", "mean"), eps)))
        rn = g.output("rn", g.cast(g.add(t, g.mul(t, w_norm)), dt))
        g.output_q8("rnq", rn)
        pre = compile_graph(g)

        g = Graph({"r": lowrank})  # reads the down GEMV's first ``lowrank`` columns (a row-strided view): one graph for every width
        D = g.input("D", ("m", "r"), dt)
        g.output_q8("laq", g.cast(g.silu(g.div(D, float(hc))), dt))
        mid = compile_graph(g)

        g = Graph({"s": hc, "h": hidden})
        G, rn = g.input("G", ("m", "s", "h"), dt), g.input("rn", ("m", "s", "h"), dt)
        x = g.output("x", g.cast(g.reduce(g.mul(g.sigmoid(G), rn), "s", "mean"), dt))
        g.output_q8("xq", x)
        post = compile_graph(g)
    except Unsupported:
        return None
    return pre, mid, post


def pick_glue(kernel: CompiledGraph | None, rows: int, device_index: int | None = None):
    """``(kernel, tiles)`` where the tuner measured ``kernel`` faster than the hand path near ``rows`` on this GPU, else ``None``:
    nothing runs at a batch size nobody timed."""
    from . import tune

    return None if kernel is None else tune.select((kernel,), rows, 0, None, device_index)


__all__ = ["boundary_kernels", "build_boundary_graph", "combine_norm_kernel", "default_configs", "gate_mix_kernel", "pick", "pick_glue",
           "quantized_glue_kernels"]
