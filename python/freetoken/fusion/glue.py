"""Generated glue shared by model families: the step before a quantized GEMV, written straight as the q8_1 blocks it reads.

Every quantized decode GEMV (ggml ``mul_mat_vec_q``) first quantizes its float input to q8_1 in its own launch. When that input is
the output of elementwise glue, a generated kernel can compute the glue and emit the blocks in one launch, and the GEMV reads them
(``xq=``). Two such regions recur across architectures:

- ``act(gate) * up`` ahead of an MLP's down projection (SwiGLU / GeGLU), in dense MLPs and MoE shared experts;
- ``cat([enorm(embed), hnorm(hidden)])`` ahead of an MTP draft head's ``eh_proj`` (Qwen3.x, DeepSeek and GLM heads).

``FT_GLUE_FUSE=0`` keeps the library path. The generated kernels run where ``fusion/tuned.json`` measured them faster at the row
count, or at decode sizes (up to 4 rows) where nothing was tuned.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

import torch

from .compile import KernelConfig, Unsupported, compile_graph
from .trace import TensorSpec, align, trace

_FUSE = os.environ.get("FT_GLUE_FUSE", "graph")
_REGIONS = frozenset(os.environ.get("FT_GLUE_REGIONS", "act,mtp,qk").split(","))
_TRACE = os.environ.get("FT_FUSION_TRACE_PATH")
DEFAULT_MAX_ROWS = 4
_ACTS = {"silu": lambda g: torch.nn.functional.silu(g), "gelu": lambda g: torch.nn.functional.gelu(g),
         "gelu_tanh": lambda g: torch.nn.functional.gelu(g, approximate="tanh")}


def enabled(x: torch.Tensor) -> bool:
    return _FUSE != "0" and x.is_cuda and x.dim() == 2 and x.dtype in (torch.float16, torch.bfloat16) and x.stride(1) == 1


def region_enabled(name: str) -> bool:
    return name in _REGIONS


@functools.cache
def _trace_once(region, key, signature):
    path = Path(_TRACE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(dict(region=region, key=key, inputs=signature)) + "\n")


def record_use(region, kernel, inputs):
    """Optional once-per-signature diagnostics; no tensor values or host transfers."""
    if _TRACE:
        signature = tuple((name, str(t.dtype), tuple(t.shape)) for name, t in sorted(inputs.items()))
        _trace_once(region, getattr(kernel, "key", None), signature)


def vector_gemv_ready(layer, rows: int) -> bool:
    """Whether ``layer`` is a GGUF linear whose every segment runs ggml's vector kernel at ``rows`` (so it can take ``xq=``)."""
    from freetoken.distributed import get_tp_info
    from freetoken.kernel import ggml
    from freetoken.layers.quantization.ggml_types import is_quantized
    from freetoken.layers.quantization.linear.gguf import GGUFLinearMethod

    if get_tp_info().size != 1 or not isinstance(getattr(layer, "quant_method", None), GGUFLinearMethod):
        return False
    return all(is_quantized(s.ggml_type) and ggml.uses_mmvq(s.ggml_type, rows) for s in layer._ggml_segments)


def run_quantized_gemv(layer, xq: torch.Tensor, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    """``layer`` over the q8_1 blocks ``xq``; the float input only gives the GEMV its shape and dtype."""
    return layer.quant_method.kernel.apply(layer, xq.new_empty((rows, width), dtype=dtype), xq=xq)


def _select(kernel, rows: int, configs):
    from . import tune

    return tune.select((kernel,), rows, DEFAULT_MAX_ROWS, configs, None)


@functools.cache
def act_mul_q8_kernel(act: str, width: int, dtype: torch.dtype):
    """``act(gate) * up`` over ``[rows, 2 * width]`` (gate first, as ``silu_and_mul``), emitted as q8_1 blocks."""
    fn = _ACTS[act]

    def formula(gu):  # in fp32, rounded once, as the library's *_and_mul kernels compute it
        gate, up = gu.chunk(2, dim=-1)
        return (fn(gate.float()) * up.float()).to(gu.dtype)

    try:
        g = trace(formula, sizes={"gu": 2 * width}, inputs={"gu": TensorSpec(("m", "gu"), dtype)})
        g.output_q8("xq", g.outputs.pop("output"))
        return compile_graph(g)
    except Unsupported:
        return None


def act_mul_then_down(gate_up: torch.Tensor, down, act: str) -> torch.Tensor | None:
    """``down(act(gate) * up)`` with the activation and the GEMV's quantize in one generated launch, or ``None``."""
    rows = gate_up.shape[0]
    if not region_enabled("act") or act not in _ACTS or not enabled(gate_up) or gate_up.shape[1] % 64 or not vector_gemv_ready(down, rows):
        return None
    kernel = act_mul_q8_kernel(act, gate_up.shape[1] // 2, gate_up.dtype)
    if kernel is None:
        return None
    choice = _select(kernel, rows, [KernelConfig(block_k=256, num_warps=4)])
    if choice is None:
        return None
    xq = choice[0]({"gu": gate_up}, choice[1])["xq"]
    record_use("act.used", choice[0], {"gu": gate_up})
    return run_quantized_gemv(down, xq, rows, gate_up.shape[1] // 2, gate_up.dtype)


@functools.cache
def _shared_down_graph(width: int, outputs: int, dtype: torch.dtype):
    def formula(gu, w):
        gate, up = gu.chunk(2, dim=-1)
        activation = (torch.nn.functional.silu(gate.float()) * up.float()).to(gu.dtype)
        return torch.nn.functional.linear(align(activation, w, -1), w)

    graph = trace(formula, sizes={"gu": 2 * width, "k": width, "n": outputs}, inputs={
        "gu": TensorSpec(("m", "gu"), dtype), "w": TensorSpec(("n", "k"), dtype)})
    return graph.with_packed_weights({"w": "iq4_nl"})


@functools.cache
def native_shared_down_kernel(width: int, outputs: int, dtype: torch.dtype, device: int, columns_per_lane: int = 2, lanes: int = 32, outputs_per_block: int = 4, global_activation: bool = True):
    """Explicit native candidate for offline schedule experiments."""
    from .hip import compile_hip

    with torch.cuda.device(device):
        return compile_hip(_shared_down_graph(width, outputs, dtype), columns_per_lane=columns_per_lane,
                           lanes=lanes, outputs_per_block=outputs_per_block, global_activation=global_activation)


@functools.cache
def _shared_down_region(width, outputs, dtype):
    from .backend import PreparedRegion

    return PreparedRegion(_shared_down_graph(width, outputs, dtype))


def shared_down_binding(down, dtype, device):
    """Describe an eligible packed projection without compiling or retaining its weights."""
    if (os.environ.get("FT_NATIVE_SHARED_DOWN", "0") != "1" or _FUSE == "0" or not region_enabled("act")
            or not torch.version.hip or dtype not in (torch.float16, torch.bfloat16)):
        return None
    from freetoken.distributed import get_tp_info
    from freetoken.layers.quantization.linear.gguf import GGUFLinearMethod
    from freetoken.layers.quantization.ggml_types import segment_param

    segs = getattr(down, "_ggml_segments", ())
    if (get_tp_info().size != 1 or not isinstance(getattr(down, "quant_method", None), GGUFLinearMethod)
            or len(segs) != 1 or int(segs[0].ggml_type) != 20 or segs[0].out_start != 0
            or getattr(down, "bias", None) is not None or getattr(down, "ggml_scale", None) is not None):
        return None
    weight = getattr(down, segment_param(0))[:segs[0].rows]
    if (down.in_features % 32 or not weight.is_contiguous() or weight.device != torch.device(device)
            or weight.dtype != torch.uint8):
        return None
    return _shared_down_region(down.in_features, segs[0].rows, dtype), weight


def native_shared_down(gate_up: torch.Tensor, down) -> torch.Tensor | None:
    """Use the prepared measured backend, or retain the existing model path."""
    if (not enabled(gate_up) or not gate_up.is_contiguous() or not 1 <= gate_up.shape[0] <= 4
            or gate_up.shape[1] != 2 * down.in_features):
        return None
    binding = shared_down_binding(down, gate_up.dtype, gate_up.device)
    if binding is None:
        return None
    region, weight = binding
    if not region.is_prepared(gate_up.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        region.prepare(gate_up.device)
    feeds = {"gu": gate_up, "w": weight}
    result = region(feeds)
    if result is None:
        return None
    if _TRACE:
        record_use("native_shared.used", region.choice(feeds)[0], feeds)
    return result["output"]


@functools.cache
def norm_outputs_kernel(width: int, eps: float, dtype: torch.dtype, weight_dtype: torch.dtype, packed: bool):
    def formula(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).to(w.dtype)

    try:
        g = trace(formula, sizes={"h": width}, inputs={
            "x": TensorSpec(("m", "h"), dtype), "w": TensorSpec(("h",), weight_dtype)})
        y = g.outputs.pop("output")
        g.output("y", y)
        if packed:
            g.output_q8("xq", y)
        return compile_graph(g)
    except Unsupported:
        return None


@functools.cache
def mtp_prologue_kernel(hc: int, hidden: int, eps_h: float, eps_e: float, dtype: torch.dtype, weight_dtype: torch.dtype):
    """``cat([enorm(e), hnorm(R)_s])`` per stream (plus-one grouped RMSNorms, as Qwen3.8's MTP head), as q8_1 blocks for eh_proj."""

    def formula(R, e, w_h, w_e):
        Rf, ef = R.float(), e.float()
        ht = Rf * torch.rsqrt(Rf.pow(2).mean(-1, keepdim=True) + eps_h)
        et = ef * torch.rsqrt(ef.pow(2).mean(-1, keepdim=True) + eps_e)
        h = (ht + ht * w_h.float()).to(R.dtype)
        en = (et + et * w_e.float()).to(e.dtype)
        return torch.cat([en.unsqueeze(1), h], dim=-1)

    try:
        g = trace(formula, sizes={"s": hc, "h": hidden}, inputs={
            "R": TensorSpec(("m", "s", "h"), dtype), "e": TensorSpec(("m", "h"), dtype),
            "w_h": TensorSpec(("s", "h"), weight_dtype), "w_e": TensorSpec(("h",), weight_dtype)})
        g.output_q8("xq", g.outputs.pop("output"))
        return compile_graph(g)
    except Unsupported:
        return None





@functools.cache
def qk_norm_rope_kernel(hq: int, hk: int, head_dim: int, rotary_dim: int, positions: int, eps: float, dtype: torch.dtype,
                        weight_dtype: torch.dtype, plus_one: bool, q_with_gate: bool, index_dtype: torch.dtype):
    """Per-head RMSNorm of q and k, then NeoX rotary over the first ``rotary_dim`` dims, from FreeToken's cos/sin cache
    (``[position, cos half | sin half]``), in one generated kernel. ``plus_one``: the norm scales by ``1 + w`` (zero-centered
    weights). ``q_with_gate``: q arrives interleaved with an output gate per head (``[q | gate]``, Qwen3.8), and only q is read."""
    half = rotary_dim // 2

    def norm(x, w):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return (y * (1.0 + w.float()) if plus_one else y * w.float()).to(x.dtype)

    def rope(x, cos, sin):
        xr = x[..., :rotary_dim] if rotary_dim < head_dim else x
        rot = torch.cat((-xr[..., half:], xr[..., :half]), -1)
        y = (xr.float() * align(cos, xr, -1) + rot.float() * align(sin, xr, -1)).to(x.dtype)
        return torch.cat((y, x[..., rotary_dim:]), -1) if rotary_dim < head_dim else y

    def prep(q, k, cos_sin, positions, q_norm_weight, k_norm_weight):
        if q_with_gate:
            q = align(q[..., :head_dim], k, -1)  # q's head slice is the same head axis as k's: one statistic axis, one kernel
        cos, sin = cos_sin[positions].chunk(2, -1)
        cos, sin = torch.cat((cos, cos), -1).unsqueeze(1), torch.cat((sin, sin), -1).unsqueeze(1)
        return {"q_out": rope(norm(q, q_norm_weight), cos, sin), "k_out": rope(norm(k, k_norm_weight), cos, sin)}

    try:
        g = trace(prep, sizes={"hq": hq, "hk": hk, "d": head_dim, "qg": 2 * head_dim, "p": positions, "c": rotary_dim}, inputs={
            "q": TensorSpec(("m", "hq", "qg" if q_with_gate else "d"), dtype), "k": TensorSpec(("m", "hk", "d"), dtype),
            "cos_sin": TensorSpec(("p", "c"), torch.float32), "positions": TensorSpec(("m",), index_dtype),
            "q_norm_weight": TensorSpec(("d",), weight_dtype), "k_norm_weight": TensorSpec(("d",), weight_dtype)})
        return compile_graph(g)
    except Unsupported:
        return None


@functools.cache
def softmax_pool_norm_kernel(ratio: int, width: int, eps: float, in_dtype: torch.dtype, out_dtype: torch.dtype,
                             weight_dtype: torch.dtype):
    """``rmsnorm(sum_r kv * softmax_r(score))``: a KV compressor's gated pool and its latent norm (DeepSeek V4 CSA/HCA), two
    generated stages (the pool reduces over the ratio axis, the norm over the width)."""

    def formula(kv, score, w):
        pooled = (kv.float() * score.float().softmax(1)).sum(1).to(out_dtype)
        x = pooled.float()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w.float()).to(out_dtype)

    try:
        return compile_graph(trace(formula, sizes={"r": ratio, "d": width}, inputs={
            "kv": TensorSpec(("m", "r", "d"), in_dtype), "score": TensorSpec(("m", "r", "d"), in_dtype),
            "w": TensorSpec(("d",), weight_dtype)}))
    except Unsupported:
        return None


__all__ = ["native_shared_down", "native_shared_down_kernel", "act_mul_q8_kernel", "act_mul_then_down", "enabled", "mtp_prologue_kernel", "qk_norm_rope_kernel", "run_quantized_gemv",
           "softmax_pool_norm_kernel", "vector_gemv_ready"]
