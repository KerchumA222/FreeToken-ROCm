"""Opt-in Qwen3 norms traced from the Transformers torch reference."""

from __future__ import annotations

import functools

import torch

from freetoken.fusion.compile import KernelConfig, Unsupported, compile_graph
from freetoken.fusion.trace import TensorSpec, trace
from freetoken.layers import RMSNormFused
from freetoken.models.blocks import GatedMLP

from .attention import Qwen3Attention


@functools.cache
def norm_kernel(hidden: int, eps: float, dtype: torch.dtype, residual: bool):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    class ResidualNorm(Qwen3RMSNorm):
        def forward(self, hidden_states, residual):
            combined = hidden_states + residual
            return {"normalized": super().forward(combined), "residual_out": combined}

    module = (ResidualNorm if residual else Qwen3RMSNorm)(hidden, eps).to(dtype)
    inputs = {"hidden_states": TensorSpec(("m", "h"), dtype)}
    if residual:
        inputs["residual"] = TensorSpec(("m", "h"), dtype)
    try:
        return compile_graph(trace(module, sizes={"h": hidden}, inputs=inputs,
                                   parameters={"weight": TensorSpec(("h",), dtype)}))
    except Unsupported:
        return None


class TracedRMSNormFused(RMSNormFused):
    """Use generated decode kernels, retaining the library path for other shapes."""

    def forward(self, x, residual=None):
        if (not x.is_cuda or x.ndim != 2 or not 0 < x.shape[0] <= 4 or x.stride(1) != 1
                or x.dtype not in (torch.float16, torch.bfloat16) or self.weight.dtype != x.dtype
                or not self.weight.is_contiguous() or self.weight.shape != (x.shape[1],)
                or (residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype
                                              or residual.device != x.device or residual.stride(1) != 1))):
            return super().forward(x, residual)
        kernel = norm_kernel(x.shape[1], self.eps, x.dtype, residual is not None)
        if kernel is None:
            return super().forward(x, residual)
        feed = {"hidden_states": x, "weight": self.weight}
        if residual is not None:
            feed["residual"] = residual
        outputs = kernel(feed, [KernelConfig(num_warps=4)])
        if residual is None:
            return outputs["output"], x
        return outputs["normalized"], outputs["residual_out"]


@functools.cache
def activation_kernel(width: int, dtype: torch.dtype):
    def activation(gu):
        gate, up = gu.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    try:
        return compile_graph(trace(activation, sizes={"gu": width},
                                   inputs={"gu": TensorSpec(("m", "gu"), dtype)}))
    except Unsupported:
        return None


class TracedMLP(GatedMLP):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self._library_activation = self.act_fn
        if config.hidden_act == "silu":
            self.act_fn = self._activation

    def _activation(self, gu):
        if (gu.is_cuda and gu.ndim == 2 and 0 < gu.shape[0] <= 4 and gu.stride(1) == 1
                and gu.dtype in (torch.float16, torch.bfloat16)):
            kernel = activation_kernel(gu.shape[1], gu.dtype)
            if kernel is not None:
                return kernel({"gu": gu}, [KernelConfig(block_k=256, num_warps=4)])["output"]
        return self._library_activation(gu)


class QKNormRope(torch.nn.Module):
    """The Transformers Qwen3 attention step between the qkv projection and attention: per-head RMSNorm of q and k, then NeoX
    rotary, here on FreeToken's cos/sin cache (``[position, cos half | sin half]``, fp32). Traced, it is one generated kernel."""

    def __init__(self, head_dim: int, eps: float, dtype: torch.dtype):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

        super().__init__()
        self.q_norm = Qwen3RMSNorm(head_dim, eps).to(dtype)
        self.k_norm = Qwen3RMSNorm(head_dim, eps).to(dtype)

    def forward(self, q, k, cos_sin, positions):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

        cos, sin = cos_sin[positions].chunk(2, -1)
        cos, sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
        q2, k2 = apply_rotary_pos_emb(self.q_norm(q), self.k_norm(k), cos, sin, unsqueeze_dim=1)
        return {"q_out": q2.type_as(q), "k_out": k2.type_as(k)}


def qk_norm_rope_graph(hq: int, hk: int, head_dim: int, positions: int, eps: float, dtype: torch.dtype,
                       index_dtype: torch.dtype = torch.int64):
    return trace(QKNormRope(head_dim, eps, dtype), sizes={"hq": hq, "hk": hk, "d": head_dim, "p": positions}, inputs={
        "q": TensorSpec(("m", "hq", "d"), dtype), "k": TensorSpec(("m", "hk", "d"), dtype),
        "cos_sin": TensorSpec(("p", "d"), torch.float32), "positions": TensorSpec(("m",), index_dtype)},
        parameters={"q_norm.weight": TensorSpec(("d",), dtype), "k_norm.weight": TensorSpec(("d",), dtype)})


@functools.cache
def qk_norm_rope_kernel(hq: int, hk: int, head_dim: int, positions: int, eps: float, dtype: torch.dtype,
                        index_dtype: torch.dtype):
    try:
        # written back into the qkv projection; compile_graph verifies that is safe for this kernel
        return compile_graph(qk_norm_rope_graph(hq, hk, head_dim, positions, eps, dtype, index_dtype),
                             inplace={"q_out": "q", "k_out": "k"})
    except Unsupported:
        return None


class TracedQwen3Attention(Qwen3Attention):
    """Qwen3 attention whose q/k norm and rotary run as one generated kernel at decode sizes (three launches in the library path)."""

    def prep_qk(self, q, k, positions):
        rope = self.rotary
        cache = getattr(rope, "_cos_sin_cache", None)
        rows = q.shape[0]
        if (self.q_norm is None or self.k_norm is None or cache is None or not q.is_cuda or not 0 < rows <= 4
                or not getattr(rope, "is_neox", False) or getattr(rope, "rotary_dim", None) != self.head_dim
                or cache.dtype != torch.float32 or tuple(cache.shape[1:]) != (self.head_dim,) or not cache.is_contiguous()
                or q.dtype not in (torch.float16, torch.bfloat16) or self.q_norm.weight.dtype != q.dtype
                or self.k_norm.weight.dtype != q.dtype or self.q_norm.eps != self.k_norm.eps
                or positions.shape != (rows,) or positions.dtype not in (torch.int32, torch.int64)
                or q.stride(1) != 1 or k.stride(1) != 1):
            return super().prep_qk(q, k, positions)
        kernel = qk_norm_rope_kernel(self.num_qo_heads, self.num_kv_heads, self.head_dim, cache.shape[0],
                                     float(self.q_norm.eps), q.dtype, positions.dtype)
        if kernel is None:
            return super().prep_qk(q, k, positions)
        from freetoken.fusion import tune

        tuned = tune.best((kernel,), rows, q.device.index)
        configs = tuned[1] if tuned is not None else [KernelConfig(num_warps=4)]
        # In place, into the qkv projection like the library path: the KV store wants k laid out like v (a view of qkv).
        out = kernel({"q": q, "k": k, "cos_sin": cache, "positions": positions, "q_out": q, "k_out": k,
                      "q_norm_weight": self.q_norm.weight, "k_norm_weight": self.k_norm.weight}, configs)
        return out["q_out"], out["k_out"]

