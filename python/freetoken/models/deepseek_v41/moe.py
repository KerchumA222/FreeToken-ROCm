"""DeepSeek-V4.1 MoE block: sqrtsoftplus router with a selection-only correction bias, one shared
clamped-SwiGLU expert, and the routed MXFP4 experts on the shared offload cache.

Router (reference ``Gate``): ``scores = sqrt(softplus(x @ W^T))`` in fp32; the bias picks the experts,
the unbiased scores weight them (renormalized, ``+1e-20`` as in training), times ``route_scale``.
Image-span tokens select experts using the checkpoint's separate ``bias_vl``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Tuple

import torch
from freetoken.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32
from freetoken.kernel.triton.dsv4.router import router_select
from freetoken.kernel.triton.dsv4.swiglu import fused_swiglu
from freetoken.layers import BaseOP, LinearReplicated, make_moe_layer
from freetoken.layers.quantization.linear.gguf import apply_shared
from freetoken.moe.offload_cache import prefetch_spec

from freetoken.core import get_global_ctx

from .args import DeepseekV41Args

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

TopK = Tuple[torch.Tensor, torch.Tensor]

# FT_FUSE_SHARED_Q8=1: layers that read the same activation share one q8_1 quantization of it
_SHARED_Q8 = os.environ.get("FT_FUSE_SHARED_Q8", "0") == "1"
# FT_FUSE_ROUTER_BIAS=1: the router kernel adds the cache-residency margins itself instead of a torch-built bias
_FUSE_ROUTER_BIAS = os.environ.get("FT_FUSE_ROUTER_BIAS", "0") == "1"
_PREFETCH_STATS = os.environ.get("FT_PREFETCH_STATS") == "1"
_PREFETCH = prefetch_spec()
_STATS: dict = {"pending": {}, "tot": {}, "steps": 0}
_WIDTHS = tuple(int(w) for w in os.environ.get("FT_PREFETCH_WIDTHS", "2,4,6,8,12").split(","))
# layer id -> MoE block, for the lookahead: kept out of the modules themselves, whose child discovery would follow references between layers
_MOE_BY_LAYER: dict = {}


class Router(BaseOP):
    def __init__(self, args: DeepseekV41Args):
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.norm_topk_prob = args.norm_topk_prob
        self.route_scale = args.route_scale
        self.weight = torch.empty(args.n_routed_experts, args.dim, dtype=torch.bfloat16)
        self.bias = torch.empty(args.n_routed_experts, dtype=torch.float32)
        self._bias_vl = None  # bound to the visual stack's per-layer routing bias after loading

    def recordable(self, rows: int, experts) -> bool:
        """Whether ``forward`` only allocates and launches Triton kernels (so it may run inside a barrier-fusion record): the cache-residency
        bias, if any is set, must be the router kernel's own ``cache_terms``."""
        from freetoken.moe import route_bias

        if experts is None or not route_bias.active():
            return True
        return _FUSE_ROUTER_BIAS and route_bias.fused_terms(experts, rows) is not None

    def forward(self, x: torch.Tensor, *, image_mask: torch.Tensor | None = None, experts=None) -> TopK:
        if image_mask is not None:
            assert self._bias_vl is not None, "image routing bias was not loaded"
        scores = bf16_linear_fp32(x, self.weight)
        bias = self.bias
        alternate_bias = self._bias_vl
        cache_terms = None
        if experts is not None and _FUSE_ROUTER_BIAS:
            from freetoken.moe.route_bias import fused_terms

            cache_terms = fused_terms(experts, x.shape[0])
        if experts is not None and cache_terms is None:
            from freetoken.moe.route_bias import selection_bias

            cache_bias = selection_bias(experts, x.shape[0], x.device)
            if cache_bias is not None:
                bias = bias + cache_bias
                if alternate_bias is not None:
                    alternate_bias = alternate_bias + cache_bias
        return router_select(
            scores.view(-1, scores.shape[-1]), bias, self.topk,
            score_func=self.score_func, normalize=self.norm_topk_prob, route_scale=self.route_scale,
            alternate_bias=alternate_bias, alternate_mask=image_mask, cache_terms=cache_terms,
        )


class SharedExpert(BaseOP):
    """The dense clamped-SwiGLU expert every token passes through (fp8 block-32 linears)."""

    def __init__(self, args: DeepseekV41Args, *, quant_config=None, prefix: str = ""):
        self.w1 = LinearReplicated(args.dim, args.moe_inter_dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.w1")
        self.w2 = LinearReplicated(args.moe_inter_dim, args.dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.w2")
        self.w3 = LinearReplicated(args.dim, args.moe_inter_dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.w3")
        self.limit = args.swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _SHARED_Q8:
            gate, up = apply_shared([self.w1, self.w3], x)
        else:
            gate, up = self.w1.forward(x), self.w3.forward(x)
        h = fused_swiglu(gate, up, self.limit, x.dtype)
        return self.w2.forward(h)


class MoE(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        args: DeepseekV41Args = config.dsv41_args
        self.dim = args.dim
        self.layer_id = layer_id
        _MOE_BY_LAYER[layer_id] = self
        self.gate = Router(args)
        self.shared_experts = SharedExpert(args, quant_config=config.quant, prefix=f"{prefix}.shared_experts")
        # every layer is MoE: the offload cache indexes experts by layer id directly
        self.experts = make_moe_layer(
            config,
            layer_id=layer_id,
            activation="swiglu_clamp",
            renormalize=args.norm_topk_prob,
            limit=args.swiglu_limit,
            quant_config=config.quant,
            prefix=f"{prefix}.experts",
        )
        # fp16 expert activations overflow before the down projection (NaN router scores, then bad expert ids)
        self.experts.use_float32_intermediates = True

    def forward(self, x: torch.Tensor, *, image_mask: torch.Tensor | None = None, routed: TopK | None = None) -> torch.Tensor:
        """``routed`` is the router's ``(weights, ids)`` when the caller already ran it (inside a fused chain)."""
        shape = x.shape
        q8 = getattr(x, "_ft_q8", None)
        x = x.view(-1, self.dim)
        if q8 is not None:
            x._ft_q8 = q8  # a view is a new tensor object; keep the norm's q8_1 blocks with it
        weights, indices = routed if routed is not None else self.gate.forward(x, image_mask=image_mask, experts=self.experts)
        if (_PREFETCH_STATS or _PREFETCH) and x.shape[0] == 1 and not get_global_ctx().batch.is_prefill:
            if _PREFETCH_STATS:
                self._prefetch_stats(x, indices)
            if _PREFETCH:
                self._predict_lookahead(x)
        gp = getattr(getattr(self.experts, "offload_cache", None), "_gp", None)
        if gp is not None and x.shape[0] == 1 and not get_global_ctx().batch.is_prefill and self.layer_id + 1 in _MOE_BY_LAYER:
            gp.predict(x, _MOE_BY_LAYER[self.layer_id + 1])
        # the shared expert runs before the routed experts (same stream, so it does not overlap the
        # hybrid decode's CPU work, whose submit follows it -- reordering that is follow-up work)
        from freetoken.kernel import ggml

        with ggml.shared_q8():  # the shared and the routed experts quantize x once between them
            shared = self.shared_experts.forward(x)
            routed = self.experts.routed_forward(x, weights, indices)
        return (routed + shared).view(shape)

    def _predict_lookahead(self, x: torch.Tensor) -> None:
        """FT_PREFETCH=D,K: run the next D layers' routers on this layer's hidden state, as a guess of their experts, and hand the K best
        of each (and how many the host tier does not hold) to the cache, which has the tier read them ahead of the layers that need them."""
        from freetoken.moe.route_bias import selection_bias

        cache = self.experts.offload_cache
        tier = getattr(cache, "host_tier", None)
        if tier is None:
            return
        depth, width = _PREFETCH
        depth = min(depth, len(tier.layer_layout) - 1 - self.layer_id)
        if depth <= 0 or any(self.layer_id + d not in _MOE_BY_LAYER for d in range(1, depth + 1)):
            return
        rows, pending = [], None
        for d in range(1, depth + 1):
            nxt = _MOE_BY_LAYER[self.layer_id + d]
            sel = torch.sqrt(torch.nn.functional.softplus(bf16_linear_fp32(x, nxt.gate.weight))) + nxt.gate.bias
            bias = selection_bias(nxt.experts, 1, x.device)
            if bias is not None:
                sel = sel + bias
            ids = torch.topk(sel.view(-1), width).indices
            rows.append(ids.to(torch.int32))
            absent = (~tier.held[self.layer_id + d].to(x.device, non_blocking=True))[ids].sum()
            pending = absent if pending is None else pending + absent
        cache.set_lookahead(self.layer_id, torch.stack(rows), pending.to(torch.int64).view(1))

    def _prefetch_stats(self, x: torch.Tensor, indices: torch.Tensor) -> None:
        """FT_PREFETCH_STATS: how well this layer's hidden state predicts the experts layers L+1..L+3 pick, scored against
        the experts that really were missing from the host pool when those layers ran."""
        from freetoken.moe.route_bias import selection_bias

        tier = getattr(self.experts.offload_cache, "host_tier", None)
        if tier is None:
            return
        layer = self.layer_id
        actual = set(indices.view(-1).tolist())
        resident = tier.resident[layer]
        host_miss = {e for e in actual if not bool(resident[e])}
        slots = self.experts.offload_cache.slot_for_id[layer].cpu().tolist()
        gpu_res = {e for e, slot in enumerate(slots) if slot >= 0}
        gpu_miss = actual - gpu_res
        for d, ranked in _STATS["pending"].pop(layer, {}).items():
            for width in _WIDTHS:
                top = set(ranked[:width])
                tot = _STATS["tot"].setdefault((d, width), [0, 0, 0, 0, 0, 0, 0, 0])
                tot[0] += len(actual)
                tot[1] += len(host_miss)
                tot[2] += len(top & actual)
                tot[3] += len(top & host_miss)
                useful = top & gpu_miss
                tot[4] += len(gpu_miss)
                tot[5] += len(top - gpu_res)
                tot[6] += len(useful)
                tot[7] += sum(1 for e in useful if bool(resident[e]))
        for d in range(1, 4):
            nxt = _MOE_BY_LAYER.get(layer + d)
            if nxt is None:
                break
            scores = bf16_linear_fp32(x, nxt.gate.weight)
            sel = torch.sqrt(torch.nn.functional.softplus(scores)) + nxt.gate.bias
            bias = selection_bias(nxt.experts, 1, x.device)
            if bias is not None:
                sel = sel + bias
            _STATS["pending"].setdefault(nxt.layer_id, {})[d] = torch.topk(sel.view(-1), max(_WIDTHS)).indices.tolist()
        if layer + 1 not in _MOE_BY_LAYER:  # the last layer closes a decode step
            _STATS["steps"] += 1
            if _STATS["steps"] % 16 == 0:
                for (d, width), (na, nm, ni, nc, ng, nt, nu, nh) in sorted(_STATS["tot"].items()):
                    print(f"PREFETCH_STATS d={d} width={width} gpu_miss={ng} transfers={nt} useful={nu} ({100 * nu / max(ng, 1):.0f}% of gpu misses, precision {100 * nu / max(nt, 1):.0f}%) useful_in_host_pool={nh} ({100 * nh / max(nu, 1):.0f}%) | host_miss={nm} covered={nc}", flush=True)


__all__ = ["MoE", "Router", "SharedExpert"]
