from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from freetoken.distributed import get_parallel
from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
from freetoken.models.qwen3_5_moe.moe import Qwen3_5MoE, _fused_router
from freetoken.moe.fused import fused_topk
from freetoken.utils import aux_stream, if_runs_in_parallel, maybe_run_parallel

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


class Qwen4ExpMoE(Qwen3_5MoE):
    """Qwen3_5MoE with the shared-expert gate on triton instead of gemv + sigmoid + mul + add.

    Same weights, same state dict. The gate reduction stays ahead of the routed experts, which may write into ``hidden_states`` in place.
    Under tensor parallelism the shared expert runs on the aux stream beside the routed experts inside a captured graph (serially
    on ROCm, see ``if_runs_in_parallel``). On one GPU the block takes the fused router and the shared q8_1 input, and can hand
    its output to the next hyper-connection boundary in pieces (:class:`~.hc.MoeTail`).
    A two-bank checkpoint (``config.expert_banks``) routes over both banks' experts and runs them as ``TwoBankExperts``.
    """

    def __init__(self, config: ModelConfig, layer_id: int | None = None, *, prefix: str = ""):
        self._tp = get_parallel().tp
        self._aux_stream = aux_stream() if torch.cuda.is_available() else None
        self._aux_events = (torch.cuda.Event(), torch.cuda.Event()) if torch.cuda.is_available() else (None, None)
        if not config.expert_banks:
            super().__init__(config, layer_id, prefix=prefix)
            return
        if self._tp.size > 1:
            raise NotImplementedError("a two-bank expert checkpoint does not run under tensor parallelism")
        from freetoken.layers import LinearReplicated
        from freetoken.layers.moe_banks import TwoBankExperts
        from freetoken.models.qwen3_5_moe.moe import _SharedExpert

        self.experts = TwoBankExperts(config, layer_id, quant_config=config.quant, prefix=prefix)
        self.gate = LinearReplicated(config.hidden_size, config.router_experts, has_bias=False)
        self.shared_expert = _SharedExpert(config, config.hidden_size, config.shared_expert_intermediate_size, prefix=f"{prefix}.shared_expert")
        self.shared_expert_gate = LinearReplicated(config.hidden_size, 1, has_bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        output = shared_gate_mul_add(*self.forward_parts(hidden_states))
        return self._tp.all_reduce(output).view(num_tokens, hidden_dim)

    def forward_parts(self, hidden_states: torch.Tensor, lazy: bool = False):
        """The block output in pieces for the next boundary to sum: ``(routed, shared, gate)`` (rank-local under tensor
        parallelism), or with ``lazy`` a :class:`~.hc.MoeTail` when the expert kernel can hand its routes over unreduced."""
        if self._tp.size > 1:
            return self._parallel_parts(hidden_states)
        from freetoken.kernel import ggml

        with ggml.shared_q8():  # the shared expert and the routed experts quantize the block input once between them
            return self._local_parts(hidden_states, lazy)

    def _local_parts(self, hidden_states: torch.Tensor, lazy: bool):
        hidden_dim = hidden_states.shape[-1]
        q8 = getattr(hidden_states, "_ft_q8", None)
        hidden_states = hidden_states.view(-1, hidden_dim)
        if q8 is not None:
            hidden_states._ft_q8 = q8  # a view is a new tensor object; keep the q8_1 blocks its producer wrote (hc FT_HC_QGLUE)
        fused = _fused_router(self, hidden_states)
        if fused is not None:
            router_logits, gate = fused
            shared = self.shared_expert.forward(hidden_states)
        else:
            router_logits = self.gate.forward(hidden_states)
            shared = self.shared_expert.forward(hidden_states)
            gate = shared_gate_sigmoid(hidden_states, self.shared_expert_gate.weight.view(-1))
        from freetoken.layers.quantization.moe.gguf import RouteSum

        self.experts.defer_route_sum = lazy
        try:
            routed = self.experts.forward(hidden_states=hidden_states, router_logits=router_logits)
        finally:
            self.experts.defer_route_sum = False
        if isinstance(routed, RouteSum):
            from .hc import MoeTail

            return MoeTail(routed.routes, routed.weights, shared, gate)
        return routed, shared, gate

    def _parallel_parts(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return routed and shared rank-local outputs with their shared gate."""
        hidden_dim = hidden_states.shape[-1]
        x = hidden_states.view(-1, hidden_dim)

        def shared():
            return self.shared_expert.forward(x, reduce=False), shared_gate_sigmoid(x, self.shared_expert_gate.weight.view(-1))

        def routed():
            # in parallel the experts get their own copy: they may write into their input while the shared branch reads x
            y = x.clone() if if_runs_in_parallel(self._aux_stream) else x
            weights, ids = fused_topk(
                hidden_states=y, gating_output=self.gate.forward(y),
                topk=self.experts.top_k, renormalize=self.experts.renormalize,
            )
            return self.experts.routed_forward(y, weights, ids, reduce=False)

        # Join the local partials before the main-stream collective in forward().
        (shared_out, gate), routed_out = maybe_run_parallel(shared, routed, *self._aux_events, self._aux_stream)
        return routed_out, shared_out, gate


__all__ = ["Qwen4ExpMoE"]
