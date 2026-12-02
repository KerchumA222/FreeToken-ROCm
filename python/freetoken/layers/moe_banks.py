"""Two expert banks behind one router (FreeToken-ROCm): ``ModelConfig.expert_banks``.

A GGUF from ``benchmarks/requant_experts.py build`` keeps a MoE layer's experts in two banks of their own ggml types (for the
Flash-Next Coder: its 256 experts at Q2_0, the other 256 with 1-bit gate/up). Each bank is an ordinary offloaded MoE layer
of ``num_experts`` experts (cache layers ``2L`` and ``2L + 1``), so the cache, the disk tier and the kernels see nothing new.
The router scores all ``router_experts``; each route goes to its bank with its bank-local id, and the other bank sees it as
an inactive route: at decode a repeat of one of the token's routes there (or local expert 0), which ``ensure_experts``
fetches anyway and which turns -1 before the kernel (as route skip's dropped routes do); at prefill a -1, which the staging
skips and the kernels zero. The grouped MoE GEMV assumes an expert at most once per token, so no repeat may reach a kernel.

``FT_BANK0_MARGIN=m`` adds ``m`` to bank 0's router logits for the choice of experts only (the weights stay the router's).

``FT_BANK_ROUTE_PROFILE=path`` counts each expert's decode routes (after the margin, before route skip) and writes them every 64
decode steps as a ``--moe-cache-split profile:`` file over the cache layers (bank 0 of layer L at row 2L, bank 1 at 2L + 1).
The counting is Python-side, so run the collection with CUDA graphs off (``--cuda-graph-max-bs 0``).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .base import BaseOP


@triton.jit
def _split_kernel(ids_ptr, w_ptr, bank_ptr, local_ptr, out_ids_ptr, out_w_ptr, out_off_ptr, k, plane,
                  BLOCK_K: tl.constexpr):
    """One token row: for each bank b, its routes' local ids and weights, the others as a stand-in (the row's largest
    local id in bank b, 0 without one) with weight 0 and the inactive flag. Outputs are [2, T, k] planes."""
    t = tl.program_id(0)
    j = tl.arange(0, BLOCK_K)
    m = j < k
    e = tl.load(ids_ptr + t * k + j, mask=m, other=0)
    w = tl.load(w_ptr + t * k + j, mask=m, other=0.0)
    bank = tl.load(bank_ptr + e, mask=m, other=-1)
    local = tl.load(local_ptr + e, mask=m, other=0)
    for b in tl.static_range(2):
        mine = (bank == b) & m
        stand_in = tl.maximum(tl.max(tl.where(mine, local, -1), axis=0), 0)
        tl.store(out_ids_ptr + b * plane + t * k + j, tl.where(mine, local, stand_in), mask=m)
        tl.store(out_w_ptr + b * plane + t * k + j, tl.where(mine, w, 0.0), mask=m)
        tl.store(out_off_ptr + b * plane + t * k + j, (~mine).to(tl.int8), mask=m)

_MARGIN = float(os.environ.get("FT_BANK0_MARGIN", "0") or 0)
_ROUTE_PROFILE = os.environ.get("FT_BANK_ROUTE_PROFILE", "")
_route_counts: dict[int, "TwoBankExperts"] = {}  # moe layer id -> its experts, for the profile writer


class TwoBankExperts(BaseOP):
    def __init__(self, config, layer_id: int, *, quant_config=None, prefix: str = ""):
        from .moe import make_moe_layer

        moe_id = layer_id - config.first_k_dense_replace
        bank0, bank1 = (config.expert_banks[b][moe_id] for b in range(2))
        self.top_k = config.num_experts_per_tok
        self.renormalize = config.norm_topk_prob
        self.router_experts = config.router_experts
        self.bank0 = make_moe_layer(config, layer_id=2 * moe_id + config.first_k_dense_replace, renormalize=config.norm_topk_prob,
                                    quant_config=quant_config, prefix=f"{prefix}.experts")
        self.bank1 = make_moe_layer(config, layer_id=2 * moe_id + 1 + config.first_k_dense_replace, renormalize=config.norm_topk_prob,
                                    quant_config=quant_config, prefix=f"{prefix}.experts_b1")
        bank_of, local_of = [-1] * self.router_experts, [0] * self.router_experts
        for b, ids in enumerate((bank0, bank1)):
            for local, e in enumerate(ids):
                bank_of[e], local_of[e] = b, local
        if -1 in bank_of:
            raise ValueError(f"layer {layer_id}: experts {[e for e, b in enumerate(bank_of) if b < 0][:8]} are in neither bank")
        # explicit CPU: models are built under a meta-device context
        bank_of = torch.tensor(bank_of, dtype=torch.int64, device="cpu")
        local_of = torch.tensor(local_of, dtype=torch.int64, device="cpu")
        # device copies on first use (BaseOP state dicts only hold parameters)
        self._maps = {"cpu": (bank_of, local_of)}
        self._margin = None
        self.defer_route_sum = False
        self.moe_id = moe_id
        self._counts = None  # [router_experts] decode routes, FT_BANK_ROUTE_PROFILE
        self._decode_calls = 0

    def _tables(self, device: torch.device):
        key = str(device)
        if key not in self._maps:
            self._maps[key] = tuple(t.to(device) for t in self._maps["cpu"])
        return self._maps[key]

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        from freetoken.layers.quantization.moe.gguf import RouteSum
        from freetoken.moe.fused import fused_topk

        bank_of, local_of = self._tables(router_logits.device)
        kwargs = {"hidden_states": hidden_states, "gating_output": router_logits, "topk": self.top_k, "renormalize": self.renormalize}
        if _MARGIN:
            if self._margin is None or self._margin.device != router_logits.device:
                self._margin = ((bank_of == 0).float() * _MARGIN).to(router_logits.device)
            kwargs["selection_bias"] = self._margin
        topk_weights, topk_ids = fused_topk(**kwargs)
        if _ROUTE_PROFILE:
            self._count_routes(topk_ids, bank_of, local_of)
        ids, weights, off = self._split(topk_ids, topk_weights, bank_of, local_of)
        # ggml's kernels leave their input alone; any other expert kernel may write into it, so bank 0 then gets a copy
        shared_input = self.bank0.quant_method.kernel.name == "ggml"
        # a caller that folds the route sum into its next kernel (Qwen4ExpMoE's lazy tail) gets the routes unsummed
        parts = []
        for b, layer in enumerate((self.bank0, self.bank1)):
            x = hidden_states if shared_input or b == 1 else hidden_states.clone()
            layer.defer_route_sum = self.defer_route_sum
            try:
                parts.append(layer.routed_forward(x, weights[b], ids[b], inactive=off[b]))
            finally:
                layer.defer_route_sum = False
        if all(isinstance(p, RouteSum) for p in parts):
            # each route is active in one bank only, and an inactive route comes back as a zero row with weight 0, so the
            # sums are the token's k routes (the boundary kernel's tuned tail width) rather than 2k side by side
            return RouteSum(parts[0].routes + parts[1].routes, parts[0].weights + parts[1].weights)
        a, b = (p.sum() if isinstance(p, RouteSum) else p for p in parts)
        return a + b

    def _count_routes(self, topk_ids: torch.Tensor, bank_of: torch.Tensor, local_of: torch.Tensor) -> None:
        from freetoken.core import get_global_ctx

        if get_global_ctx().batch.is_prefill:
            return
        if self._counts is None:
            self._counts = torch.zeros(self.router_experts, dtype=torch.float64, device=topk_ids.device)
            _route_counts[self.moe_id] = self
        ids = topk_ids.reshape(-1).long()
        self._counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.float64))
        if self.moe_id != 0:
            return
        self._decode_calls += 1
        if self._decode_calls % 64 == 0:
            _write_route_profile()

    @staticmethod
    def _split(topk_ids, topk_weights, bank_of, local_of):
        """``(ids, weights, inactive)``, each ``[2, T, k]``: per bank its routes' local ids and weights; the other bank's
        routes repeat one of the token's routes in this bank (local 0 when it has none) with weight 0 and inactive set."""
        t, k = topk_ids.shape
        ids = torch.empty((2, t, k), dtype=topk_ids.dtype, device=topk_ids.device)
        weights = torch.empty((2, t, k), dtype=topk_weights.dtype, device=topk_weights.device)
        off = torch.empty((2, t, k), dtype=torch.int8, device=topk_ids.device)
        if not topk_ids.is_cuda:
            bank, local = bank_of[topk_ids], local_of[topk_ids]
            for b in range(2):
                mine = bank == b
                stand_in = torch.where(mine, local, -1).amax(dim=1, keepdim=True).clamp_min(0)
                ids[b] = torch.where(mine, local, stand_in)
                weights[b] = torch.where(mine, topk_weights, torch.zeros_like(topk_weights))
                off[b] = (~mine).to(torch.int8)
            return ids, weights, off
        if t:
            _split_kernel[(t,)](topk_ids.contiguous(), topk_weights.contiguous(), bank_of, local_of, ids, weights, off, k, t * k,
                                BLOCK_K=triton.next_power_of_2(k))
        return ids, weights, off


def _write_route_profile() -> None:
    """The decode route counts so far as a ``--moe-cache-split profile:`` file (``normalize: global``: bank 1's smaller share stays)."""
    import json

    n = max(_route_counts) + 1
    rows: list[list[float]] = [[] for _ in range(2 * n)]
    for moe_id, layer in _route_counts.items():
        bank_of, local_of = layer._maps["cpu"]
        counts = layer._counts.cpu()
        for b in range(2):
            mine = (bank_of == b).nonzero().view(-1)
            row = torch.zeros(int(mine.numel()), dtype=torch.float64)
            row[local_of[mine]] = counts[mine]
            rows[2 * moe_id + b] = row.tolist()
    if any(not r for r in rows):
        return
    tmp = _ROUTE_PROFILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"model": "Qwen3.8-Flash-Next", "normalize": "global", "source": "decode routes (FT_BANK_ROUTE_PROFILE)",
                   "decode_calls": _route_counts[0]._decode_calls, "expert_counts": rows}, f)
    os.replace(tmp, _ROUTE_PROFILE)


__all__ = ["TwoBankExperts"]
