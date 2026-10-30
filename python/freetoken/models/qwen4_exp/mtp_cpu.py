"""CPU computation for the Qwen3.8 Flash-Next MTP block."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _norm(x: torch.Tensor, weight: torch.Tensor, groups: int, eps: float) -> torch.Tensor:
    x = x.float().unflatten(-1, (groups, -1))
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return x.flatten(-2) * weight.float()


def _rope(x: torch.Tensor, positions: torch.Tensor, width: int, base: float) -> torch.Tensor:
    freq = base ** (-torch.arange(0, width, 2, dtype=torch.float32, device=x.device) / width)
    phase = positions.float()[:, None, None] * freq[None, None, :]
    left, right = x[..., :width].chunk(2, -1)
    rotated = torch.cat((left * phase.cos() - right * phase.sin(), right * phase.cos() + left * phase.sin()), -1)
    return torch.cat((rotated, x[..., width:]), -1)


class Qwen4CPUMtp:
    """Draft block with a caller-owned dense KV prefix; target verification remains authoritative."""

    def __init__(self, weights, config, block: int):
        self.weights = weights
        self.config = config
        self.block = block
        self.args = config.qwen4_args
        self.hc = self.args.hc_count
        self.dim = config.hidden_size
        self.eps = config.rms_norm_eps

    def _w(self, name: str, expert: int | None = None) -> torch.Tensor:
        return self.weights.get(f"blk.{self.block}.{name}.weight", expert).float()

    def _mix(self, residual: torch.Tensor, prefix: str, combine: bool = True):
        rn = _norm(residual, self._w(prefix + "_norm"), self.hc, self.eps)
        low = F.linear(rn, self._w(prefix + "_down"))
        gate = F.linear(F.silu(low / self.hc), self._w(prefix + "_up"))
        mixed = (torch.sigmoid(gate).view(-1, self.hc, self.dim) * rn.view(-1, self.hc, self.dim)).mean(1)
        inject = F.linear(rn, self._w(prefix + "_inject")) if combine else None
        return mixed, inject

    def _combine(self, residual: torch.Tensor, x: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
        scale = 2 * torch.sigmoid(inject / self.hc)
        return (residual.view(-1, self.hc, self.dim) + x[:, None, :] * scale[..., None]).flatten(1)

    def _attention(self, x: torch.Tensor, positions: torch.Tensor, kv):
        cfg = self.config
        n, heads, kv_heads, width = x.shape[0], cfg.num_qo_heads, cfg.num_kv_heads, cfg.head_dim
        qg = F.linear(x, self._w("attn_q")).view(n, heads, 2 * width)
        q, gate = qg[..., :width], qg[..., width:]
        k = F.linear(x, self._w("attn_k")).view(n, kv_heads, width)
        v = F.linear(x, self._w("attn_v")).view(n, kv_heads, width)
        q = _norm(q, self._w("attn_q_norm"), 1, self.eps)
        k = _norm(k, self._w("attn_k_norm"), 1, self.eps)
        q = _rope(q, positions, cfg.rotary_config.rotary_dim, cfg.rotary_config.base)
        k = _rope(k, positions, cfg.rotary_config.rotary_dim, cfg.rotary_config.base)
        prefix = 0 if kv is None else kv[0].shape[0]
        keys = k if kv is None else torch.cat((kv[0], k), 0)
        values = v if kv is None else torch.cat((kv[1], v), 0)
        expanded_k = keys.repeat_interleave(heads // kv_heads, dim=1)
        expanded_v = values.repeat_interleave(heads // kv_heads, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, expanded_k) * (cfg.attn_sm_scale or width ** -0.5)
        visible = torch.arange(keys.shape[0]) <= prefix + torch.arange(n)[:, None]
        scores = scores.masked_fill(~visible, float("-inf"))
        out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), expanded_v)
        out = (out * torch.sigmoid(gate)).flatten(1)
        return F.linear(out, self._w("attn_output")), (keys, values)

    def _moe(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        scores = F.linear(x, self._w("ffn_gate_inp")).softmax(-1)
        weights, ids = scores.topk(cfg.num_experts_per_tok, dim=-1)
        if cfg.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for expert in torch.unique(ids).tolist():
            rows, slots = torch.where(ids == expert)
            inputs = x[rows]
            gate = F.linear(inputs, self._w("ffn_gate_exps", expert))
            up = F.linear(inputs, self._w("ffn_up_exps", expert))
            value = F.linear(F.silu(gate) * up, self._w("ffn_down_exps", expert))
            out.index_add_(0, rows, value * weights[rows, slots, None])
        gate = F.linear(x, self._w("ffn_gate_shexp"))
        up = F.linear(x, self._w("ffn_up_shexp"))
        shared = F.linear(F.silu(gate) * up, self._w("ffn_down_shexp"))
        shared_gate = torch.sigmoid((x * self._w("ffn_gate_inp_shexp")).sum(-1, keepdim=True))
        return out + shared * shared_gate

    def forward(self, hidden: torch.Tensor, embeddings: torch.Tensor, positions: torch.Tensor, kv=None):
        n = hidden.shape[0]
        h = _norm(hidden, self._w("nextn.hnorm"), self.hc, self.eps).view(n, self.hc, self.dim)
        e = _norm(embeddings, self._w("nextn.enorm"), 1, self.eps).unsqueeze(1).expand_as(h)
        residual = F.linear(torch.cat((e, h), -1), self._w("nextn.eh_proj")).flatten(1)
        x, inject = self._mix(residual, "hc_attn")
        y, kv = self._attention(x, positions, kv)
        residual = self._combine(residual, y, inject)
        x, inject = self._mix(residual, "hc_ffn")
        residual = self._combine(residual, self._moe(x), inject)
        output, _ = self._mix(residual, "nextn.hc_head", combine=False)
        return output, residual, kv
