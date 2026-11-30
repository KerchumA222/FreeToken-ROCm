"""DeepSeek V4.1 DFly2 block drafter (AngelSpec ``DS-V4.1-Flash-DFly2-B6``), device-independent.

One block is ``[anchor, mask x (B - 1)]`` at positions ``P .. P + B - 1``, ``P`` the anchor's position. Inputs:

* the target's final hidden at ``P - 1`` after its final norm, fused into the anchor slot (``mtp_fusion``, slot 0);
* per draft layer, the paired target layer's context: its window latents and its indexer's top-k global latents for
  the row ``P - 1``, i.e. the keys that target layer itself attended at ``P - 1`` (``context`` below, dequantized);
* the token embeddings and the LM head, shared with the target.

The backbone is three DeepSeek V4.1 decoder layers (mHC streams, latent MQA, a 128-expert MoE) over the whole block, its
attention reading the context plus the block's own latents (non-causal within the block). Then the hidden correction
runs slot by slot, each slot conditioned on the token before it (the anchor for slot 1, then each slot's own proposal):
a SwiGLU on ``[norm(h) :: norm(E(prev))]`` plus an attention of that input over the last draft layer's context and a
gated, causal read of the block's earlier slots. Arithmetic follows AngelSpec's ``dsv41_mla``, ``dsv41_mhc``,
``dsv41_attentive_correction`` and ``dflash`` modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from freetoken.kernel.triton.mxfp4_gemv import MXFP4_GEMV_MAX_M, mxfp4_gemv
from freetoken.models.deepseek_v41.rope import apply_rotary_emb


@dataclass
class DFly2Config:
    dim: int
    n_heads: int
    head_dim: int
    rope_dim: int
    o_groups: int
    eps: float
    hc_mult: int
    hc_iters: int
    hc_eps: float
    n_experts: int
    topk: int
    route_scale: float
    swiglu_limit: float
    block_size: int
    mask_token_id: int
    target_layers: tuple[int, ...]
    max_block_slots: int
    n_layers: int

    @classmethod
    def from_checkpoint(cls, config: dict, n_layers: int, n_experts: int) -> "DFly2Config":
        text, dfly = config["text_config"], config["dfly_config"]
        if dfly.get("causal_block", False):
            raise ValueError("DFly2: only the non-causal block of the released drafter is implemented")
        if dfly.get("mtp_fusion") != "slot0":
            raise ValueError(f"DFly2: mtp_fusion {dfly.get('mtp_fusion')!r} is not implemented (slot0 only)")
        acorr = dfly.get("attentive_correction") or {}
        if acorr and (acorr.get("block_mode") != "gated" or acorr.get("block_kv_in") != "hidden_embed" or acorr.get("source_layer", -1) != -1):
            raise ValueError(f"DFly2: attentive correction {acorr} is not implemented")
        return cls(
            dim=int(text["hidden_size"]), n_heads=int(text["num_attention_heads"]), head_dim=int(text["head_dim"]),
            rope_dim=int(text["qk_rope_head_dim"]), o_groups=int(text["o_groups"]), eps=float(text["rms_norm_eps"]),
            hc_mult=int(text["hc_mult"]), hc_iters=int(text["hc_sinkhorn_iters"]), hc_eps=float(text["hc_eps"]),
            n_experts=n_experts, topk=int(text["num_experts_per_tok"]), route_scale=float(text["routed_scaling_factor"]),
            swiglu_limit=float(text["swiglu_limit"]), block_size=int(dfly["block_size"]),
            mask_token_id=int(dfly["mask_token_id"]), target_layers=tuple(int(x) for x in dfly["target_kv_layers"]),
            max_block_slots=int(acorr.get("max_block_slots", 16)), n_layers=n_layers,
        )


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    h = x.float()
    return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps) * weight.float()).to(weight.dtype)


def _rope(x: torch.Tensor, freqs: torch.Tensor, rd: int, inverse: bool = False) -> torch.Tensor:
    """``x [T, ..., D]`` with its last ``rd`` channels rotated by ``freqs [T, rd // 2]`` (a copy)."""
    out = x.clone()
    tail = out[..., -rd:].contiguous()
    apply_rotary_emb(tail, freqs, inverse=inverse)
    out[..., -rd:] = tail.to(out.dtype)
    return out


def _hc_split(mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc: int, iters: int, eps: float):
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def _hc_pre(h: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    return torch.einsum("tk,tkd->td", mix.float(), h.float())


def _hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """Copy k gets ``post_k * x`` plus the residual copies mixed through column k of ``comb``."""
    return post.unsqueeze(-1) * x.float().unsqueeze(-2) + torch.einsum("tjk,tjd->tkd", comb, residual.float())


def attend_with_sink(q: torch.Tensor, keys: torch.Tensor, sink: torch.Tensor, scale: float) -> torch.Tensor:
    """``q [T, H, D]`` over shared ``keys [N, D]`` (K == V) with a per-head null logit ``sink [H]``; fp32 out."""
    logits = torch.einsum("thd,nd->thn", q.float(), keys.float()) * scale
    top = torch.maximum(logits.amax(-1), sink.float()[None, :]) if keys.shape[0] else sink.float()[None, :].expand(q.shape[0], -1)
    probs = torch.exp(logits - top[..., None])
    denom = probs.sum(-1) + torch.exp(sink.float()[None, :] - top)
    return torch.einsum("thn,nd->thd", probs, keys.float()) / denom[..., None]


class DFly2:
    """The drafter's arithmetic over ``weights`` (``DFly2Weights``: ``get(name)``, ``packed_expert(layer, proj, e)``)."""

    def __init__(self, weights, cfg: DFly2Config):
        self.w = weights
        self.cfg = cfg
        self.scale = cfg.head_dim**-0.5

    def _lin(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self.w.get(name)
        return F.linear(x.to(w.dtype), w)

    def _grouped_out(self, out: torch.Tensor, freqs: torch.Tensor, prefix: str) -> torch.Tensor:
        """Rotate the attention output back, then ``wo_b(grouped wo_a(.))``."""
        c = self.cfg
        out = _rope(out, freqs, c.rope_dim, inverse=True)
        t = out.shape[0]
        wo_a = self.w.get(prefix + "wo_a.weight")
        grouped = out.reshape(t, c.o_groups, -1).to(wo_a.dtype)
        mixed = torch.einsum("tgd,grd->tgr", grouped, wo_a.view(c.o_groups, -1, grouped.shape[-1])).flatten(1)
        return self._lin(mixed, prefix + "wo_b.weight")

    # ----- backbone -------------------------------------------------------------------------------------------------
    def _mixes(self, streams: torch.Tensor, layer: int, kind: str):
        c, p = self.cfg, f"layers.{layer}.hc_{kind}_"
        flat = streams.flatten(1).float()
        mixes = F.linear(flat, self.w.get(p + "fn")) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + c.eps)
        return _hc_split(mixes, self.w.get(p + "scale"), self.w.get(p + "base"), c.hc_mult, c.hc_iters, c.hc_eps)

    def _attention(self, layer: int, x: torch.Tensor, freqs: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        c, p = self.cfg, f"layers.{layer}.attn."
        qr = _rms(self._lin(x, p + "wq_a.weight"), self.w.get(p + "q_norm.weight"), c.eps)
        q = _rope(self._lin(qr, p + "wq_b.weight").unflatten(-1, (c.n_heads, c.head_dim)), freqs, c.rope_dim)
        kv = _rope(_rms(self._lin(x, p + "wkv.weight"), self.w.get(p + "kv_norm.weight"), c.eps), freqs, c.rope_dim)
        keys = torch.cat([context.to(kv.dtype), kv], dim=0)
        out = attend_with_sink(q, keys, self.w.get(p + "attn_sink"), self.scale)
        return self._grouped_out(out.to(kv.dtype), freqs, p)

    def _swiglu(self, h_gate: torch.Tensor, h_up: torch.Tensor) -> torch.Tensor:
        lim = self.cfg.swiglu_limit
        return F.silu(h_gate.float().clamp(max=lim)) * h_up.float().clamp(-lim, lim)

    def _moe(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        c, p = self.cfg, f"layers.{layer}.ffn."
        scores = F.softplus(F.linear(x.float(), self.w.get(p + "gate.weight").float())).sqrt()
        ids = (scores + self.w.get(p + "gate.bias")).topk(c.topk, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * c.route_scale
        result = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        xf = x.float().contiguous()
        for expert in torch.unique(ids).tolist():
            rows, slots = torch.where(ids == expert)
            v = xf[rows]
            gate, up, down = (self.w.packed_expert(layer, proj, expert) for proj in ("w1", "w3", "w2"))
            if v.is_cuda and v.shape[0] <= MXFP4_GEMV_MAX_M:
                h = self._swiglu(mxfp4_gemv(v, gate), mxfp4_gemv(v, up))
                result.index_add_(0, rows, mxfp4_gemv((h * weights[rows, slots, None]).contiguous(), down))
            else:  # CPU tests and wide batches: dequantize
                from freetoken.speculative.gguf_weights import _dequantize_mxfp4

                g, u, d = (_dequantize_mxfp4(m.cpu().numpy(), v.shape[1] if m is not down else gate.shape[0], v.device) for m in (gate, up, down))
                h = self._swiglu(v @ g.T, v @ u.T)
                result.index_add_(0, rows, (h * weights[rows, slots, None]) @ d.T)
        shared = self._swiglu(self._lin(x, p + "shared_experts.w1.weight"), self._lin(x, p + "shared_experts.w3.weight"))
        return result + self._lin(shared, p + "shared_experts.w2.weight").float()

    def backbone(self, block_embeds: torch.Tensor, prev_hidden: torch.Tensor, freqs: torch.Tensor,
                 contexts: list[torch.Tensor]) -> torch.Tensor:
        """``[B, D]`` final-normed draft hidden of the block; ``block_embeds [B, D]`` (anchor, then masks),
        ``prev_hidden [D]`` the target's normed final hidden at ``P - 1``, ``freqs [B, rd / 2]`` at ``P .. P + B - 1``."""
        c = self.cfg
        x = block_embeds.to(self.w.dtype).clone()
        fused = self._lin(torch.cat([_rms(x[0], self.w.get("mtp_fusion.enorm.weight"), c.eps),
                                     _rms(prev_hidden, self.w.get("mtp_fusion.hnorm.weight"), c.eps)]), "mtp_fusion.eh_proj.weight")
        x[0] = x[0] + self.w.get("mtp_fusion.gate") * fused
        streams = x.float().unsqueeze(1).expand(-1, c.hc_mult, -1).contiguous()
        collapsed = x.float()
        for layer in range(c.n_layers):
            p = f"layers.{layer}."
            attn_pre, post, comb = self._mixes(streams, layer, "attn")
            y = self._attention(layer, _rms(collapsed, self.w.get(p + "attn_norm.weight"), c.eps), freqs, contexts[layer])
            streams = _hc_post(y, streams, post, comb)
            ffn_pre, post, comb = self._mixes(streams, layer, "ffn")
            y = self._moe(layer, _rms(_hc_pre(streams, attn_pre), self.w.get(p + "ffn_norm.weight"), c.eps))
            streams = _hc_post(y, streams, post, comb)
            collapsed = _hc_pre(streams, ffn_pre)
        return _rms(collapsed, self.w.get("final_norm.weight"), c.eps)

    # ----- hidden correction, slot by slot --------------------------------------------------------------------------
    def _correction_input(self, hidden: torch.Tensor, prev_embed: torch.Tensor) -> torch.Tensor:
        p = "hidden_correction."
        return torch.cat([_rms(hidden, self.w.get(p + "hidden_norm.weight"), self.cfg.eps),
                          _rms(prev_embed.to(self.w.dtype), self.w.get(p + "embed_norm.weight"), self.cfg.eps)], dim=-1)

    def correction_keys(self, inputs: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """Block keys of the gated read: ``rope(kv_norm(kv_in(input)))`` per slot."""
        p = "hidden_correction.attention."
        return _rope(_rms(self._lin(inputs, p + "kv_in.weight"), self.w.get(p + "kv_norm.weight"), self.cfg.eps), freqs, self.cfg.rope_dim)

    def correct(self, slot: int, hidden: torch.Tensor, inputs: torch.Tensor, keys: torch.Tensor, freqs: torch.Tensor,
                context: torch.Tensor) -> torch.Tensor:
        """Corrected hidden ``[D]`` of ``slot``: ``inputs [D2]`` its correction input, ``keys [slot + 1, hd]`` the block
        keys of slots ``0 .. slot``, ``freqs [1, rd / 2]`` at its position, ``context [N, hd]`` the last layer's."""
        c, p = self.cfg, "hidden_correction."
        a = p + "attention."
        x = inputs[None]
        delta = self._lin(F.silu(self._lin(x, p + "gate_proj.weight").float()).to(self.w.dtype) * self._lin(x, p + "up_proj.weight"), p + "down_proj.weight")
        q = _rope(self._lin(_rms(self._lin(x, a + "q_in.weight"), self.w.get(a + "q_norm.weight"), c.eps), a + "wq_b.weight").unflatten(-1, (c.n_heads, c.head_dim)), freqs, c.rope_dim)
        read = attend_with_sink(q, context, self.w.get(a + "attn_sink"), self.scale) if context.shape[0] else torch.zeros_like(q, dtype=torch.float32)
        # the gated read of slots 0..slot, biased by how far back each one is, with its own sink
        back = slot - torch.arange(slot + 1, device=keys.device)
        logits = torch.einsum("thd,kd->thk", q.float(), keys.float()) * self.scale + self.w.get(a + "block_rel_bias")[:, back][None]
        sink = self.w.get(a + "block_sink").float()
        total = torch.logaddexp(torch.logsumexp(logits, dim=-1), sink[None, :])
        block = torch.einsum("thk,kd->thd", torch.exp(logits - total[..., None]), keys.float())
        gate = torch.tanh(self._lin(x, a + "block_gate.weight").float() + self.w.get(a + "block_gate_bias")[:, slot][None])
        read = read + block * gate.unsqueeze(-1)
        out = self._grouped_out(read.to(self.w.dtype), freqs, a)
        return (hidden.float() + delta[0].float() + out[0].float()).to(self.w.dtype)


__all__ = ["DFly2", "DFly2Config", "attend_with_sink"]
