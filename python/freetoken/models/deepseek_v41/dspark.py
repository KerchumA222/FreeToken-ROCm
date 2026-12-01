"""Device-independent DeepSeek V4.1 DSpark block computation."""

from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F

from freetoken.kernel.triton.mxfp4_gemv import MXFP4_GEMV_MAX_M, mxfp4_gemv


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()


_FP32_LINEAR = bool(os.environ.get("FT_DSPARK_FP32_LINEAR"))


_FP32_SLICE_ELEMS = 1 << 24  # FreeToken-ROCm: at most 64 MB of a weight in fp32 at once


_FP32_CACHE_ELEMS = 1 << 22  # small half weights keep an fp32 copy (16 MB at most each; the hc mixers are ~2 MB)
_fp32_copies: dict[int, torch.Tensor] = {}


def _linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if weight.dtype == torch.float32:
        return F.linear(x.float(), weight)
    if weight.numel() <= _FP32_CACHE_ELEMS:
        w32 = _fp32_copies.get(weight.data_ptr())
        if w32 is None or w32.shape != weight.shape:
            w32 = _fp32_copies[weight.data_ptr()] = weight.float()
        return F.linear(x.float(), w32)
    if weight.numel() <= _FP32_SLICE_ELEMS:
        return F.linear(x.float(), weight.float())
    # a half weight in fp32 whole is hundreds of MB (fc: 300 MB a call), more than a full GPU has spare; by output rows, same result
    x = x.float()
    step = max(1, _FP32_SLICE_ELEMS // weight.shape[1])
    return torch.cat([F.linear(x, weight[lo:lo + step].float()) for lo in range(0, weight.shape[0], step)], dim=-1)


def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if weight.is_cuda and not _FP32_LINEAR and weight.dtype in (torch.float16, torch.bfloat16):
        # the weight is already half on a GPU draft: converting it to fp32 per call copies hundreds of MB; accumulation stays fp32 in the GEMM.
        # FreeToken-ROCm: each row goes in scaled to max |x| = 1 and the result is scaled back, so neither side overflows fp16 (the
        # target's hidden-state taps and the fp32 streams do; a linear map commutes with the per-row scale)
        scale = x.detach().abs().amax(-1, keepdim=True).float().clamp_min(1e-20)
        return F.linear((x / scale).to(weight.dtype), weight).float() * scale
    return _linear_fp32(x, weight)


def _rope(x: torch.Tensor, positions: torch.Tensor, theta: float, inverse: bool = False) -> torch.Tensor:
    width = x.shape[-1]
    freq = theta ** (-torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width)
    phase = positions.float()[:, None] * freq[None, :]
    if inverse:
        phase = -phase
    while phase.ndim < x.ndim:
        phase = phase.unsqueeze(1)
    pair = x.float().reshape(*x.shape[:-1], -1, 2)
    a, b = pair.unbind(-1)
    return torch.stack((a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()), -1).flatten(-2)


def _fp8_round(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    blocks = x.float().reshape(*shape[:-1], -1, 32)
    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0)))
    values = (blocks / scale).clamp(-448, 448)
    exponent = torch.floor(torch.log2(values.abs().clamp_min(2.0 ** -9))).clamp_min(-6)
    quantum = torch.exp2(exponent - 3)
    return (torch.round(values / quantum) * quantum * scale).reshape(shape)


class DSpark:
    """Three DSpark blocks over a target-context window and a noise-token block."""

    def __init__(self, weights, args, *, num_blocks: int = 3, expert_topk: int = 3):
        self.weights = weights
        self.args = args
        self.num_blocks = num_blocks
        self.expert_topk = expert_topk
        self.times: dict[str, float] | None = None  # FT_DSPARK_TIMING: per-part wall time inside the blocks

    def _w(self, name: str) -> torch.Tensor:
        return self.weights.get(name)

    def _kv(self, block: int, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        p = f"blk.{block}."
        kv = _rms(_linear(x, self._w(p + "attn_kv.weight")), self._w(p + "attn_kv_a_norm.weight"), self.args.norm_eps)
        rd = self.args.rope_head_dim
        return _fp8_round(torch.cat((kv[..., :-rd], _rope(kv[..., -rd:], positions, self.args.rope_theta)), dim=-1))

    def context(self, taps: torch.Tensor, positions: torch.Tensor) -> list[torch.Tensor]:
        x = _rms(_linear(taps.flatten(1), self._w("fc.weight")), self._w("enc.output_norm.weight"), self.args.norm_eps)
        return [self._kv(i, x, positions) for i in range(self.num_blocks)]

    def _mix(self, x: torch.Tensor, block: int, kind: str):
        p = f"blk.{block}.hc_{kind}_"
        hc = self.args.hc_mult
        flat = x.flatten(1).float()
        mixed = _linear_fp32(flat, self._w(p + "fn.weight")) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.args.norm_eps)
        scale, base = self._w(p + "scale.weight"), self._w(p + "base.weight")
        pre = torch.sigmoid(mixed[:, :hc] * scale[0] + base[:hc]) + self.args.hc_eps
        post = 2 * torch.sigmoid(mixed[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
        matrix = (mixed[:, 2 * hc:] * scale[2] + base[2 * hc:]).reshape(-1, hc, hc)
        matrix = matrix.softmax(-1) + self.args.hc_eps
        matrix = matrix / (matrix.sum(-2, keepdim=True) + self.args.hc_eps)
        for _ in range(self.args.hc_sinkhorn_iters - 1):
            matrix = matrix / (matrix.sum(-1, keepdim=True) + self.args.hc_eps)
            matrix = matrix / (matrix.sum(-2, keepdim=True) + self.args.hc_eps)
        return pre, post, matrix

    def _attention(self, block: int, x: torch.Tensor, positions: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        p = f"blk.{block}."
        a = self.args
        q = _rms(_linear(x, self._w(p + "attn_q_a.weight")), self._w(p + "attn_q_a_norm.weight"), a.norm_eps)
        q = _linear(q, self._w(p + "attn_q_b.weight")).reshape(-1, a.n_heads, a.head_dim)
        rd = a.rope_head_dim
        q = torch.cat((q[..., :-rd], _rope(q[..., -rd:], positions, a.rope_theta)), -1)
        kv = torch.cat((context, self._kv(block, x, positions)), 0)
        score = torch.einsum("thd,kd->thk", q, kv) * a.head_dim ** -0.5
        sink = self._w(p + "attn_sinks.weight")
        maximum = torch.maximum(score.amax(-1), sink[None, :])
        prob = torch.exp(score - maximum[..., None])
        denom = prob.sum(-1) + torch.exp(sink[None, :] - maximum)
        out = torch.einsum("thk,kd->thd", prob, kv) / denom[..., None]
        out = torch.cat((out[..., :-rd], _rope(out[..., -rd:], positions, a.rope_theta, inverse=True)), -1)
        out = _fp8_round(out.reshape(x.shape[0], a.o_groups, -1))
        w = self._w(p + "attn_output_a.weight").reshape(a.o_groups, -1, out.shape[-1])
        if w.is_cuda and not _FP32_LINEAR and w.dtype in (torch.float16, torch.bfloat16):
            # FreeToken-ROCm: one batched half GEMM over the groups, fp32 accumulation (the fp32 weight was a 128 MB copy a call)
            scale = out.abs().amax(-1, keepdim=True).float().clamp_min(1e-20)  # per (token, group) row, as in _linear
            out = (torch.bmm((out / scale).to(w.dtype).transpose(0, 1), w.transpose(1, 2)).transpose(0, 1).float() * scale).flatten(1)
        else:
            out = out.float()
            out = torch.cat([out[:, g] @ w[g].float().T for g in range(a.o_groups)], dim=-1)
        return _linear(out, self._w(p + "attn_output_b.weight"))

    def _moe(self, block: int, x: torch.Tensor) -> torch.Tensor:
        p = f"blk.{block}."
        a = self.args
        scores = F.softplus(_linear(x, self._w(p + "ffn_gate_inp.weight"))).sqrt()
        ids = (scores + self._w(p + "exp_probs_b.bias")).topk(self.expert_topk, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * a.route_scale
        result = torch.zeros_like(x, dtype=torch.float32)
        for expert in torch.unique(ids).tolist():
            rows, slots = torch.where(ids == expert)
            v = x[rows]
            names = [p + f"ffn_{kind}_exps.weight" for kind in ("gate", "up", "down")]
            packed = [self.weights.packed_expert(n, expert) for n in names] if hasattr(self.weights, "packed_expert") else [None] * 3
            if packed[0] is not None and len(rows) <= MXFP4_GEMV_MAX_M:
                v = v.float().contiguous()
                h = F.silu(mxfp4_gemv(v, packed[0]).clamp(max=a.swiglu_limit)) * mxfp4_gemv(v, packed[1]).clamp(-a.swiglu_limit, a.swiglu_limit)
                result.index_add_(0, rows, mxfp4_gemv((h * weights[rows, slots, None]).contiguous(), packed[2]))
                continue
            gate, up, down = (self.weights.get(n, expert) for n in names)
            h = F.silu(_linear(v, gate).clamp(max=a.swiglu_limit)) * _linear(v, up).clamp(-a.swiglu_limit, a.swiglu_limit)
            result.index_add_(0, rows, _linear(h * weights[rows, slots, None], down))
        gate = _linear(x, self._w(p + "ffn_gate_shexp.weight")).clamp(max=a.swiglu_limit)
        up = _linear(x, self._w(p + "ffn_up_shexp.weight")).clamp(-a.swiglu_limit, a.swiglu_limit)
        return result + _linear(F.silu(gate) * up, self._w(p + "ffn_down_shexp.weight"))

    def _tick(self, name: str) -> None:
        """FT_DSPARK_TIMING probe inside the blocks (synchronizes; off unless the drafter turned it on)."""
        if self.times is None:
            return
        torch.cuda.synchronize()
        now = time.perf_counter()
        self.times[name] = self.times.get(name, 0.0) + now - self._t
        self._t = now

    def forward(self, embeddings: torch.Tensor, positions: torch.Tensor, context: list[torch.Tensor]) -> torch.Tensor:
        a = self.args
        if self.times is not None:
            torch.cuda.synchronize()
            self._t = time.perf_counter()
        streams = embeddings.float().unsqueeze(1).expand(-1, a.hc_mult, -1).contiguous()
        pre = torch.zeros(embeddings.shape[0], a.hc_mult, device=embeddings.device)
        pre[:, 0] = 1
        for block in range(self.num_blocks):
            attn_pre, post, comb = self._mix(streams, block, "attn")
            x = _rms((pre[..., None] * streams).sum(1), self._w(f"blk.{block}.attn_norm.weight"), a.norm_eps)
            self._tick("mix")
            y = self._attention(block, x, positions, context[block])
            self._tick("attention")
            streams = post[..., None] * y[:, None, :] + (comb[..., None] * streams[:, :, None, :]).sum(1)
            pre, post, comb = self._mix(streams, block, "ffn")
            x = _rms((attn_pre[..., None] * streams).sum(1), self._w(f"blk.{block}.ffn_norm.weight"), a.norm_eps)
            self._tick("mix")
            y = self._moe(block, x)
            self._tick("moe")
            streams = post[..., None] * y[:, None, :] + (comb[..., None] * streams[:, :, None, :]).sum(1)
        return (pre[..., None] * streams).sum(1)
