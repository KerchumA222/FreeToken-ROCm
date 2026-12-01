"""DFlash 2 block drafting for compatible Flint checkpoints.

The drafter is deliberately limited to the HF DFlash2 checkpoint format. It borrows
Flint's token embedding and LM head, and consumes selected target-layer activations.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open

from freetoken.core import Batch, Req
from freetoken.utils import init_logger

logger = init_logger(__name__)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    hidden = x.float()
    scale = torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + eps)
    return weight * (hidden * scale).to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def _rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    dim = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    phase = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    phase = torch.cat((phase, phase), dim=-1)[None, None]
    return x * phase.cos().to(x.dtype) + _rotate_half(x) * phase.sin().to(x.dtype)


class DFlash2Drafter:
    """One-request DFlash2 drafter with bounded target-context storage."""

    # the target hands this drafter its hidden-state taps (the scheduler captures them); drafters that read only host history say False
    needs_taps = True

    def __init__(self, config, target_model, *, device: torch.device):
        if config.tp_info.size != 1:
            raise NotImplementedError("DFlash2 currently requires tensor parallelism 1")
        if config.model_spec.model_cls != "FlintForCausalLM":
            raise NotImplementedError("DFlash2 support is currently limited to FlintForCausalLM")
        draft_path = config.speculative_draft_model_path
        if not draft_path:
            raise ValueError("--speculative-algorithm dflash2 requires --speculative-draft-model-path")
        local = Path(draft_path).expanduser()
        if local.is_dir():
            self.path = local
        else:
            self.path = Path(snapshot_download(draft_path, allow_patterns=["config.json", "model.safetensors"]))
        with (self.path / "config.json").open() as f:
            self.hf = json.load(f)
        if "DFlash2DraftModel" not in self.hf.get("architectures", ()):
            raise ValueError(f"{self.path}: expected a DFlash2DraftModel checkpoint")
        self.dflash = self.hf["dflash_config"]
        self.target_layers = tuple(int(i) for i in self.dflash["target_layer_ids"])
        if (
            len(self.target_layers) != 5
            or self.hf["hidden_size"] != config.model_config.hidden_size
            or self.hf["vocab_size"] != config.model_config.vocab_size
        ):
            raise ValueError("DFlash2 checkpoint target layer taps or hidden size do not match Flint")
        if any(i >= config.model_config.num_layers for i in self.target_layers):
            raise ValueError("DFlash2 checkpoint references a target layer that Flint does not have")
        if int(self.dflash["block_size"]) != 8:
            raise NotImplementedError("this DFlash2 path currently supports the checkpoint's block_size=8")
        if int(self.dflash["conv_kernel_size"]) != 2:
            raise NotImplementedError("this DFlash2 path currently supports two-tap dynamic convolutions")

        self.device = device
        self.dtype = config.dtype
        self.target_model = target_model
        self.hidden_size = int(self.hf["hidden_size"])
        self.intermediate_size = int(self.hf["intermediate_size"])
        self.num_heads = int(self.hf["num_attention_heads"])
        self.num_kv_heads = int(self.hf["num_key_value_heads"])
        self.head_dim = int(self.hf["head_dim"])
        self.block_size = 8
        self.draft_tokens = 7
        self.context_window = int(self.hf["sliding_window"])
        self.conv_group_size = int(self.dflash["conv_group_size"])
        self.selector_top_k = int(self.dflash["selector_top_k"])
        self.selector_rank = int(self.dflash["selector_rank"])
        self.mask_token_id = int(self.dflash["mask_token_id"])
        self.eps = float(self.hf["rms_norm_eps"])
        self.rope_theta = float(self.hf["rope_parameters"]["rope_theta"])
        self.contexts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        self.weights: dict[str, torch.Tensor] = {}
        with safe_open(str(self.path / "model.safetensors"), framework="pt", device="cpu") as f:
            for key in f.keys():
                self.weights[key] = f.get_tensor(key).to(device=device, dtype=self.dtype)
        self.predecessor_codebook = self.weights.pop("candidate_selector.predecessor_codebook").float().cpu()
        self.successor_codebook = self.weights.pop("candidate_selector.successor_codebook").float().cpu()
        self._validate_weights()
        logger.info_rank0(
            f"DFlash2 drafter loaded from {self.path}: block={self.block_size}, "
            f"draft_tokens={self.draft_tokens}, target_layers={self.target_layers}"
        )

    def _validate_weights(self) -> None:
        required = ["fc.weight", "hidden_norm.weight", "norm.weight", "candidate_selector.hidden_projection.weight"]
        required += [
            f"layers.{i}.{name}"
            for i in range(5)
            for name in (
                "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
                "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                "self_attn.q_norm.weight", "self_attn.k_norm.weight", "mlp.gate_proj.weight",
                "mlp.up_proj.weight", "mlp.down_proj.weight", "attention_conv.base_kernel",
                "attention_conv.kernel_projection.weight", "mlp_conv.base_kernel",
                "mlp_conv.kernel_projection.weight",
            )
        ]
        missing = [key for key in required if key not in self.weights]
        if missing:
            raise ValueError(f"{self.path}: DFlash2 checkpoint is missing tensors {missing[:8]}")

    def _w(self, name: str) -> torch.Tensor:
        return self.weights[name]

    def _linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        weight = self._w(name)
        return F.linear(x.to(weight.dtype), weight)

    def _context_kv(self, context: torch.Tensor, positions: torch.Tensor, layer: int):
        prefix = f"layers.{layer}.self_attn"
        context = _rms_norm(context, self._w("hidden_norm.weight"), self.eps)
        k = self._linear(f"{prefix}.k_proj.weight", context).view(-1, self.num_kv_heads, self.head_dim)
        v = self._linear(f"{prefix}.v_proj.weight", context).view(-1, self.num_kv_heads, self.head_dim)
        k = _rms_norm(k, self._w(f"{prefix}.k_norm.weight"), self.eps)
        k = _rope(k.transpose(0, 1).unsqueeze(0), positions, self.rope_theta)[0].transpose(0, 1)
        return k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)

    def _conv(self, x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        # x=[block, hidden], delta=[block, taps, groups], base=[taps, hidden]
        n, hidden = x.shape
        groups = hidden // self.conv_group_size
        xg = x.float().view(n, groups, self.conv_group_size)
        delta = delta.float()
        base = base.float()
        out = base[0].view(groups, self.conv_group_size) * xg
        out = torch.addcmul(out, delta[:, 0, :, None], xg)
        if n > 1:
            prev = torch.cat((torch.zeros_like(xg[:1]), xg[:-1]), dim=0)
            out = out + base[1].view(groups, self.conv_group_size) * prev
            out = torch.addcmul(out, delta[:, 1, :, None], prev)
        return out.reshape(n, hidden)

    def _grouped_conv(self, x: torch.Tensor, prefix: str, side: int):
        p = f"{prefix}.kernel_projection.weight"
        groups = self.hidden_size // self.conv_group_size
        delta = self._linear(p, x).view(self.block_size, 2, 2, groups)
        if side == 0:
            return self._conv(x, delta[:, 0], self._w(f"{prefix}.base_kernel")[0]), delta[:, 1]
        return self._conv(x, delta, self._w(f"{prefix}.base_kernel")[1])

    def _draft_layer(self, x: torch.Tensor, residual: torch.Tensor | None, positions: torch.Tensor,
                     context_positions: torch.Tensor, context_kv, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        prefix = f"layers.{layer}"
        if residual is None:
            residual = x.float()
            x = _rms_norm(x, self._w(f"{prefix}.input_layernorm.weight"), self.eps)
        else:
            # FP16 layer outputs can exceed the residual sum's range on this draft stack.
            residual = residual.float() + x.float()
            x = _rms_norm(residual, self._w(f"{prefix}.input_layernorm.weight"), self.eps)

        conv_prefix = f"{prefix}.attention_conv"
        x, conv_delta = self._grouped_conv(x, conv_prefix, 0)
        attn_prefix = f"{prefix}.self_attn"
        q = self._linear(f"{attn_prefix}.q_proj.weight", x).view(self.block_size, self.num_heads, self.head_dim)
        k = self._linear(f"{attn_prefix}.k_proj.weight", x).view(self.block_size, self.num_kv_heads, self.head_dim)
        v = self._linear(f"{attn_prefix}.v_proj.weight", x).view(self.block_size, self.num_kv_heads, self.head_dim)
        q = _rms_norm(q, self._w(f"{attn_prefix}.q_norm.weight"), self.eps)
        k = _rms_norm(k, self._w(f"{attn_prefix}.k_norm.weight"), self.eps)
        q = _rope(q.transpose(0, 1).unsqueeze(0), positions, self.rope_theta)
        k = _rope(k.transpose(0, 1).unsqueeze(0), positions, self.rope_theta)
        ck, cv = context_kv
        keys = torch.cat((ck, k), dim=2).repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        values = torch.cat((cv, v.transpose(0, 1).unsqueeze(0)), dim=2).repeat_interleave(
            self.num_heads // self.num_kv_heads, dim=1
        )
        query_positions = positions[:, None]
        key_positions = torch.cat((context_positions, positions))
        allowed = key_positions[None, :] > (query_positions - self.context_window)
        mask = allowed[None, None, :, :]
        attn = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
        attn = attn[0].transpose(0, 1).reshape(self.block_size, self.num_heads * self.head_dim)
        x = self._linear(f"{attn_prefix}.o_proj.weight", attn)
        x = self._conv(x, conv_delta, self._w(f"{conv_prefix}.base_kernel")[1])

        residual = residual + x.float()
        x = _rms_norm(residual, self._w(f"{prefix}.post_attention_layernorm.weight"), self.eps)
        conv_prefix = f"{prefix}.mlp_conv"
        x, conv_delta = self._grouped_conv(x, conv_prefix, 0)
        gate = self._linear(f"{prefix}.mlp.gate_proj.weight", x)
        up = self._linear(f"{prefix}.mlp.up_proj.weight", x)
        mlp_hidden = F.silu(gate) * up
        x = self._linear(f"{prefix}.mlp.down_proj.weight", mlp_hidden)
        x = self._conv(x, conv_delta, self._w(f"{conv_prefix}.base_kernel")[1])
        return x, residual

    def _generate(self, context: torch.Tensor, context_positions: torch.Tensor, anchor: int | torch.Tensor, anchor_position: int):
        if context.shape[0] > self.context_window:
            context, context_positions = context[-self.context_window :], context_positions[-self.context_window :]
        # The flattened target taps are combined once, then projected into each draft layer's context KV.
        context = self._linear("fc.weight", context.reshape(context.shape[0], -1))
        anchor_id = torch.as_tensor(anchor, dtype=torch.int64, device=self.device).reshape(1)
        mask_ids = torch.full((self.draft_tokens,), self.mask_token_id, dtype=torch.int64, device=self.device)
        block_ids = torch.cat((anchor_id, mask_ids))
        x = self.target_model.model.embed_tokens.forward(block_ids)
        positions = torch.arange(anchor_position, anchor_position + self.block_size, device=self.device, dtype=torch.int64)
        context_kvs = [self._context_kv(context, context_positions, i) for i in range(5)]
        residual = None
        for i in range(5):
            x, residual = self._draft_layer(x, residual, positions, context_positions, context_kvs[i], i)
        x = _rms_norm(residual + x, self._w("norm.weight"), self.eps)
        head = self.target_model.lm_head
        if head.tied_embedding is None:
            logits = head.quant_method.apply(head, x[1:].to(self.dtype)).float()
        else:
            logits = head.tied_embedding.quant_method.logits(head.tied_embedding, x[1:].to(self.dtype), head.bias).float()
        # ROCm's GPU topk kernel faults on Flint's full vocabulary width on gfx1030.
        # The logits are only a few MiB for this fixed seven-token block, so rank them on CPU.
        candidate_logits, candidate_ids = torch.topk(logits.cpu(), self.selector_top_k, dim=-1)
        selector_hidden = self._linear("candidate_selector.hidden_projection.weight", x[1:]).float().cpu()
        chosen = []
        previous = int(anchor_id[0])
        for pos in range(self.draft_tokens):
            ids = candidate_ids[pos]
            unary = candidate_logits[pos]
            pair = (self.predecessor_codebook[previous] * selector_hidden[pos]) @ self.successor_codebook[ids].T
            index = (unary + pair).argmax()
            previous = int(ids[index])
            chosen.append(previous)
        return torch.tensor(chosen, dtype=torch.int32, device=self.device)

    def _append_context(self, req: Req, hidden_taps: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # hidden_taps is [tap, rows, hidden], and only the captured suffix of each request is retained.
        new_features = hidden_taps.transpose(0, 1).contiguous()
        old = self.contexts.get(req.uid)
        if old is not None:
            features = torch.cat((old[0], new_features), dim=0)
            pos = torch.cat((old[1], positions.to(torch.int64)), dim=0)
        else:
            features, pos = new_features, positions.to(torch.int64)
        features, pos = features[-self.context_window :], pos[-self.context_window :]
        self.contexts[req.uid] = (features, pos)
        return features, pos

    def after_forward(self, batch: Batch, next_tokens: torch.Tensor) -> torch.Tensor:
        """Commit ordinary target rows and draft one block per request's sampled anchor."""
        result = torch.zeros((batch.size, self.draft_tokens), dtype=torch.int32, device=self.device)
        offsets = []
        offset = 0
        for req in batch.padded_reqs:
            n = req.extend_len
            offsets.append((offset, offset + n))
            offset += n
        capture_rows = getattr(batch, "hidden_tap_source_rows", tuple(range(batch.hidden_taps.shape[1])))
        source_to_capture = {source: i for i, source in enumerate(capture_rows)}
        capture_offset = 0
        for req_idx, req in enumerate(batch.padded_reqs[: batch.size]):
            lo, hi = offsets[req_idx]
            selected = [source_to_capture[r] for r in range(max(lo, hi - self.context_window), hi) if r in source_to_capture]
            if not selected:
                continue
            taps = batch.hidden_taps[:, selected]
            positions = batch.positions[torch.tensor([capture_rows[i] for i in selected], device=self.device)]
            context, context_positions = self._append_context(req, taps, positions)
            if batch.is_prefill:
                from freetoken.scheduler.prefill import ChunkedReq

                if isinstance(req, ChunkedReq):
                    continue
                row = hi - 1
                sample_row = req_idx
            else:
                row = hi - 1
                sample_row = req_idx
            anchor = next_tokens[sample_row]
            anchor_pos = int(batch.positions[row]) + 1
            result[req_idx] = self._generate(context, context_positions, anchor, anchor_pos)
        return result

    def after_verify(self, req: Req, hidden_taps: torch.Tensor, positions: torch.Tensor, anchor: int,
                     anchor_position: int) -> torch.Tensor:
        """Commit only the accepted target rows, then draft from the target's next token."""
        context, context_positions = self._append_context(req, hidden_taps, positions)
        return self._generate(context, context_positions, anchor, anchor_position)

    def draft_chain(self, batch: Batch, token_pool: torch.Tensor) -> torch.Tensor:
        """Stage the remainder of each request's cached DFlash2 block."""
        k, reqs = batch.spec.k, batch.spec.reqs
        chain = torch.tensor(
            [r.pending_drafts[1:k] for r in reqs], dtype=torch.int32, device=self.device
        )
        for i, req in enumerate(reqs):
            if k > 1:
                token_pool[req.table_idx, req.cached_len + 2 : req.cached_len + 1 + k] = chain[i]
        return chain

    def clear(self, req: Req) -> None:
        self.contexts.pop(req.uid, None)

