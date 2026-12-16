"""Qwen3.8-Flash-Next MTP (``nextn``) draft head.

One trunk-shaped block that predicts the token after next. Where the Qwen3.5/3.6 head reads a plain hidden
state, this one is conditioned on the trunk's wide residual ``R`` ([hc_count*hidden], before the final
mixer) and stays on hyper-connection streams until its own mixer folds them for the LM head::

    h = hnorm(R)                       # per stream, (1 + w) over each hidden slice
    e = enorm(embed_tokens[x])         # [hidden], repeated across the streams
    S = eh_proj(concat(e, h_s))        # per stream s, e first
    S = trunk block(S)                 # QSA attention + MoE, each hyper-connection wrapped
    out = hc_head mixer(S)             # the trunk's final mixer, with the head's own weights
    logits = lm_head(out)              # the target's

Follows llama.cpp ``llama_model_qwen4exp::graph_mtp``. A chained draft step feeds ``S`` (before the mixer) back as
the next ``R``, which is what llama.cpp's ``h_nextn`` of the draft graph is.

llama.cpp writes compress ratio 0 for the draft block, so its attention is dense; this head runs QSA like the
trunk's full-attention layers, with the indexer the sidecar ships. The two agree while a request sees at most
``index_budget + index_ratio - 1`` tokens (every complete block is selected) and the target verifies every draft.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import torch
from freetoken.core import get_global_ctx
from freetoken.layers import BaseOP
from freetoken.layers.linear import LinearReplicated
from freetoken.models.qwen3_5_moe.mtp_head import Qwen3_5MTP

from .hc import GatedResidual, GroupedPlusOneRMSNorm

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


class Qwen4ExpMTPHead(BaseOP):
    """The ``nextn`` draft block. ``layer_id`` is its slot in the attention backend and KV pool: one past the
    trunk's last layer, which is also how the sidecar names it (``blk.<n_layer>.*``)."""

    def __init__(self, config: "ModelConfig", layer_id: int, *, prefix: str = "mtp") -> None:
        from .model import Qwen4ExpDecoderLayer

        args = config.qwen4_args
        self.layer_id = layer_id
        self.hc_count = args.hc_count
        self.hidden_size = config.hidden_size
        self.enorm = GroupedPlusOneRMSNorm(config.hidden_size, config.rms_norm_eps, 1)
        self.hnorm = GroupedPlusOneRMSNorm(args.ple_state_width, config.rms_norm_eps, args.hc_count)
        self.eh_proj = LinearReplicated(
            2 * config.hidden_size, config.hidden_size, has_bias=False,
            quant_config=config.quant, prefix=f"{prefix}.eh_proj",
        )
        self.layer = Qwen4ExpDecoderLayer(config, layer_id, prefix=f"{prefix}.layer")
        # the sidecar carries attn_q/k/v and the indexer for the block, whatever the layer pattern says past the end
        assert not self.layer._is_linear, f"MTP block {layer_id} was built as linear attention; the config's layer pattern disagrees with the weights"
        assert self.layer.ple is None, f"MTP block {layer_id} must not carry a PLE layer"
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False, prefix=f"{prefix}.hyper_connection_mixer")

    def forward_chain(self, hidden: torch.Tensor, token_embed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``hidden`` [T, hc*hidden] is the trunk's wide residual at t (or the previous draft step's block
        output), ``token_embed`` [T, hidden] the embedding of the token at t+1. Returns the LM-head input
        [T, hidden] and the block output [T, hc*hidden], the next chained step's ``hidden``."""
        tokens = hidden.shape[0]
        streams = self._fused_prologue(hidden, token_embed)
        if streams is not None:
            out, x, _ = self.hyper_connection_mixer.mix(*self.layer.forward(streams.view(tokens, -1), get_global_ctx().batch))
            return x, out
        h = self.hnorm.forward(hidden).view(tokens, self.hc_count, self.hidden_size)
        e = self.enorm.forward(token_embed).unsqueeze(1).expand(-1, self.hc_count, -1)
        streams = self.eh_proj.forward(torch.cat([e, h], dim=-1).view(tokens * self.hc_count, -1))
        out, x, _ = self.hyper_connection_mixer.mix(*self.layer.forward(streams.view(tokens, -1), get_global_ctx().batch))
        return x, out

    def _fused_prologue(self, hidden: torch.Tensor, token_embed: torch.Tensor) -> torch.Tensor | None:
        """``eh_proj(cat(enorm(e), hnorm(R)))`` with both norms, the concat and the GEMV's quantize in one generated launch."""
        from freetoken.fusion import glue, tune

        tokens = hidden.shape[0]
        wh, we = self.hnorm.weight, self.enorm.weight
        glue.record_use("mtp.request", None, {"R": hidden, "e": token_embed, "w_h": wh, "w_e": we})
        if (not glue.region_enabled("mtp") or not glue.enabled(hidden) or not glue.enabled(token_embed) or token_embed.dtype != hidden.dtype
                or (2 * self.hidden_size) % 512 or wh.dtype != we.dtype or not (wh.is_contiguous() and we.is_contiguous())
                or not glue.vector_gemv_ready(self.eh_proj, tokens * self.hc_count)):
            return None
        kernel = glue.mtp_prologue_kernel(self.hc_count, self.hidden_size, float(self.hnorm.eps), float(self.enorm.eps),
                                          hidden.dtype, wh.dtype)
        choice = None if kernel is None else tune.select((kernel,), tokens, 0, [glue.KernelConfig(num_warps=4)], hidden.device.index)
        if choice is None:
            return None
        xq = choice[0]({"R": hidden, "e": token_embed, "w_h": wh.view(-1), "w_e": we.view(-1)}, choice[1])["xq"]
        glue.record_use("mtp.used", choice[0], {"R": hidden, "e": token_embed, "w_h": wh, "w_e": we})
        # one row per (token, stream): with 2 * hidden a multiple of 512 values, the per-token blocks are the per-row blocks
        xq = xq.view(tokens * self.hc_count, -1)
        return glue.run_quantized_gemv(self.eh_proj, xq, tokens * self.hc_count, 2 * self.hidden_size, hidden.dtype)

    def forward(self, hidden: torch.Tensor, token_embed: torch.Tensor) -> torch.Tensor:
        return self.forward_chain(hidden, token_embed)[0]


# ----------------------------------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------------------------------

_BORROWED = ("embed_tokens", "shared_head_head")


def mtp_draft_layer(model_path: str) -> int | None:
    """The block index a GGUF's draft head occupies (its ``nextn`` tensors), or ``None`` if it has none."""
    from freetoken.models.gguf.reader import gguf_tensor_index
    from freetoken.models.qwen3_5_moe.gguf import nextn_block

    return nextn_block(gguf_tensor_index(model_path))


def check_head_metadata(path: str, md: dict) -> None:
    """The sidecar must hold one draft block that borrows the target's embedding and LM head."""
    n_nextn = int(md.get("qwen4exp.nextn_predict_layers", 0))
    if n_nextn != 1:
        raise NotImplementedError(f"{path}: qwen4exp MTP has one draft block, the GGUF declares {n_nextn}")
    if not md.get("qwen4exp.nextn_shared_target_tensors", False):
        from freetoken.models.gguf.reader import gguf_tensor_index

        # llama.cpp's own MTP sidecars (unsloth's Qwen4-35B-A3B) carry a copy of the target's embedding and LM head without the flag;
        # Qwen4 MTP has no dedicated ones (HF mtp_use_dedicated_embeddings false), so the head borrows the target's as usual
        index = gguf_tensor_index(path)
        if "token_embd.weight" not in index or "output.weight" not in index:
            raise NotImplementedError(f"{path}: a draft head with its own embedding and LM head is not supported")
        from freetoken.utils import init_logger

        init_logger(__name__).warning_rank0(f"{path}: ignoring the sidecar's token_embd/output copies, the draft head uses the target's")


def iter_gguf_mtp_weights(model_path: str, config: "ModelConfig", prefix: str = "mtp") -> Iterator[tuple[str, torch.Tensor]]:
    """The draft block's dense tensors under ``prefix`` (``Qwen4ExpMTPHead``'s naming), packed like the trunk's.

    ``config`` is the target's: the sidecar carries no PLE or vision keys. The block itself is read by the trunk's
    own layer reader, so the two cannot drift. The routed experts load with ``load_gguf_expert_banks(path, 1, first_layer=<block>)``."""
    from freetoken.models.gguf.reader import gguf_tensor_index
    from freetoken.models.gguf.tensors import fused, matrix

    from .gguf import _info, _iter_block, _norm

    index = gguf_tensor_index(model_path)
    n = mtp_draft_layer(model_path)
    if n is None:
        raise ValueError(f"{model_path}: no nextn (MTP draft) block")
    blk = f"blk.{n}"
    hidden, args = config.hidden_size, config.qwen4_args
    for leaf in _BORROWED:
        if f"{blk}.nextn.{leaf}.weight" in index:
            raise NotImplementedError(f"{model_path}: nextn.{leaf} is not supported, the head borrows the target's")
    yield f"{prefix}.enorm.weight", _norm(index, f"{blk}.nextn.enorm")
    yield f"{prefix}.hnorm.weight", _norm(index, f"{blk}.nextn.hnorm")
    eh = _info(index, f"{blk}.nextn.eh_proj")
    yield from fused(f"{prefix}.eh_proj", [eh], [matrix(eh)], 2 * hidden)
    for proj, k in (("down", hidden * args.hc_count), ("up", args.hc_lowrank)):
        info = _info(index, f"{blk}.nextn.hc_head_{proj}")
        yield from fused(f"{prefix}.hyper_connection_mixer.input_mix_weight_{proj}", [info], [matrix(info)], k)
    yield f"{prefix}.hyper_connection_mixer.hc_norm.weight", _norm(index, f"{blk}.nextn.hc_head_norm")
    # the draft block is QSA without PLE: read it as the target's first such layer (the id only picks that branch)
    like = next(i for i in range(config.num_layers) if not config.is_linear_layer(i) and i not in args.ple_layer_ids)
    yield from _iter_block(index, {}, blk, f"{prefix}.layer", config, like)  # metadata is read for PLE layers only


class Qwen4ExpMTP(Qwen3_5MTP):
    """``--speculative-algorithm mtp`` for qwen4exp GGUFs: the draft block of a sidecar GGUF (``mtp-*.gguf``,
    ``nextn_shared_target_tensors``) beside the target."""

    def draft_layer(self, path: str) -> int | None:
        return mtp_draft_layer(path)

    def locate(self, model_path: str, draft_path: str | None):
        from freetoken.models.gguf.reader import load_gguf_metadata

        source = super().locate(model_path, draft_path)
        check_head_metadata(source.path, load_gguf_metadata(source.path))
        return source

    def head_config(self, config: "ModelConfig", source):
        """The head keeps its own MoE geometry: a sidecar cut from the base model has 512 experts, a pruned fine-tune beside it fewer."""
        from freetoken.models.gguf.reader import load_gguf_metadata
        from freetoken.speculative.mtp import replace_config

        md = load_gguf_metadata(source.path)
        kv = lambda key: int(md[f"qwen4exp.{key}"])
        if kv("embedding_length") != config.hidden_size:
            raise ValueError(f"{source.path}: draft head is {kv('embedding_length')} wide, the checkpoint {config.hidden_size}")
        return replace_config(
            config,
            num_experts=kv("expert_count"),
            num_experts_per_tok=kv("expert_used_count"),
            moe_intermediate_size=kv("expert_feed_forward_length"),
            shared_expert_intermediate_size=kv("expert_shared_feed_forward_length"),
            # one bank of its own whatever the target's (a two-bank target's expert_banks name the decoder's layers)
            expert_banks=None,
            router_experts=0,
        )

    def build_head(self, config: "ModelConfig", layer_id: int):
        return Qwen4ExpMTPHead(config, layer_id)

    def iter_weights(self, source, config: "ModelConfig"):
        for name, tensor in iter_gguf_mtp_weights(source.path, config):
            yield name.removeprefix("mtp."), tensor

    def build_token_modules(self, model, config: "ModelConfig", source, *, dtype):
        return self.embed_tokens(model), self.lm_head(model)

    def iter_token_weights(self, source, config: "ModelConfig"):
        return iter(())


QWEN4_EXP_MTP = Qwen4ExpMTP()


__all__ = ["QWEN4_EXP_MTP", "Qwen4ExpMTP", "Qwen4ExpMTPHead", "check_head_metadata", "iter_gguf_mtp_weights", "mtp_draft_layer"]
