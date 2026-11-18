"""GGUF adapter for DeepSeek-V4.1 text checkpoints.

The architecture keeps the native V4.1 execution path; GGUF matrices are exposed in that
path's state-dict names and routed experts remain in the existing GGUF offload banks.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING, Iterator

import torch

from freetoken.layers.quantization.ggml_types import forced_dense, is_quantized
from freetoken.models.deepseek_v4.gguf import _float
from freetoken.models.gguf.reader import GgufTensorInfo, gguf_tensor_index
from freetoken.models.gguf.tensors import check_scales, fused, matrix

from .args import DeepseekV41Args
from .config import parse_config

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig
    from freetoken.models.gguf.config import GgufConfigShim

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_LEAVES = {
    "attn.wq_a": "attn_q_a", "attn.wq_b": "attn_q_b", "attn.wkv": "attn_kv",
    "attn.wo_b": "attn_output_b", "attn.wo_a_groups": "attn_output_a", "attn.compressor.wkv": "attn_compressor_kv",
    "attn.compressor.wgate": "attn_compressor_gate", "attn.indexer.wk": "indexer.attn_k",
    "attn.indexer.wq_b": "indexer.attn_q_b", "attn.indexer.weights_proj": "indexer.proj",
    "ffn.shared_experts.w1": "ffn_gate_shexp", "ffn.shared_experts.w3": "ffn_up_shexp",
    "ffn.shared_experts.w2": "ffn_down_shexp",
    "ffn.experts.0.w1": "ffn_gate_exps", "ffn.experts.0.w3": "ffn_up_exps",
    "ffn.experts.0.w2": "ffn_down_exps",
    "engram.wkv": "engram_wkv",
}


def to_gguf(name: str, tensors: dict[str, int]) -> tuple[str, ...]:
    if name == "model.embed":
        return ("token_embd",)
    if name in ("model.head", "head"):
        return ("output",)
    match = _LAYER_RE.match(name)
    if match is None:
        return ()
    leaf = _LEAVES.get(re.sub(r"^(attn\.wo_a_groups)\.\d+$", r"\1", match.group(2)))
    if leaf == "engram_wkv" and f"blk.{match.group(1)}.engram_wkv.weight" not in tensors:
        leaf = "engram_kv"  # its name in newer GGUFs (the Coder builds)
    return () if leaf is None else (f"blk.{match.group(1)}.{leaf}",)


def _key(md: dict, prefix: str, key: str, default=None):
    return md.get(f"{prefix}.{key}", default)


def _ratios(index: dict[str, GgufTensorInfo], layers: int, md: dict, prefix: str) -> tuple[int, ...]:
    declared = _key(md, prefix, "attention.compress_ratios")
    if isinstance(declared, (list, tuple)) and len(declared) >= layers:
        return tuple(int(x) for x in declared[:layers])
    out = []
    for layer in range(layers):
        blk = f"blk.{layer}"
        if f"{blk}.attn_compressor_kv.weight" not in index:
            out.append(0)
        elif f"{blk}.indexer.proj.weight" in index:
            out.append(2 if _key(md, prefix, "attention.compress_ratios") is None else 4)
        else:
            out.append(8)
    if any(out):
        raise ValueError("DeepSeek-V4.1 GGUF must include attention.compress_ratios metadata")
    return tuple(out)


def _args(shim: "GgufConfigShim") -> DeepseekV41Args:
    md, p = shim.metadata, shim.model_type
    need = lambda key: _key(md, p, key)
    n = int(need("block_count"))
    index = gguf_tensor_index(shim.model_path)
    ratios = _ratios(index, n, md, p)
    def value(*keys, default=None):
        for key in keys:
            result = need(key)
            if result is not None:
                return result
        return default
    def required(key, *aliases):
        result = value(key, *aliases)
        if result is None:
            raise KeyError(f"missing GGUF metadata key {p}.{key}")
        return result
    # Convert the GGUF metadata into the field names consumed by the native V4.1 config.
    clamp = required("swiglu_clamp_exp")
    if isinstance(clamp, (list, tuple)):
        if not clamp or len({float(x) for x in clamp}) != 1:
            raise NotImplementedError("DeepSeek-V4.1 GGUF needs one uniform swiglu_clamp_exp")
        clamp = clamp[0]
    clamp_shared = _key(md, p, "swiglu_clamp_shexp", clamp)
    shared_values = list(clamp_shared) if isinstance(clamp_shared, (list, tuple)) else [clamp_shared]
    if not shared_values or any(float(value) != float(clamp) for value in shared_values):
        raise NotImplementedError("DeepSeek-V4.1 GGUF needs matching routed and shared SwiGLU clamps")
    from freetoken.third_party.gguf.constants import ExpertGatingFuncType

    if int(required("expert_gating_func")) != int(ExpertGatingFuncType.SQRTSOFTPLUS):
        raise NotImplementedError("DeepSeek-V4.1 GGUF requires sqrtsoftplus expert gating")
    if not bool(required("expert_weights_norm")):
        raise NotImplementedError("DeepSeek-V4.1 GGUF without normalized expert weights is not supported")
    raw = {
        "vocab_size": shim.vocab_size,
        "dim": int(required("embedding_length")),
        "moe_inter_dim": int(required("expert_feed_forward_length")),
        "n_layers": n,
        "n_mtp_layers": 0,
        "n_heads": int(required("attention.head_count")),
        "n_routed_experts": int(required("expert_count")),
        "n_shared_experts": int(_key(md, p, "expert_shared_count", 1)),
        "n_activated_experts": int(required("expert_used_count")),
        "score_func": "sqrtsoftplus",
        "route_scale": float(required("expert_weights_scale")),
        "swiglu_limit": float(clamp),
        "q_lora_rank": int(required("attention.q_lora_rank")),
        "head_dim": int(required("attention.key_length")),
        "rope_head_dim": int(required("rope.dimension_count")),
        "norm_eps": float(required("attention.layer_norm_rms_epsilon")),
        "o_groups": int(required("attention.output_group_count")),
        "o_lora_rank": int(required("attention.output_lora_rank")),
        "window_size": int(required("attention.sliding_window")),
        "compress_ratios": ratios,
        "kv_source_layers": tuple(int(x) for x in required("attention.kv_source_layers", "kv_source_layer_ids")),
        "index_source_layers": tuple(int(x) for x in required("attention.indexer.source_layers", "index_source_layer_ids")),
        "compress_rope_theta": float(_key(md, p, "attention.compress_rope_freq_base", 160000.0)),
        "rope_theta": float(required("rope.freq_base")),
        "rope_factor": float(_key(md, p, "rope.scaling.factor", 1.0)),
        "original_seq_len": int(_key(md, p, "rope.scaling.original_context_length", required("context_length"))),
        "beta_fast": int(_key(md, p, "rope.scaling.yarn_beta_fast", 32)),
        "beta_slow": int(_key(md, p, "rope.scaling.yarn_beta_slow", 1)),
        "index_n_heads": int(required("attention.indexer.head_count")),
        "index_head_dim": int(required("attention.indexer.key_length")),
        "index_topk": int(required("attention.indexer.top_k")),
        "candidate_source_layer": int(value("attention.indexer.candidate_source_layer", "attention.candidate_source_layer_id", default=-1)),
        "candidate_topk_blocks": int(value("attention.indexer.candidate_top_k_blocks", "attention.candidate_topk_blocks", default=0)),
        "candidate_block_size": int(value("attention.indexer.candidate_block_size", "attention.candidate_block_size", default=0)),
        "hc_mult": int(required("hyper_connection.count")),
        "hc_sinkhorn_iters": int(required("hyper_connection.sinkhorn_iterations")),
        "hc_eps": float(required("hyper_connection.epsilon")),
        "engram_layer_ids": tuple(int(x) for x in value("ple.layers", "engram.layer_ids", default=())),
        "engram_num_embeddings": tuple(int(x) for x in value("ple.head_vocab_sizes", "engram.num_embeddings", default=())),
        "engram_max_ngram_size": int(value("ple.ngram_size", "engram.max_ngram_size", "engram_max_ngram_size", default=4)),
        "engram_vocab_size": int(value("engram.vocab_size", "engram_vocab_size", default=0)),
        "engram_n_heads": int(value("ple.heads_per_ngram", "engram.n_heads", "engram_n_heads", default=0)),
        "engram_head_dim": int(value("embedding_length_per_layer_input", "engram_head_dim", default=0)),
        "engram_pad_id": int(value("engram.pad_token_id", "engram_pad_token_id", default=2)),
        "engram_compressed_vocab_size": int(value("engram.compressed_vocab_size", "engram_compressed_vocab_size", default=0)),
    }
    sizes = _key(md, p, "ple.head_vocab_sizes")
    if sizes and raw["engram_layer_ids"] and not _key(md, p, "engram.num_embeddings"):
        per_layer = len(sizes) // len(raw["engram_layer_ids"])
        raw["engram_num_embeddings"] = tuple(
            sum(int(s) for s in sizes[i * per_layer : (i + 1) * per_layer])
            for i in range(len(raw["engram_layer_ids"]))
        )
        raw["engram_vocab_size"] = max(int(x) for x in sizes)
    token_map = _key(md, p, "engram.token_map", ())
    raw["engram_compressed_vocab_size"] = len(set(token_map)) if token_map else 0
    return DeepseekV41Args(**raw)


def parse_gguf_config(shim: "GgufConfigShim") -> ModelConfig:
    check_scales(shim.model_path)
    a = _args(shim)
    # Feed the family config builder a small HF-shaped object to keep its attention/KV setup canonical.
    from types import SimpleNamespace
    cfg = SimpleNamespace(**vars(a), max_position_embeddings=int(
        _key(shim.metadata, shim.model_type, "context_length", 4096)
    ))
    # parse_config uses HF field aliases; build its result then replace family args with the GGUF values.
    config = parse_config(cfg)
    return replace(config, dsv41_args=a, architectures=list(shim.architectures), expert_quant="gguf")


def wo_a_weights(attn: str, info: GgufTensorInfo, args: DeepseekV41Args) -> Iterator[tuple[str, torch.Tensor]]:
    """``wo_a`` as the attention module wants it: a quantized tensor stays packed, one slice of rows per output group (the module's
    ``wo_a_groups``); anything else is dequantized to one fp16 matrix."""
    if not is_quantized(info.ggml_type) or forced_dense(f"{attn}.wo_a_groups.0"):
        yield f"{attn}.wo_a", _float(info).flatten(0, 1).to(torch.float16)
        return
    rows = matrix(info)
    rows = rows.flatten(0, 1) if rows.ndim == 3 else rows
    per_group = rows.shape[0] // args.o_groups
    cols = args.n_heads * args.head_dim // args.o_groups
    for g in range(args.o_groups):
        yield from fused(f"{attn}.wo_a_groups.{g}", [info], [rows[g * per_group : (g + 1) * per_group]], cols)


def iter_gguf_weights(model_path: str, device: torch.device, *, include_moe_experts: bool,
                      include_non_moe: bool, include_vision: bool = True) -> Iterator[tuple[str, torch.Tensor]]:
    if include_moe_experts:
        raise ValueError("DeepSeek-V4.1 GGUF routed experts use the GGUF offload banks")
    if not include_non_moe:
        return
    from freetoken.utils import cached_load_hf_config
    cfg = parse_gguf_config(cached_load_hf_config(model_path))
    args, idx = cfg.dsv41_args, gguf_tensor_index(model_path)
    def t(name: str) -> GgufTensorInfo:
        key = name if name in idx else next((candidate for candidate in (f"{name}.weight", f"{name}.bias") if candidate in idx), name)
        if key not in idx:
            raise KeyError(f"{model_path}: missing tensor {key}")
        return idx[key]
    def bf(name): return _float(t(name)).to(torch.bfloat16)
    yield "model.embed.weight", _float(t("token_embd")).to(torch.float16)
    yield from fused("head", [t("output")], [matrix(t("output"))], args.dim)
    yield "model.norm.weight", bf("output_norm")
    for layer in range(args.n_layers):
        b, dst = f"blk.{layer}", f"model.layers.{layer}"
        yield f"{dst}.attn_norm.weight", bf(f"{b}.attn_norm")
        yield f"{dst}.ffn_norm.weight", bf(f"{b}.ffn_norm")
        for sub in ("attn", "ffn"):
            for part in ("fn", "base", "scale"):
                yield f"{dst}.hc_{sub}_{part}", _float(t(f"{b}.hc_{sub}_{part}"))
        attn = f"{dst}.attn"
        for proj, leaf, rows in (("wq_a", "attn_q_a", args.dim), ("wq_b", "attn_q_b", args.q_lora_rank),
                                 ("wkv", "attn_kv", args.dim), ("wo_b", "attn_output_b", args.o_groups * args.o_lora_rank)):
            info = t(f"{b}.{leaf}")
            yield from fused(f"{attn}.{proj}", [info], [matrix(info)], rows)
        yield f"{attn}.q_norm.weight", bf(f"{b}.attn_q_a_norm")
        yield f"{attn}.kv_norm.weight", bf(f"{b}.attn_kv_a_norm")
        yield from wo_a_weights(attn, t(f"{b}.attn_output_a"), args)
        yield f"{attn}.attn_sink", _float(t(f"{b}.attn_sinks"))
        role = args.roles[layer]
        if role.mode.value == "full":
            if role.ratio > 1:
                for leaf, dest in (("attn_compressor_kv", "wkv"), ("attn_compressor_gate", "wgate")):
                    yield f"{attn}.compressor.{dest}", bf(f"{b}.{leaf}")
            else:
                yield f"{attn}.compressor.wkv.weight", bf(f"{b}.attn_compressor_kv")
            yield f"{attn}.compressor.norm.weight", bf(f"{b}.attn_compressor_norm")
            info = t(f"{b}.indexer.attn_k")
            yield from fused(f"{attn}.indexer.wk", [info], [matrix(info)], args.head_dim)
            yield f"{attn}.indexer.k_norm.weight", bf(f"{b}.indexer.k_norm")
        if role.has_indexer:
            for proj, leaf, rows in (("wq_b", "indexer.attn_q_b", args.q_lora_rank), ("weights_proj", "indexer.proj", args.dim)):
                info = t(f"{b}.{leaf}")
                yield from fused(f"{attn}.indexer.{proj}", [info], [matrix(info)], rows)
        gate = f"{dst}.ffn.gate"
        yield f"{gate}.weight", bf(f"{b}.ffn_gate_inp")
        yield f"{gate}.bias", _float(t(f"{b}.exp_probs_b"))
        for proj, leaf, rows in (("w1", "ffn_gate_shexp", args.dim), ("w3", "ffn_up_shexp", args.dim), ("w2", "ffn_down_shexp", args.moe_inter_dim)):
            info = t(f"{b}.{leaf}")
            yield from fused(f"{dst}.ffn.shared_experts.{proj}", [info], [matrix(info)], rows)
        if layer in args.engram_layer_ids:
            e = f"{dst}.engram"
            newer = f"{b}.engram_kv.weight" in idx  # newer GGUFs: engram_kv, and engram_gate = q_weight * k_weight
            info = t(f"{b}.engram_kv" if newer else f"{b}.engram_wkv")
            yield from fused(f"{e}.wkv", [info], [matrix(info)], args.dim * (args.hc_mult + 1))
            if newer:
                gate = _float(t(f"{b}.engram_gate"))
                yield f"{e}.q_weight", gate
                yield f"{e}.k_weight", torch.ones_like(gate)  # the two are only ever used as a product
            else:
                yield f"{e}.q_weight", _float(t(f"{b}.engram_q"))
                yield f"{e}.k_weight", _float(t(f"{b}.engram_k"))


__all__ = ["iter_gguf_weights", "parse_gguf_config", "to_gguf"]
