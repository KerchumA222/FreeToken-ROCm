"""DeepSeek-V4.1-Flash model (engine-native port of ``inference/model.py``).

    embed -> hc_mult residual streams -> [Engram at 1, 14] -> 40 blocks (single-pass mHC around
    DSV41 attention and MoE) -> collapse with the last block's pre gates -> norm -> head

Single-pass mHC (``layers/mhc.py``): each sublayer boundary applies the PREVIOUS sublayer's post /
comb to the streams, predicts this sublayer's (pre, post, comb) from the updated streams, and mixes
the sublayer input with the pre gates the previous sublayer predicted. The chain state
``(y, residual, post, comb, pre)`` threads through the layer loop; layer 0's attention starts it
with a one-hot pre on stream 0 and no pending post.

Causal Encoder-Decoder: the decoder's kv source (layer 20) compresses ITS INPUT -- the final encoder
hidden state -- into the global KV every decoder layer reads. Under Decoder SWA Bounded Replay the
decoder layers run on each request's last ``window_size`` prompt tokens only (their sliding window
truncated at the start of that window, see the backend; a prefix hit stops before it, so those tokens
are always prefilled); layer 20 still publishes global KV for every prompt token.
``--swa-decoder-replay exact`` runs the decoder on every token (the reference numerics).

KV addressing is the attention backend's; pool buffers are read off the live pool per access, so a
runtime cache rebuild needs no unbind. Decode is batched and CUDA-graph safe (the DSV4 precedent).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, NamedTuple

import os

import torch
from freetoken.attention.dsv41_sparse import DSV41AttnMetadata, PrefillSegment
from freetoken.core import get_global_ctx
from freetoken.layers import BaseOP, OPList, ParallelLMHead, RMSNorm, VocabParallelEmbedding
from freetoken.layers.mhc import mhc_fused_post_pre_single_pass, mhc_mix_input, mhc_post
from freetoken.models.blocks import BaseLLMModel, embed_input_ids

from .args import DeepseekV41Args
from .attention import DSV41Attention, DecodeStepContext
from .engram import EngramLayer
from .moe import MoE

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

_NORM_Q8 = os.environ.get("FT_FUSE_NORM_Q8", "0") == "1"  # FT_FUSE_NORM_Q8=1: the norm also emits the q8_1 blocks the next GEMVs quantize for
_NORM_OUT = os.environ.get("FT_FUSE_NORM_CAST", "0") == "1"  # FT_FUSE_NORM_CAST=1: the sublayer norms write the weight dtype themselves
_GENERATED_NORM = os.environ.get("FT_DSV41_GENERATED_NORM", "0") == "1"
# FT_FUSE_BARRIER=1: sublayer boundary + norm (+ router) run as one persistent kernel with grid barriers (needs FT_FUSE_NORM_CAST=1 and FT_FUSE_ROUTER_BIAS=1)
_BARRIER = os.environ.get("FT_FUSE_BARRIER", "0") == "1"
POST_MULT = 2.0  # post gates are 2 * sigmoid (reference hc_split_sinkhorn)


class Streams(NamedTuple):
    """The single-pass mHC chain state between sublayers: the last sublayer output ``y`` with its
    not-yet-applied ``post`` / ``comb``, the residual streams ``[T, hc, dim]`` they apply to, and
    the ``pre`` gates ``[T, hc]`` the next sublayer mixes its input with."""

    y: torch.Tensor | None
    residual: torch.Tensor
    post: torch.Tensor | None
    comb: torch.Tensor | None
    pre: torch.Tensor

    def materialize(self) -> torch.Tensor:
        """The streams with the pending post applied."""
        if self.post is None:
            return self.residual
        return mhc_post(self.y, self.residual, self.post, self.comb)


def _norm_to(norm: RMSNorm, x: torch.Tensor) -> torch.Tensor:
    """``norm(x)`` in the norm weight's dtype: the kernel writes it directly instead of a cast launch after it (the mHC mix is fp32)."""
    if x.dtype == norm.weight.dtype or x.ndim != 2 or not x.is_cuda or not _NORM_OUT:
        return norm.forward(x).to(norm.weight.dtype)
    if _GENERATED_NORM and x.stride(1) == 1 and norm.weight.is_contiguous():
        from freetoken.fusion import glue

        packed = _NORM_Q8 and x.shape[0] == 1 and x.shape[1] % 32 == 0
        kernel = glue.norm_outputs_kernel(x.shape[1], float(norm.eps), x.dtype, norm.weight.dtype, packed)
        choice = None if kernel is None else glue._select(kernel, x.shape[0], [glue.KernelConfig()])
        if choice is not None:
            out = choice[0]({"x": x, "w": norm.weight}, choice[1])
            y = out["y"]
            if packed:
                y._ft_q8 = out["xq"]
            return y
    if _NORM_Q8 and x.shape[0] == 1 and x.is_contiguous() and norm.weight.dtype == torch.float16 and x.shape[1] % 32 == 0:
        from freetoken.kernel.triton.norm_q8 import rmsnorm_q8_1

        y, xq = rmsnorm_q8_1(x, norm.weight, norm.eps, norm.weight.dtype)
        y._ft_q8 = xq  # picked up by layers.quantization.linear.gguf.apply_shared in place of its own quantize launch
        return y
    return norm.rmsnorm(x, norm.weight, norm.eps, out=torch.empty(x.shape, dtype=norm.weight.dtype, device=x.device))


class Block(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        args: DeepseekV41Args = config.dsv41_args
        self.layer_id = layer_id
        self.role = args.roles[layer_id]
        self.norm_eps = args.norm_eps
        self.hc_eps = args.hc_eps
        self.sinkhorn = args.hc_sinkhorn_iters
        hc, dim = args.hc_mult, args.dim
        mix = (2 + hc) * hc
        self.attn = DSV41Attention(args, self.role, quant_config=config.quant, prefix=f"{prefix}.attn")
        self.ffn = MoE(config, layer_id, prefix=f"{prefix}.ffn")
        self.attn_norm = RMSNorm(dim, args.norm_eps)
        self.ffn_norm = RMSNorm(dim, args.norm_eps)
        self.engram = EngramLayer(args, layer_id, quant_config=config.quant, prefix=f"{prefix}.engram") if layer_id in args.engram_layer_ids else None
        self.hc_attn_fn = torch.empty(mix, hc * dim, dtype=torch.float32)
        self.hc_ffn_fn = torch.empty(mix, hc * dim, dtype=torch.float32)
        self.hc_attn_base = torch.empty(mix, dtype=torch.float32)
        self.hc_ffn_base = torch.empty(mix, dtype=torch.float32)
        self.hc_attn_scale = torch.empty(3, dtype=torch.float32)
        self.hc_ffn_scale = torch.empty(3, dtype=torch.float32)

    def _boundary(self, s: Streams, fn, scale, base):
        residual, post, comb, pre_next, x = mhc_fused_post_pre_single_pass(
            s.y if s.y is not None else s.residual[:, 0], s.residual, s.post, s.comb, s.pre, fn, scale, base,
            self.norm_eps, self.hc_eps, POST_MULT, self.sinkhorn,
        )
        return residual, post, comb, pre_next, x

    def _barrier_ok(self, s: Streams, norm, image_mask) -> bool:
        """Whether the boundary, norm (and router) may run as one recorded barrier chain: one decode row, no image routing, a norm that writes
        its output dtype itself, so nothing inside the recorded block is a torch compute op."""
        return (_BARRIER and _NORM_OUT and image_mask is None and s.residual.shape[0] == 1 and s.residual.is_cuda
                and norm.weight.dtype != s.residual.dtype and norm.rmsnorm.__module__ == "freetoken.kernel.triton.norm")

    def _boundary_norm_fused(self, s: Streams, fn, scale, base, norm, *, route: bool):
        """``_boundary`` + the sublayer norm (+ the router GEMV and expert selection when ``route``) as one barrier kernel."""
        from freetoken.kernel.triton import barrier_fusion

        gate = None
        with barrier_fusion.record() as chain:
            residual, post, comb, pre_next, x = self._boundary(s, fn, scale, base)
            x = _norm_to(norm, x)
            if route:
                gate = self.ffn.gate.forward(x, experts=self.ffn.experts)
        chain.launch()
        return residual, post, comb, pre_next, x, gate

    def attn_input(self, s: Streams, *, image_mask: torch.Tensor | None = None):
        """Apply the pending post, predict the attention gates, mix and norm the attention input.
        Returns ``(residual, post, comb, pre_next, x)``."""
        if self.engram is None and self._barrier_ok(s, self.attn_norm, image_mask):
            return self._boundary_norm_fused(s, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.attn_norm, route=False)[:5]
        if self.engram is not None:
            materialized = s.materialize()
            updated = self.engram.forward(materialized.to(self.attn_norm.weight.dtype), image_mask=image_mask)
            s = Streams(None, updated.to(materialized.dtype), None, None, s.pre)
        residual, post, comb, pre_next, x = self._boundary(s, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        return residual, post, comb, pre_next, _norm_to(self.attn_norm, x)

    def ffn_step(self, y: torch.Tensor, residual, post, comb, pre, *, image_mask: torch.Tensor | None = None) -> Streams:
        """The FFN sublayer after the attention output ``y``: boundary, norm, MoE; returns the chain state."""
        s = Streams(y, residual, post, comb, pre)
        if self._barrier_ok(s, self.ffn_norm, image_mask) and self.ffn.gate.recordable(1, self.ffn.experts):
            residual, post, comb, pre_next, x, gate = self._boundary_norm_fused(
                s, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.ffn_norm, route=True,
            )
            return Streams(self.ffn.forward(x, image_mask=image_mask, routed=gate), residual, post, comb, pre_next)
        residual, post, comb, pre_next, x = self._boundary(s, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = _norm_to(self.ffn_norm, x)
        return Streams(self.ffn.forward(x, image_mask=image_mask), residual, post, comb, pre_next)

    def forward_prefill(self, s: Streams, segments: List[PrefillSegment], positions: torch.Tensor, image_mask: torch.Tensor | None = None) -> Streams:
        residual, post, comb, pre_next, x = self.attn_input(s, image_mask=image_mask)
        if self.attn.compressor is not None:
            self.attn.publish_prefill(x, segments)
        y = self.attn.forward_prefill(x, segments, positions)
        return self.ffn_step(y, residual, post, comb, pre_next, image_mask=image_mask)

    def forward_prefill_narrowed(
        self, s: Streams, segments: List[PrefillSegment], rows: torch.Tensor, query_segments: List[PrefillSegment],
        query_positions: torch.Tensor, image_mask: torch.Tensor | None = None, query_image_mask: torch.Tensor | None = None,
    ) -> Streams | None:
        """``forward_prefill`` with a row cut after the global KV is published: the attention input and
        ``publish_prefill`` cover every token of ``segments``, the attention and the FFN only ``rows``
        (tiled by ``query_segments``) -- the CED decoder's kv source under bounded replay. None when no
        query segment is left (every chunk in the batch ends before its prompt's last window)."""
        residual, post, comb, pre_next, x = self.attn_input(s, image_mask=image_mask)
        if self.attn.compressor is not None:
            self.attn.publish_prefill(x, segments)
        if not query_segments:
            return None
        y = self.attn.forward_prefill(x[rows], query_segments, query_positions)
        return self.ffn_step(y, residual[rows], post[rows], comb[rows], pre_next[rows], image_mask=query_image_mask)

    def forward_decode(self, s: Streams, pos: torch.Tensor, rows: torch.Tensor, dctx, cmp_stage_cap: int) -> Streams:
        residual, post, comb, pre_next, x = self.attn_input(s)
        y = self.attn.forward_decode(x, pos, rows, dctx, cmp_stage_cap)
        return self.ffn_step(y, residual, post, comb, pre_next)


class Transformer(BaseOP):
    def __init__(self, config: ModelConfig, *, prefix: str = "model"):
        args: DeepseekV41Args = config.dsv41_args
        self.args = args
        self.embed = VocabParallelEmbedding(num_embeddings=args.vocab_size, embedding_dim=args.dim, quant_config=config.quant, prefix=f"{prefix}.embed")
        self.layers = OPList([Block(config, i, prefix=f"{prefix}.layers.{i}") for i in range(args.n_layers)])
        self.norm = RMSNorm(args.dim, args.norm_eps)
        # BF16 checkpoints can exceed FP16's dynamic range in the mHC residual stream.
        self.residual_dtype = torch.float32 if self.norm.weight.dtype == torch.float16 else self.norm.weight.dtype

    def bind(self, device: torch.device) -> None:
        if _BARRIER:
            from freetoken.kernel.triton import barrier_fusion

            barrier_fusion.prepare(device)  # the barrier counters must exist before a graph is captured
        tables: dict = {}  # one RoPE table per distinct parameter set, shared by the layers using it
        for block in self.layers.op_list:
            block.attn.bind(device, tables)

    def _entry(self, input_ids: torch.Tensor) -> Streams:
        h = embed_input_ids(self.embed, input_ids, get_global_ctx().batch)
        residual = h.to(self.residual_dtype).unsqueeze(1).expand(-1, self.args.hc_mult, -1).contiguous()
        pre = torch.zeros(h.shape[0], self.args.hc_mult, dtype=torch.float32, device=h.device)
        pre[:, 0] = 1.0
        return Streams(None, residual, None, None, pre)

    def _exit(self, s: Streams) -> torch.Tensor:
        x = mhc_mix_input(s.materialize(), s.pre)
        return self.norm.forward(x).to(self.norm.weight.dtype)

    def prefill(self, input_ids: torch.Tensor, positions: torch.Tensor, md: DSV41AttnMetadata) -> torch.Tensor:
        """Ragged prefill over the flat new-token stream; returns the hidden states the head reads (the
        decoder stream under bounded replay, where ``md.last_indices`` also point, plus the placeholder
        row ``md.decoder_pad`` asks for)."""
        s = self._entry(input_ids)
        dtype = self.norm.weight.dtype
        image_mask = input_ids >= self.args.vocab_size if get_global_ctx().batch.mm_embeds is not None else None
        segments, dec_segments, rows = md.segments, md.decoder_segments, md.decoder_rows
        batch = get_global_ctx().batch
        tap_layers = set(batch.dflash_layer_ids) if batch.capture_hidden_taps else set()
        taps = []
        if tap_layers or batch.dfly_layers:
            if rows is None:
                batch.hidden_tap_source_rows = tuple(range(input_ids.numel()))
            else:
                source = {segment.table_idx: segment for segment in segments}
                batch.hidden_tap_source_rows = tuple(
                    i
                    for segment in dec_segments
                    for i in range(
                        source[segment.table_idx].offset + segment.start_pos - source[segment.table_idx].start_pos,
                        source[segment.table_idx].offset + segment.end - source[segment.table_idx].start_pos,
                    )
                )
        decoder_start = self.args.decoder_start_layer
        if rows is not None:
            dec_positions = positions[rows]
            dec_image_mask = None if image_mask is None else image_mask[rows]
        for block in self.layers.op_list:
            if block.layer_id in tap_layers:
                taps.append(s.materialize().mean(dim=1))
            if rows is None or block.layer_id < decoder_start:
                s = block.forward_prefill(s, segments, positions, image_mask)
            elif block.layer_id == decoder_start:
                s = block.forward_prefill_narrowed(s, segments, rows, dec_segments, dec_positions, image_mask, dec_image_mask)
                if s is None:
                    break
            else:
                s = block.forward_prefill(s, dec_segments, dec_positions, dec_image_mask)
        if tap_layers:
            batch.hidden_taps = torch.stack(taps) if taps else torch.empty(
                len(tap_layers), 0, self.args.dim, dtype=self.residual_dtype, device=input_ids.device
            )
        pad = [torch.zeros(1, self.args.dim, dtype=dtype, device=input_ids.device)] if md.decoder_pad else []
        if s is None:
            return pad[0]
        out = self._exit(s)
        if batch.dfly_layers:
            from freetoken.speculative.dfly2 import DFlyTaps

            source = torch.tensor(batch.hidden_tap_source_rows, dtype=torch.int64, device=input_ids.device)
            batch.hidden_taps = DFlyTaps.build(out, input_ids.index_select(0, source), batch.dfly_topk, 1)
        return torch.cat([out] + pad)

    def decode(self, input_ids: torch.Tensor, pos: torch.Tensor, md: DSV41AttnMetadata, cmp_stage_cap: int) -> torch.Tensor:
        B = input_ids.shape[0]
        rows = torch.arange(B, device=input_ids.device)
        s = self._entry(input_ids)
        batch = get_global_ctx().batch
        tap_layers = set(batch.dflash_layer_ids) if batch.capture_hidden_taps else set()
        taps = []
        # the layer-invariant step context, resolved once (a capture records it once): ring slots and
        # window candidates of the shared pool -- and of the private rings when bounded replay keeps
        # the decoder's window KV per request -- plus each RoPE table at the step's positions
        dctx = DecodeStepContext.build([b.attn for b in self.layers.op_list], md, pos, rows, self.args.window_size, self.args.index_topk)
        for block in self.layers.op_list:
            if block.layer_id in tap_layers:
                taps.append(s.materialize().mean(dim=1))
            s = block.forward_decode(s, pos, rows, dctx, cmp_stage_cap)
        if tap_layers:
            batch.hidden_tap_source_rows = tuple(range(B))
            batch.hidden_taps = torch.stack(taps)
        out = self._exit(s)
        if batch.dfly_layers:
            from freetoken.speculative.dfly2 import DFlyTaps

            spec = batch.spec
            steps = spec.k + 1 if spec is not None and B == (spec.k + 1) * spec.num_reqs else 1
            batch.hidden_taps = DFlyTaps.build(out, input_ids.view(-1)[:B], batch.dfly_topk, steps)
            batch.hidden_tap_source_rows = tuple(range(B))
        return out


class DeepseekV41ForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self._config = config
        self._args: DeepseekV41Args = config.dsv41_args
        self.model = Transformer(config)
        self.head = ParallelLMHead(num_embeddings=self._args.vocab_size, embedding_dim=self._args.dim, quant_config=config.quant, prefix="head")
        self._bound = False
        if config.is_multimodal:
            from .vision import DeepseekV41Vision

            self.visual = DeepseekV41Vision(config.vision_config, config.hidden_size,
                                           num_layers=self._args.n_layers, num_experts=self._args.n_routed_experts)

    def encode(self, item):
        return self.visual.forward(item)

    def place_encoder_weights(self, mode: str) -> None:
        self.visual.place_weights(mode)

    def _ensure_bound(self) -> None:
        if not self._bound:
            self.model.bind(get_global_ctx().kv_cache.device)
            if self._config.is_multimodal:
                for i, block in enumerate(self.model.layers.op_list):
                    block.ffn.gate._bias_vl = self.visual.routing_bias[i]
            self._bound = True

    def mark_for_rebind(self) -> None:
        """A runtime pool rebuild changes nothing the model caches (rope tables are pool-independent),
        but the engine asks; re-bind is cheap and keeps the contract with the DSV4 sibling."""
        self._bound = False

    def engram_layers(self) -> List[EngramLayer]:
        return [b.engram for b in self.model.layers.op_list if b.engram is not None]

    def load_host_tables(self, engine_config) -> int:
        """Attach the Engram tables (streamed from the checkpoint shards; zeros for dummy weights)
        and take over ``forward_host_ctx`` so every dispatch stages its rows. Returns the pinned
        host bytes the engine reserves from its pin budget."""
        import os

        layers = self.engram_layers()
        if not layers:
            return 0
        device = torch.device("cuda", torch.cuda.current_device())
        if getattr(engine_config, "use_dummy_weight", False) or os.getenv("FT_DSV41_ENGRAM_ZERO") == "1":
            from .engram import ZeroEngramTable

            for layer in layers:
                layer.attach_table(ZeroEngramTable(layer.width, device))
            return 0
        from freetoken.models.gguf.reader import gguf_config_source

        from .engram_table import EngramDiskTable, EngramHost, engram_row_source

        if (gguf_src := gguf_config_source(engine_config.model_path)) is not None:
            from freetoken.models.gguf.reader import load_gguf_metadata

            from .gguf import gguf_engram_tables, legacy_engram

            md = load_gguf_metadata(gguf_src)
            if legacy_engram(md, md["general.architecture"]):
                hash = _legacy_engram_hash(gguf_src, self._args)
                sources = [engram_row_source(gguf_src, layer.layer_id) for layer in layers]
            else:
                hash, sources = gguf_engram_tables(gguf_src, self._args)
        else:
            from freetoken.utils import download_hf_weight
            from transformers import AutoTokenizer

            from .engram import EngramHash, build_compressed_token_map

            folder = download_hf_weight(engine_config.model_path)
            token_map, compressed_vocab = build_compressed_token_map(AutoTokenizer.from_pretrained(folder, trust_remote_code=True))
            hash = EngramHash(self._args, token_map, compressed_vocab)
            sources = [engram_row_source(folder, layer.layer_id) for layer in layers]
        graph_rows = max(engine_config.max_running_req, engine_config.cuda_graph_max_bs or 0, 1)
        tables = [
            EngramDiskTable(
                source, hash.n_cols, device,
                max_graph_rows=graph_rows,
                max_extend_tokens=engine_config.max_extend_tokens,
                use_io_uring=os.getenv("FREETOKEN_ENGRAM_IO_URING", "1") != "0",
            )
            for source in sources
        ]
        for layer, table in zip(layers, tables):
            layer.attach_table(table)
        self._engram_host = EngramHost(hash, tables, device, sync_mode=os.getenv("FREETOKEN_ENGRAM_SYNC", "auto"))
        self.forward_host_ctx = self._engram_host.forward_host_ctx
        return sum(t._graph_pinned.numel() + sum(b.numel() for b in t._eager_pinned) for t in tables)

    def forward(self) -> torch.Tensor:
        self._ensure_bound()
        batch = get_global_ctx().batch
        md = batch.attn_metadata
        assert isinstance(md, DSV41AttnMetadata)
        if batch.is_prefill:
            hidden = self.model.prefill(batch.input_ids, batch.positions.long(), md)
        else:
            input_ids = batch.input_ids
            B = batch.padded_size
            pos = batch.positions.long().view(-1)[:B]
            if torch.cuda.is_current_stream_capturing():
                cmp_stage_cap = md.stage_width - 1
            else:
                cmp_stage_cap = int(pos.max().item())
            hidden = self.model.decode(input_ids.view(B), pos, md, cmp_stage_cap)
        return self.head.forward(hidden)



def _legacy_engram_hash(gguf_path: str, args):
    """FreeToken-ROCm: the Engram hash of the earlier converter's GGUFs, whose constants are tensors (``engram_token_map`` ...) or
    ``ple.*`` metadata rather than llama.cpp's ``engram.token_map`` alone."""
    from freetoken.models.gguf.reader import gguf_tensor_index

    from .engram import EngramHash

    tensors = gguf_tensor_index(gguf_path)

    def int_tensor(name: str) -> torch.Tensor:
        import numpy as np

        info = tensors[name]
        dtype = {26: np.int32, 27: np.int64}[info.ggml_type]
        values = np.frombuffer(info.data(), dtype=dtype).copy()
        return torch.from_numpy(values.reshape(tuple(reversed(info.ne))))

    if "engram_token_map.weight" in tensors:
        token_map = int_tensor("engram_token_map.weight")
        multipliers, primes, offsets = (int_tensor(f"engram_{n}.weight") for n in ("multipliers", "primes", "offsets"))
    else:
        token_map, multipliers, primes, offsets = _engram_hash_metadata(gguf_path, len(args.engram_layer_ids))
    compressed_vocab = args.engram_compressed_vocab_size or int(torch.unique(token_map).numel())
    return EngramHash(args, token_map, compressed_vocab, layer_multipliers=multipliers, head_vocab_sizes=primes, head_offsets=offsets)


def _engram_hash_metadata(gguf_path: str, n_layers: int):
    """``(token_map, layer_multipliers, head_vocab_sizes, head_offsets)`` from a GGUF that stores the Engram hash tables as
    ``engram.token_map`` and ``ple.*`` metadata instead of tensors. Its ``ple.head_offsets`` run on across the Engram layers;
    each layer's ids are relative to its own table, so they are made to restart at 0 per layer like ``engram_offsets``."""
    from freetoken.third_party.gguf.gguf_reader import GGUFReader

    fields = GGUFReader(gguf_path).fields

    def value(key):
        name = next(k for k in fields if k.endswith("." + key))
        return torch.tensor(fields[name].contents(), dtype=torch.int64)

    primes = value("ple.head_vocab_sizes").view(n_layers, -1)
    offsets = value("ple.head_offsets").view(n_layers, -1)
    base = torch.cumsum(primes.sum(1), 0) - primes.sum(1)
    if bool((offsets[:, 0] == base).all()):
        offsets = offsets - base[:, None]
    return (value("engram.token_map").to(torch.int32), value("ple.layer_multipliers").view(n_layers, -1), primes, offsets)

__all__ = ["DeepseekV41ForCausalLM", "Transformer", "Block", "Streams"]
