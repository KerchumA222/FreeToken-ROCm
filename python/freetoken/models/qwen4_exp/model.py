"""Qwen3.8-Flash-Next decoder stack (text-only).

The residual state is ``R [T, hc_count*hidden]`` end to end: the embedding is repeated over the
``hc_count`` streams, every layer mixes them down to one ``[T, hidden]`` block input and injects
its output back, and the top-level mixer collapses them once before ``lm_head``. There is no
input/post layernorm and no final ``model.norm`` -- the hyper-connection norms are the only ones.

Layer contract: ``forward(R [T, hc*hidden], batch, pending) -> (R, (y, s))``. Each combine is
left to the next mix, which applies it with its own norm (``layer.combine`` applies the last one)::

    R  = R + ple(R, batch)                 # zero-based layer 1 only, after the pending combine
    R, x, s = attn_hc.mix(R, pending);  y = (GDN | QSA)(x)
    R, x, s = mlp_hc.mix(R, (y, s));    y = MoE(x)
    return R, (y, s)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import get_parallel
from freetoken.layers import BaseOP, OPList, ParallelLMHead, VocabParallelEmbedding
from freetoken.models.blocks import BaseLLMModel
from freetoken.utils import nvtx_annotate

from .attention import Qwen4ExpAttention
from .config import PLE_NGRAM_STATE
from .hc import GatedResidual, tail_wanted
from .moe import Qwen4ExpMoE
from .ple import PLELayer
from freetoken.models.blocks import embed_input_ids
from freetoken.models.qwen3_vl.vision import Qwen3VLVisionModel, QwenVLVisionMixin

if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.models.blocks import FeatureSink
    from freetoken.models.config import ModelConfig


def build_linear_mixer(config: ModelConfig, layer_id: int, prefix: str) -> BaseOP:
    """GDN mixer of a linear_attention layer (Qwen3.5's GDN with a configurable output gate)."""
    from freetoken.layers.linear_attn import GatedDeltaNet

    g = config.linear_attention_group()
    return GatedDeltaNet(
        hidden_size=config.hidden_size,
        num_k_heads=g.num_key_heads,
        num_v_heads=g.num_value_heads,
        head_k_dim=g.key_head_dim,
        head_v_dim=g.value_head_dim,
        conv_kernel_size=g.conv_kernel_dim,
        rms_norm_eps=config.rms_norm_eps,
        layer_id=layer_id,
        output_gate=g.output_gate,
        quant_config=config.quant,
        prefix=prefix,
        out_heads_tiled=config.qwen4_args.gdn_out_heads_tiled,
    )


class Qwen4ExpDecoderLayer(BaseOP):
    """One decoder layer over the hyper-connection streams (see the module docstring for the flow)."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = "") -> None:
        self._layer_id = layer_id
        self._tp = get_parallel().tp
        self._is_linear = config.is_linear_layer(layer_id)
        if self._is_linear:
            self.linear_attn = build_linear_mixer(config, layer_id, f"{prefix}.linear_attn")
        else:
            self.self_attn = Qwen4ExpAttention(config, layer_id, prefix=f"{prefix}.self_attn")
        self.mlp = Qwen4ExpMoE(config, layer_id, prefix=f"{prefix}.mlp")
        self.attn_hyper_connection = GatedResidual(config, prefix=f"{prefix}.attn_hyper_connection")
        self.mlp_hyper_connection = GatedResidual(config, prefix=f"{prefix}.mlp_hyper_connection")
        self.ple = (
            PLELayer(config, layer_id, prefix=f"{prefix}.ple") if layer_id in config.qwen4_args.ple_layer_ids else None
        )

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        hidden: torch.Tensor,
        batch: Batch,
        features: FeatureSink | None = None,
        pending: Tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        cache_layer_id: int | None = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Return the residual and this layer's MoE ``(y, s)`` combine, which the next mix applies; ``pending`` is the one of the layer before.

        ``features`` takes this layer's attention mix as the tap of the layer before. ``cache_layer_id`` is the GDN state / KV
        layer of a looped pass (:class:`~.config.LoopPlan`); the MoE always runs as its own layer, so every pass shares its
        expert slots.
        """
        if self.ple is not None:
            if pending is not None:
                hidden = self.attn_hyper_connection.combine(hidden, *pending)
                pending = None
            hidden = hidden + self.ple.forward(hidden, batch)
        hidden, block_input, inject = self.attn_hyper_connection.mix(hidden, pending)
        if features is not None:
            features.layer_output(self._layer_id - 1, block_input)
        if cache_layer_id is None:
            block_output = (
                self.linear_attn.forward(block_input) if self._is_linear else self.self_attn.forward(block_input, batch)
            )
        elif self._is_linear:
            block_output = self.linear_attn.forward(block_input, cache_layer_id=cache_layer_id)
        else:
            block_output = self.self_attn.forward(block_input, batch, cache_layer_id=cache_layer_id)
        hidden, block_input, inject = self.mlp_hyper_connection.mix(hidden, (block_output, inject))
        if self._tp.size > 1:
            output = self.mlp.forward(block_input)
        else:
            # at decode sizes the next boundary's generated kernel can also sum the routed experts (MoeTail)
            output = self.mlp.forward_parts(block_input, lazy=not batch.is_prefill and tail_wanted(hidden))
        return hidden, (output, inject)

    def combine(self, hidden: torch.Tensor, pending: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Apply the MoE combine that ``forward`` returns."""
        return self.mlp_hyper_connection.combine(hidden, *pending)


class Qwen4ExpModel(BaseOP):
    def __init__(self, config: ModelConfig, *, prefix: str = "model") -> None:
        self.hc_count = config.qwen4_args.hc_count
        self.tap_via_attn_mix = config.qwen4_args.dflash_tap_via_attn_mix
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            quant_config=config.quant,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = OPList(
            [
                Qwen4ExpDecoderLayer(config, layer_id, prefix=f"{prefix}.layers.{layer_id}")
                for layer_id in range(config.num_layers)
            ]
        )
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False, prefix=f"{prefix}.hyper_connection_mixer")
        # plain tuple (not an OP child), so it never shows up in the state dict
        self._ple = tuple(layer.ple for layer in self.layers.op_list if layer.ple is not None)
        self._loop_plan = config.qwen4_args.loop
        # the --loop-adapter module, attached by load_host_tables
        self._loop_adapter = None

    @property
    def ple_layers(self) -> List[PLELayer]:
        """The PLE layers in decoder order -- the seam the loader attaches table backends to."""
        return list(self._ple)

    def forward(self, input_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
        wide, mixed = self.mix_out(*self.forward_wide_pending(input_ids, batch))
        if (features := getattr(batch, "features", None)) is not None:
            features.final_hidden(wide)  # a draft reads the residual streams before the final mix
        return mixed

    def forward_wide(self, input_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
        """The residual streams ``R [T, hc_count*hidden]`` after the last layer, before the top-level mixer."""
        return self.forward_wide_pending(input_ids, batch, defer_last=False)[0]

    def mix_out(
        self, hidden: torch.Tensor, pending: Tuple[torch.Tensor, torch.Tensor] | None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(R, x)``: the final wide residual (the last combine applied) and the top-level mixer's output."""
        hidden, x, _ = self.hyper_connection_mixer.mix(hidden, pending)
        return hidden, x

    def forward_wide_pending(
        self, input_ids: torch.Tensor, batch: Batch, *, defer_last: bool = True
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor] | None]:
        """``(R, pending)``: the residual after the last layer, with that layer's MLP combine still pending when deferred
        (:meth:`mix_out` applies it together with the top-level mixer)."""
        hidden = embed_input_ids(self.embed_tokens, input_ids, batch)
        hidden = hidden.repeat(1, self.hc_count)
        meta = None
        if self._ple:
            from .ple import build_ple_metadata, commit_ngram_context

            meta = build_ple_metadata(batch, self._ple[0].args, input_ids.device)
            for ple in self._ple:  # gather the pinned-host PLE rows while the early layers run
                ple.start_prefetch(batch, meta)
        features = getattr(batch, "features", None)
        wanted = features.wanted_layers if features is not None else ()
        layers = self.layers.op_list
        if self.tap_via_attn_mix:
            assert len(layers) - 1 not in wanted, "the last layer has no next layer to tap"
        pending = None
        passes = getattr(batch, "loop_passes", 1)
        if passes > 1:
            assert self._loop_adapter is not None and not wanted, "a looped forward needs the adapter and no feature drafter"
            hidden, pending = self._forward_looped(hidden, batch, passes)
        else:
            for i, layer in enumerate(layers):
                if self.tap_via_attn_mix:
                    hidden, pending = layer.forward(hidden, batch, features if i - 1 in wanted else None, pending)
                    continue
                hidden, pending = layer.forward(hidden, batch, None, pending)
                if i in wanted:
                    hidden, pending = layer.combine(hidden, pending), None
                    features.layer_output(i, hidden, num_streams=self.hc_count)
        if meta is not None and getattr(meta, "is_verify", False):
            # the commit rolls the context by the accepted rows only
            get_global_ctx().linear_state_pool.verify_handler(PLE_NGRAM_STATE).stash(meta)
        elif meta is not None:
            # single writer: the layers only read the context, so a second PLE layer's
            # prefetch sees the un-rolled window
            commit_ngram_context(meta, getattr(batch, "fla_metadata", None))
        if pending is not None and not defer_last:
            hidden, pending = layers[-1].combine(hidden, pending), None
        return hidden, pending

    def _run_span(self, hidden: torch.Tensor, batch: Batch, lids: range, p: int) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor] | None]:
        """Layers ``lids`` on pass ``p``'s caches, from a materialized residual; returns ``(R, pending)`` with the span's last
        combine pending."""
        layers = self.layers.op_list
        pending = None
        for lid in lids:
            cache_id = None if p == 0 else self._loop_plan.cache_id(p, lid)
            hidden, pending = layers[lid].forward(hidden, batch, None, pending, cache_layer_id=cache_id)
        return hidden, pending

    def _span(self, hidden: torch.Tensor, batch: Batch, lids: range, p: int) -> torch.Tensor:
        """:meth:`_run_span` with its last combine applied."""
        hidden, pending = self._run_span(hidden, batch, lids, p)
        return hidden if pending is None else self.layers.op_list[lids[-1]].combine(hidden, pending)

    def _forward_looped(
        self, hidden: torch.Tensor, batch: Batch, passes: int
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor] | None]:
        """Prelude once, the core ``passes`` times through the adapter's entry and mixers, the coda once on each row's last
        core exit. A row of ``batch.loop_rows`` (its own pass count, None = every row runs ``passes``) takes the gates of its
        own count and the exit of its own last pass; passes past its count run but nothing reads them. A CUDA graph always
        passes ``loop_rows`` (its static buffer), so the selection is captured as data and a replay may mix counts."""
        plan, adapter = self._loop_plan, self._loop_adapter
        rows = getattr(batch, "loop_rows", None)
        cs, ce = plan.core_start, plan.core_end
        hidden = self._span(hidden, batch, range(cs), 0)
        anchor = hidden
        hidden = self._span(hidden, batch, range(cs, ce), 0)
        exits = [hidden]
        for p in range(1, passes):
            s_prev = exits[-1]
            h = _per_row(lambda t: _row_chunks(lambda a, s: adapter.entry(t, p, a, s), anchor, s_prev), passes, p, rows)
            start = cs
            for m in plan.mixer_layers:
                if m > start:
                    h = self._span(h, batch, range(start, m), p)
                h = _per_row(lambda t: _row_chunks(lambda x, s: adapter.mixer(t, p, m, x, s), h, s_prev), passes, p, rows)
                start = m
            h = self._span(h, batch, range(start, ce), p)
            exits.append(h)

        def coda_input(t: int) -> torch.Tensor:
            if t == 1:
                return exits[0]
            return _row_chunks(lambda last, first, pen: adapter.loop_cd(t, last, first, pen), exits[t - 1], exits[0], exits[t - 2])

        coda_in = _per_row(coda_input, passes, 0, rows)
        return self._run_span(coda_in, batch, range(ce, len(self.layers.op_list)), 0)


# rows per adapter call in a prefill: its fp32 temporaries take ~300 KiB per row
_ADAPTER_ROWS = 1024


def _row_chunks(fn, *tensors: torch.Tensor) -> torch.Tensor:
    """``fn`` over row slices of at most ``_ADAPTER_ROWS`` rows (the adapter is row-wise)."""
    n = tensors[0].shape[0]
    if n <= _ADAPTER_ROWS:
        return fn(*tensors)
    return torch.cat([fn(*(t[i : i + _ADAPTER_ROWS] for t in tensors)) for i in range(0, n, _ADAPTER_ROWS)])


def _per_row(fn, passes: int, p: int, rows: torch.Tensor | None) -> torch.Tensor:
    """``fn(passes)``, with each row whose pass count is ``t`` in ``p+1..passes-1`` taking ``fn(t)`` instead (rows at or below
    ``p`` passes are done; they keep the ``passes`` value)."""
    out = fn(passes)
    if rows is not None:
        for t in range(p + 1, passes):
            out = torch.where((rows == t).unsqueeze(-1), fn(t), out)
    return out


class Qwen4ExpForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self.model = Qwen4ExpModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
            quant_config=config.quant,
            prefix="lm_head",
        )
        super().__init__()

    def load_host_tables(self, engine_config) -> int:
        """Attach the PLE n-gram table (pinned checkpoint bank, or zeros for dummy weights) and the --loop-adapter; returns the pinned host bytes the engine reserves from its pin budget."""
        if self.model._loop_plan is not None:
            from .loop_adapter import load_loop_adapter

            # before the expert cache is sized, so the engine counts it with the weights
            self.model._loop_adapter = load_loop_adapter(
                engine_config.loop_adapter,
                max_passes=self.model._loop_plan.max_passes,
                device=torch.device("cuda", torch.cuda.current_device()),
                dtype=engine_config.dtype,
            )
        ple_layers = self.model.ple_layers
        if not ple_layers:
            return 0
        from .ple import PinnedUVATable, ZeroTable, derive_ngram_hash_constants

        if getattr(engine_config, "use_dummy_weight", False):
            # Dummy fill leaves the int64 hash buffers garbage (a zero vocab size divides by
            # zero in the hash), so re-derive the real constants and read a zero table.
            for ple in ple_layers:
                args = ple.args
                mult, sizes, offsets = derive_ngram_hash_constants(
                    vocab_size=self._config.vocab_size,
                    ngram_size=args.ngram_size,
                    num_ngram_heads=args.num_ngram_heads,
                    ngram_vocab_size_base=args.ngram_vocab_size_base,
                    ple_layer_index=ple.ple_index,
                )
                emb = ple.ple_embedding
                emb.layer_multipliers.copy_(torch.tensor(mult, dtype=torch.int64))
                emb.ngram_heads_vocab_sizes.copy_(torch.tensor(sizes, dtype=torch.int64))
                emb.ngram_heads_offsets.copy_(torch.tensor(offsets, dtype=torch.int64))
                emb.attach_table(ZeroTable(offsets[-1] + sizes[-1], args.ngram_head_dim))
            return 0

        if engine_config.ple_backend == "disk":
            from .ple_disk import DiskRowTable, resolve_row_source

            # one WAIT node per captured graph: the flag protocol supports a single consume
            assert len(ple_layers) == 1, "disk PLE backend expects exactly one PLE layer"
            emb, args = ple_layers[0].ple_embedding, ple_layers[0].args
            # hash with the state-dict-loaded constants, the same source the pinned path reads
            constants = {
                "num_ngram_heads": args.num_ngram_heads,
                "layer_multipliers": emb.layer_multipliers.tolist(),
                "per_head_vocab_sizes": emb.ngram_heads_vocab_sizes.tolist(),
                "per_head_offsets": emb.ngram_heads_offsets.tolist(),
                "eos_token_id": args.ngram_boundary_token_id,
                "image_token_id": args.image_token_id,
            }
            rows = engine_config.decode_rows_per_req
            disk_table = DiskRowTable(
                resolve_row_source(engine_config.model_path),
                constants,
                # verify graphs stop at max_running_req requests, decode graphs at cuda_graph_max_bs
                max_graph_rows=engine_config.max_running_req * rows if rows > 1 else max(256, engine_config.cuda_graph_max_bs or 0),
                # an eager decode or verify step stages max_running_req * rows tokens, which can exceed a prefill chunk
                max_eager_tokens=max(engine_config.max_extend_tokens, engine_config.max_running_req * rows),
            )
            self._ple_table = disk_table
            for ple in ple_layers:
                ple.ple_embedding.attach_table(disk_table)
            # engine enters this around every dispatch; the graph itself never waits on the disk
            self.forward_host_ctx = disk_table.forward_host_ctx
            return 0

        from .weight import load_ple_table

        table = load_ple_table(engine_config.model_path, self._config.qwen4_args)
        self._ple_table = table  # owns the pinned HostBank; keep it alive
        for ple in ple_layers:
            ple.ple_embedding.attach_table(
                PinnedUVATable(table.bank.tensor, float(table.weight_scale))
            )
        return table.bank.nbytes

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        wide, mixed = self.model.mix_out(*self.model.forward_wide_pending(batch.input_ids, batch))
        if (features := getattr(batch, "features", None)) is not None:
            # a draft reads the residual streams before the final mix
            features.final_hidden(wide)
        logits = self.lm_head.forward(mixed, export_hidden=False)
        if getattr(batch, "capture_hidden", False):
            # the in-tree MTP draft head reads the wide residual, not the mixed LM-head input the head captured
            batch.hidden_states = wide
        return logits


class Qwen4ExpForConditionalGeneration(QwenVLVisionMixin, Qwen4ExpForCausalLM):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        if config.is_multimodal:
            assert not config.vision_config.deepstack_visual_indexes, "Qwen3.8 consumes no DeepStack features"
            self.visual = Qwen3VLVisionModel(config.vision_config, quant_config=config.quant, prefix="visual")


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpModel",
    "build_linear_mixer",
]
