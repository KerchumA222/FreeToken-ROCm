"""DeepSeek V4.1 DFly2 block drafter: reads the target's own KV and indexer picks instead of keeping a context.

After every target forward the DeepSeek model leaves a ``DFlyTaps`` in ``batch.hidden_taps``: per row its final
normed hidden, its input token, and, for each paired target layer, the key list that layer attended at that row
(``[window slots | compressed rows]``). A block for anchor ``a`` at position ``P`` reads the row of ``P - 1``: its
hidden feeds the MTP fusion, its token is the previous token of the correction's slot 0, and the key lists name the
target cache rows that are dequantized into the drafter's context. Nothing is kept per request.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch

from freetoken.core import get_global_ctx
from freetoken.models.deepseek_v41.dfly2 import DFly2, DFly2Config
from freetoken.speculative.dfly2_weights import DFly2Weights
from freetoken.utils import init_logger

logger = init_logger(__name__)

# FT_DFLY_TIMING=1: synchronize around each part of a block and log the means every 64 blocks
_TIMING = os.environ.get("FT_DFLY_TIMING", "0") == "1"


@dataclass
class DFlyTaps:
    """Per-row target state for the drafter; ``index_select(1, rows)`` picks rows like a ``[tap, row, dim]`` tensor."""

    hidden: torch.Tensor  # [R, dim] the target's final normed hidden
    ids: torch.Tensor  # [R] the row's input token
    topk: dict  # layer -> [R, window + topk] int32 slots
    counts: dict  # layer -> [R] live compressed columns, or None (``-1`` padded)
    steps: int = 1  # rows per request of the forward (k + 1 for a verify)

    @classmethod
    def build(cls, hidden: torch.Tensor, ids: torch.Tensor, captured: dict, steps: int) -> "DFlyTaps":
        return cls(hidden, ids, {l: t for l, (t, _) in captured.items()}, {l: c for l, (_, c) in captured.items()}, steps)

    @property
    def shape(self) -> tuple[int, int]:
        return (1, self.hidden.shape[0])

    def index_select(self, dim: int, rows: torch.Tensor) -> "DFlyTaps":
        assert dim == 1
        return DFlyTaps(
            self.hidden.index_select(0, rows), self.ids.index_select(0, rows),
            {l: t.index_select(0, rows) for l, t in self.topk.items()},
            {l: None if c is None else c.index_select(0, rows) for l, c in self.counts.items()},
            self.steps,
        )


class DFly2Drafter:
    needs_taps = True  # drafts from the target's captured hidden state and key lists
    def __init__(self, config, target_model, *, device: torch.device):
        if config.model_spec.model_cls != "DeepseekV41ForCausalLM":
            raise ValueError("DFly2 requires a DeepSeek V4.1 target")
        if config.speculative_draft_device == "cpu":
            raise NotImplementedError("DFly2 drafts on the GPU only (it reads the target's KV cache)")
        path = config.speculative_draft_model_path
        self.device = device
        self.dtype = config.dtype
        self.target_model = target_model
        self.weights = DFly2Weights(path, device, config.dtype)
        self.cfg = DFly2Config.from_checkpoint(self.weights.config, self.weights.n_layers, self.weights.n_experts)
        args = config.model_config.dsv41_args
        self.args = args
        if self.cfg.dim != args.dim or self.cfg.head_dim != args.head_dim or self.cfg.rope_dim != args.rope_head_dim:
            raise ValueError("DFly2 and target widths differ")
        for layer in self.cfg.target_layers:
            role = args.roles[layer]
            if not (role.compresses and role.has_indexer and role.ratio == 1):
                raise ValueError(f"DFly2 pairs with 1:1 indexer layers; target layer {layer} is {role}")
        self.kv_layers = self.cfg.target_layers
        self.target_layers = ()  # no hidden-state taps
        self.block_size = self.cfg.block_size
        self.draft_tokens = int(config.speculative_num_draft_tokens)
        if not 1 <= self.draft_tokens < self.block_size:
            raise ValueError(f"DFly2 drafts 1..{self.block_size - 1} tokens per block")
        self.context_window = args.window_size  # prefix replay must keep the target's window, nothing more
        self.window = args.window_size
        self.model = DFly2(self.weights, self.cfg)
        dense = self.weights.load_dense()
        self.stats = {"blocks": 0, "context": 0.0, "backbone": 0.0, "correction": 0.0, "since": 0.0, "gap": 0.0}
        logger.info_rank0(
            f"DFly2 loaded from {path}: {dense / 2**30:.2f} GiB dense on {device}, experts packed MXFP4 "
            f"({self.weights.packed_cache_limit / 2**30:.1f} GiB VRAM cache), {self.draft_tokens} drafts per block, "
            f"target layers {self.kv_layers}"
        )

    # ----- target state ---------------------------------------------------------------------------------------------
    def _block(self, layer: int):
        return next(b for b in self.target_model.model.layers.op_list if b.layer_id == layer)

    def _context(self, layer: int, slots: torch.Tensor, count, stale: int, anchor_position: int) -> torch.Tensor:
        """Dequantized ``[N, head_dim]`` keys target ``layer`` attended at ``P - 1``, minus window slots a verify's
        rejected rows overwrote (private rings hold one window, ``pos % window``)."""
        from freetoken.kernel.triton.dsv4.pack import unpack_rows

        pool = get_global_ctx().attn_backend.pool
        rot, cen = getattr(pool, "_rotation", None), getattr(pool, "_centroids", None)
        w = self.window
        win, cmp = slots[:w].long(), slots[w:].long()
        if count is not None:
            cmp = cmp[: int(count)]
        keep = win >= 0
        if stale > 0 and pool.is_private_window(layer):
            j = torch.arange(w, device=win.device)
            overwritten = ((j - anchor_position) % w) < stale
            keep &= ~overwritten
        win, cmp = win[keep], cmp[cmp >= 0]
        src = pool.source_of(layer)
        parts = [
            unpack_rows(pool.window_pool[layer], pool.win_fmt, self.args.head_dim, row_ids=win, out_dtype=self.dtype, rotation=rot, centroids=cen),
            unpack_rows(pool.main_pool[src], pool.main_fmt, self.args.head_dim, row_ids=cmp, out_dtype=self.dtype, rotation=rot, centroids=cen),
        ]
        return torch.cat(parts, dim=0)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.target_model.model.embed.forward(ids).to(self.dtype)

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        head = self.target_model.head
        return head.quant_method.apply(head, hidden.to(self.dtype))

    # ----- one block ------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _generate(self, taps: DFlyTaps, row: int, anchor: int, anchor_position: int, stale: int) -> torch.Tensor:
        c, n = self.cfg, self.draft_tokens
        if _TIMING:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if self.stats["since"]:
                self.stats["gap"] += t0 - self.stats["since"]
        ids = torch.full((c.block_size,), c.mask_token_id, dtype=torch.int64, device=self.device)
        ids[0] = int(anchor)
        positions = torch.arange(anchor_position, anchor_position + c.block_size, device=self.device)
        freqs = self._block(self.kv_layers[0]).attn.freqs.index_select(0, positions)
        contexts = [
            self._context(layer, taps.topk[layer][row], None if taps.counts[layer] is None else taps.counts[layer][row], stale, anchor_position)
            for layer in self.kv_layers
        ]
        if _TIMING:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        hidden = self.model.backbone(self._embed(ids), taps.hidden[row], freqs, contexts)
        if _TIMING:
            torch.cuda.synchronize()
            t2 = time.perf_counter()
        if not torch.isfinite(hidden).all():
            raise RuntimeError("DFly2 produced non-finite draft hidden states")
        prev = torch.stack([taps.ids[row].to(torch.int64), ids[0]])
        embeds = self._embed(prev)
        inputs = [self.model._correction_input(hidden[0], embeds[0])]
        keys = [self.model.correction_keys(inputs[0][None], freqs[0:1])]
        chosen = []
        prev_embed = embeds[1]
        for slot in range(1, n + 1):
            x = self.model._correction_input(hidden[slot], prev_embed)
            keys.append(self.model.correction_keys(x[None], freqs[slot : slot + 1]))
            corrected = self.model.correct(slot, hidden[slot], x, torch.cat(keys), freqs[slot : slot + 1], contexts[-1])
            token = self._head(corrected[None]).float().argmax(-1)
            chosen.append(token)
            if slot < n:
                prev_embed = self._embed(token)[0]
        self.stats["blocks"] += 1
        if _TIMING:
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            s = self.stats
            s["context"] += t1 - t0
            s["backbone"] += t2 - t1
            s["correction"] += t3 - t2
            s["since"] = t3
        if self.stats["blocks"] % 64 == 0 and os.environ.get("FT_DFLY_STATS", "1") == "1":
            w = self.weights
            total = max(1, w.packed_hits + w.packed_misses)
            msg = f"DFly2 expert cache: {w.packed_hits / total:.0%} hits over {total} fetches, {w.packed_cache_bytes / 2**30:.2f} GiB"
            if _TIMING:
                s, b = self.stats, self.stats["blocks"]
                msg += (f"; per block ms: context {1e3 * s['context'] / b:.1f}, backbone {1e3 * s['backbone'] / b:.1f}, "
                        f"correction {1e3 * s['correction'] / b:.1f}, target between blocks {1e3 * s['gap'] / max(1, b - 1):.1f}")
            logger.info_rank0(msg)
        return torch.cat(chosen).to(torch.int32)

    # ----- engine hooks ---------------------------------------------------------------------------------------------
    def after_forward(self, batch, next_tokens: torch.Tensor) -> torch.Tensor:
        """Draft one block per request from its last row (a finished prefill, or a plain decode step)."""
        result = torch.zeros((batch.size, self.draft_tokens), dtype=torch.int32, device=self.device)
        taps: DFlyTaps = batch.hidden_taps
        source_to_tap = {source: i for i, source in enumerate(batch.hidden_tap_source_rows)}
        offset = 0
        for req_idx, req in enumerate(batch.padded_reqs):
            lo, hi = offset, offset + req.extend_len
            offset = hi
            if req_idx >= batch.size:
                break
            if batch.is_prefill:
                from freetoken.scheduler.prefill import ChunkedReq

                if isinstance(req, ChunkedReq):
                    continue
            tap = source_to_tap.get(hi - 1)
            if tap is None:
                raise RuntimeError("DFly2: the request's last row has no captured target state")
            result[req_idx] = self._generate(taps, tap, next_tokens[req_idx], int(batch.positions[hi - 1]) + 1, 0)
        return result

    def after_verify(self, req, taps: DFlyTaps, positions: torch.Tensor, anchor: int, anchor_position: int) -> torch.Tensor:
        """Draft from the last accepted row; the verify's later rows wrote over that many oldest ring slots."""
        rows = taps.hidden.shape[0]
        return self._generate(taps, rows - 1, anchor, anchor_position, taps.steps - rows)

    def draft_chain(self, batch, token_pool: torch.Tensor) -> torch.Tensor:
        k, reqs = batch.spec.k, batch.spec.reqs
        chain = torch.tensor([r.pending_drafts[1:k] for r in reqs], dtype=torch.int32, device=self.device)
        for i, req in enumerate(reqs):
            if k > 1:
                token_pool[req.table_idx, req.cached_len + 2 : req.cached_len + 1 + k] = chain[i]
        return chain

    def clear(self, req) -> None:
        pass


__all__ = ["DFly2Drafter", "DFlyTaps"]
