"""DeepSeek V4.1 DSpark block drafter."""

from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F

from freetoken.models.deepseek_v41.dspark import DSpark, _linear, _rms
from freetoken.models.gguf.reader import load_gguf_metadata
from freetoken.speculative.accept import draft_depth
from freetoken.speculative.dflash2 import DFlash2Drafter
from freetoken.speculative.gguf_weights import GGUFDraftWeights, limit_draft_threads
from freetoken.utils import init_logger
from freetoken.env import ENV

logger = init_logger(__name__)

# FT_DSPARK_TIMING=N: synchronize around the draft's parts and log their mean wall time every N drafts (a probe; it slows drafting)
_TIMING = int(os.environ.get("FT_DSPARK_TIMING", "0") or 0)

# pads a block the confidence head cut short: the drafts travel as a fixed-width tensor and the scheduler drops these entries
NO_DRAFT = -1


class DSparkDrafter(DFlash2Drafter):
    def __init__(self, config, target_model, *, device: torch.device):
        if config.model_spec.model_cls != "DeepseekV41ForCausalLM":
            raise ValueError("DSpark requires a DeepSeek V4.1 target")
        path = config.speculative_draft_model_path
        if not path:
            raise ValueError("DSpark requires --speculative-draft-model-path")
        md = load_gguf_metadata(path)
        if md.get("general.architecture") != "dflash":
            raise ValueError(f"{path}: expected a DSpark dflash GGUF")
        args = config.model_config.dsv41_args
        if int(md["dflash.embedding_length"]) != args.dim:
            raise ValueError("DSpark and target hidden sizes differ")
        self.target_layers = tuple(int(i) for i in md["dflash.target_layers"])
        if any(i >= args.n_layers for i in self.target_layers):
            raise ValueError("DSpark target layer is outside the target model")
        self.block_size = int(md["dflash.block_size"])
        self.draft_tokens = int(config.speculative_num_draft_tokens)
        if self.draft_tokens >= self.block_size:
            raise ValueError("DSpark draft count must be smaller than the checkpoint block size")
        self.context_window = int(md["dflash.attention.sliding_window"])
        self.mask_token_id = 128799
        self.device = device
        self.compute_device = torch.device("cpu") if config.speculative_draft_device == "cpu" else device
        self.dtype = config.dtype
        self.target_model = target_model
        self.contexts = {}
        if self.compute_device.type == "cpu":
            limit_draft_threads()
        dtype = torch.float32 if self.compute_device.type == "cpu" else config.dtype
        self.weights = GGUFDraftWeights(path, self.compute_device, dtype)
        self.model = DSpark(self.weights, args, num_blocks=int(md["dflash.block_count"]),
                            expert_topk=int(md["dflash.expert_used_count"]))
        for name in self.weights.index:
            if "_exps.weight" not in name:
                self.weights.get(name)
        logger.info_rank0(f"DSpark loaded from {path} on {self.compute_device}, {self.draft_tokens} drafts")

    def _append_context(self, req, hidden_taps, positions):
        return super()._append_context(req, hidden_taps.to(self.compute_device), positions.to(self.compute_device))

    def _mark(self, name):
        if _TIMING:
            torch.cuda.synchronize()
            now = time.perf_counter()
            if name != "start":
                self._times[name] = self._times.get(name, 0.0) + now - self._t
            self._t = now

    def _generate(self, context, context_positions, anchor, anchor_position):
        if _TIMING and not hasattr(self, "_times"):
            self._times, self._calls = {}, 0
            self.model.times = {}
        self._mark("start")
        anchor = int(anchor)
        ids = torch.full((self.block_size,), self.mask_token_id, dtype=torch.int64, device=self.device)
        ids[0] = anchor
        embeddings = self.target_model.model.embed.forward(ids).to(self.compute_device)
        positions = torch.arange(anchor_position, anchor_position + self.block_size, device=self.compute_device)
        self._mark("embed")
        kv = self.model.context(context[-self.context_window :], context_positions[-self.context_window :])
        self._mark("context")
        hidden = self.model.forward(embeddings, positions, kv)[: self.draft_tokens]
        self._mark("blocks")
        if not torch.isfinite(hidden).all():
            raise RuntimeError("DSpark produced non-finite draft hidden states")
        normed = _rms(hidden, self.weights.get("output_norm.weight"), self.model.args.norm_eps)
        head = self.target_model.head
        logits = head.quant_method.apply(head, normed.to(device=self.device, dtype=self.dtype)).float().to(self.compute_device)
        if not torch.isfinite(logits).all():
            raise RuntimeError("DSpark produced non-finite draft logits")
        self._mark("head")
        markov_embed = self.weights.get("markov_w1.weight")
        markov_head = self.weights.get("markov_w2.weight")
        chosen = []
        embeds = []
        previous = anchor
        for row in logits:
            embed = markov_embed[previous].float()
            embeds.append(embed)
            previous = int((row + _linear(embed, markov_head)).argmax())
            chosen.append(previous)
        self.last_confidence = self._confidence(hidden, torch.stack(embeds))
        min_p = ENV.SPEC_DRAFT_MIN_P.value
        depth = draft_depth(self.last_confidence, min_p, len(chosen))
        chosen[depth:] = [NO_DRAFT] * (len(chosen) - depth)
        self._mark("markov+confidence")
        if _TIMING:
            self._calls += 1
            if self._calls % _TIMING == 0:
                n = self._calls
                parts = {**self._times, **{f"blocks.{k}": v for k, v in self.model.times.items()}}
                logger.info_rank0("DSPARK_TIMING n=%d ms/draft: %s" % (n, ", ".join(f"{k} {v / n * 1e3:.2f}" for k, v in parts.items())))
                self._times, self._calls, self.model.times = {}, 0, {}
        return torch.tensor(chosen, dtype=torch.int32, device=self.device)

    def _confidence(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> list[float]:
        """Probability that each draft position matches the target, from the head's logit over the pre-norm block output and the Markov embedding of the token before it."""
        proj = self.weights.get("conf_proj.weight").float()
        logit = F.linear(torch.cat((hidden.float(), markov_embed), dim=-1), proj).squeeze(-1)
        return torch.sigmoid(logit).tolist()
