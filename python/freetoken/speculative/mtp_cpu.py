"""CPU MTP execution with request-owned draft KV state."""

from __future__ import annotations

import torch

from freetoken.env import ENV
from freetoken.models.qwen4_exp.mtp_cpu import Qwen4CPUMtp
from freetoken.speculative.gguf_weights import GGUFDraftWeights, limit_draft_threads
from freetoken.speculative.mtp import mtp_adapter
from freetoken.utils import init_logger

logger = init_logger(__name__)


class CPUMtpDrafter:
    def __init__(self, config, model, *, device: torch.device):
        if config.model_spec.module != "freetoken.models.qwen4_exp":
            raise NotImplementedError("CPU MTP currently supports the Qwen3.8 Flash-Next draft head")
        self.adapter = mtp_adapter(config.model_spec)
        self.source = config.mtp_source
        self.head_config = self.adapter.head_config(config.model_config, self.source)
        self.model = model
        self.device = device
        self.dtype = config.dtype
        self.depth = int(config.speculative_num_draft_tokens)
        limit_draft_threads()
        self.weights = GGUFDraftWeights(self.source.path, torch.device("cpu"), torch.float32)
        self.head = Qwen4CPUMtp(self.weights, self.head_config, self.source.block)
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.store: dict[int, torch.Tensor] = {}
        self.shares_experts = False
        self.expert_cache = None
        logger.info_rank0(f"CPU MTP draft head: {self.source.path}, block {self.source.block}")

    def store_index(self, table_idx: int, row: int) -> int:
        return table_idx * (self.depth + 1) + row

    def clear(self, req) -> None:
        self.kv.pop(req.uid, None)
        for row in range(self.depth + 1):
            self.store.pop(self.store_index(req.table_idx, row), None)

    def _draft(self, output: torch.Tensor, with_conf: bool):
        head = self.adapter.lm_head(self.model)
        x = output.to(device=self.device, dtype=self.dtype)
        if head.tied_embedding is not None:
            logits = head.tied_embedding.quant_method.logits(head.tied_embedding, x, head.bias)
        else:
            logits = head.quant_method.apply(head, x)
        logits = logits.float()
        token = logits.argmax(-1).to(torch.int32)
        conf = torch.exp(logits.max(-1).values - torch.logsumexp(logits, -1)) if with_conf else None
        return token, conf

    def _forward_rows(self, uid, start, hidden, embeddings, positions, kv=None):
        current = self.kv.get(uid) if kv is None else kv
        if start == 0:
            prefix = None
        elif current is None or current[0].shape[0] < start:
            raise RuntimeError(f"CPU MTP has no draft KV prefix through position {start} for request {uid}")
        else:
            prefix = (current[0][:start], current[1][:start])
        out, state = [], []
        for lo in range(0, hidden.shape[0], 64):
            hi = min(lo + 64, hidden.shape[0])
            y, s, prefix = self.head.forward(hidden[lo:hi], embeddings[lo:hi], positions[lo:hi], prefix)
            out.append(y)
            state.append(s)
        return torch.cat(out), torch.cat(state), prefix

    def head_pass(self, batch, sampled: torch.Tensor) -> torch.Tensor:
        plan = batch.mtp_plan
        hidden = batch.hidden_states
        assert plan is not None and hidden is not None
        count = hidden.shape[0]
        if plan.next_ids is None:
            nxt = sampled[:count]
        else:
            nxt = plan.next_ids.to(sampled.dtype)
            rows = plan.sampled_rows
            if rows is None:
                rows = torch.arange(count, device=nxt.device)
            selected = sampled[: rows.numel()] if plan.sampled_src_rows is None else sampled.index_select(0, plan.sampled_src_rows)
            nxt.index_copy_(0, rows, selected)
        embeddings = self.adapter.embed_tokens(self.model).forward(nxt.long()).float().cpu()
        hidden = hidden.float().cpu()
        positions = batch.positions.long().cpu()
        outputs, states = [None] * count, [None] * count
        if batch.spec is not None:
            groups = [(req, list(range(i, count, batch.spec.num_reqs))) for i, req in enumerate(batch.spec.reqs)]
        else:
            groups, offset = [], 0
            for req in batch.padded_reqs:
                groups.append((req, list(range(offset, offset + req.extend_len))))
                offset += req.extend_len
        for req, rows in groups:
            index = torch.tensor(rows, dtype=torch.long)
            start = int(positions[rows[0]])
            out, state, kv = self._forward_rows(req.uid, start, hidden[index], embeddings[index], positions[index])
            self.kv[req.uid] = kv
            for j, row in enumerate(rows):
                outputs[row], states[row] = out[j], state[j]
        outputs, states = torch.stack(outputs), torch.stack(states)
        if plan.draft_rows is not None:
            rows = plan.draft_rows.long().cpu()
            outputs, states = outputs[rows], states[rows]
        for index, state in zip(plan.store_idx.tolist(), states):
            self.store[index] = state
        token, batch.draft_conf = self._draft(outputs, ENV.SPEC_DRAFT_MIN_P.value is not None)
        return token

    def draft_chain(self, batch, token_pool, ctx, attn_backend, mrope, graphs=None):
        from freetoken.speculative.accept import batch_draft_depth

        spec = batch.spec
        if spec.k < 2:
            return None
        reqs = spec.reqs
        states = [self.store[self.store_index(r.table_idx, r.pending_slot)].unsqueeze(0) for r in reqs]
        tokens = list(spec.first_drafts)
        caches = [self.kv.get(r.uid) for r in reqs]
        confs = [[c] for c in (spec.first_conf or [1.0] * len(reqs))]
        drafts = []
        min_p = ENV.SPEC_DRAFT_MIN_P.value
        for j in range(2, spec.k + 1):
            if min_p is not None and batch_draft_depth(confs, min_p, spec.k) < j:
                break
            token_ids = torch.tensor(tokens, dtype=torch.int64, device=self.device)
            embeddings = self.adapter.embed_tokens(self.model).forward(token_ids).float().cpu()
            outputs, next_states = [], []
            for i, req in enumerate(reqs):
                position = req.cached_len + j - 2
                output, state, caches[i] = self._forward_rows(req.uid, position, states[i], embeddings[i:i+1], torch.tensor([position]), caches[i])
                outputs.append(output[0])
                next_states.append(state)
            draft, conf = self._draft(torch.stack(outputs), min_p is not None)
            tokens = draft.tolist()
            states = next_states
            for i, req in enumerate(reqs):
                token_pool[req.table_idx, req.cached_len + j] = draft[i]
                if conf is not None:
                    confs[i].append(float(conf[i]))
            drafts.append(draft)
        return torch.stack(drafts, dim=1) if drafts else None
