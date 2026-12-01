"""Prompt-lookup drafting: propose the tokens that followed the last time the current suffix appeared in the request's own history.

No draft model and no target hidden states, so a draft costs a dictionary lookup on the host. It pays where the output repeats the
context, as agentic coding does (edited files, quoted tool output, repeated identifiers); elsewhere it proposes nothing and the step
stays a plain decode.

Each request keeps a hash index of every n-gram (min_n..max_n tokens) by the position after its latest occurrence. The suffix is looked
up before it is indexed, so it cannot match itself, and the longest matching n wins.
"""

from __future__ import annotations

from freetoken.env import ENV


_BACKOFF_FIRST = 4
_BACKOFF_MAX = 64


class _Index:
    __slots__ = ("tables", "indexed", "gain", "skip", "backoff")

    def __init__(self, sizes: range) -> None:
        self.tables = {n: {} for n in sizes}
        # n-grams ending before this history position are indexed
        self.indexed = 0
        # running net gain of recent verifies in plain-step equivalents; below zero the request stops drafting for `skip` steps
        self.gain = 0.5
        self.skip = 0
        self.backoff = _BACKOFF_FIRST


class NgramDrafter:
    # no hidden-state taps: the scheduler captures nothing for this drafter and the target keeps its graphs on plain steps
    needs_taps = False
    target_layers: tuple[int, ...] = ()
    context_window = None

    def __init__(self, config, device) -> None:
        self.device = device
        self.k = int(config.speculative_num_draft_tokens)
        self.min_n = max(1, int(ENV.SPEC_NGRAM_MIN.value))
        self.max_n = max(self.min_n, int(ENV.SPEC_NGRAM_MAX.value))
        self.slope = max(1, int(ENV.SPEC_NGRAM_SLOPE.value))
        self.cost_base = float(ENV.SPEC_NGRAM_COST_BASE.value)
        self.cost_per_draft = float(ENV.SPEC_NGRAM_COST_PER_DRAFT.value)
        self.index: dict[int, _Index] = {}

    def propose(self, req) -> list[int]:
        """Up to ``min(k, slope * (n - 1))`` tokens continuing ``req``'s history after its longest earlier n-gram match, or an empty list when none matches."""
        history = req.input_ids.numpy()
        length = len(history)
        state = self.index.get(req.uid)
        if state is None or state.indexed > length - 1:
            state = self.index[req.uid] = _Index(range(self.min_n, self.max_n + 1))
        # index every n-gram that ends before the last token; the suffix ending at it is the query
        for end in range(state.indexed, length - 1):
            for n, table in state.tables.items():
                if end + 1 >= n:
                    table[hash(history[end + 1 - n : end + 1].tobytes())] = end + 1
        state.indexed = max(state.indexed, length - 1)
        if state.skip > 0:
            state.skip -= 1
            return []
        for n in range(min(self.max_n, length - 1), self.min_n - 1, -1):
            start = state.tables[n].get(hash(history[length - n :].tobytes()))
            if start is not None:
                depth = min(self.k, self.slope * (n - 1))
                return [int(t) for t in history[start : start + depth]]
        return []

    def observe(self, req, drafted: int, accepted: int) -> None:
        """Score a finished verify of ``drafted`` tokens that committed ``accepted`` of them: it gained ``1 + accepted`` tokens for
        ``cost_base + cost_per_draft * drafted`` plain steps of time. A request whose recent verifies lose drafts less, for longer each time."""
        state = self.index.get(req.uid)
        if state is None:
            return
        net = 1 + accepted - (self.cost_base + self.cost_per_draft * drafted)
        state.gain = 0.6 * state.gain + 0.4 * net
        if net > 0 and state.gain > 0:
            state.backoff = _BACKOFF_FIRST
        elif state.gain < 0:
            state.skip = state.backoff
            state.backoff = min(2 * state.backoff, _BACKOFF_MAX)
            state.gain = 0.2  # the probe after the pause starts nearly neutral, so one more loss backs off again

    def after_forward(self, batch, next_tokens):
        """Drafts come from the scheduler's host history, not from the forward."""
        return None

    def draft_chain(self, batch, token_pool):
        """Stage the remainder of each request's drafts (the first is staged by the scheduler)."""
        import torch

        k, reqs = batch.spec.k, batch.spec.reqs
        chain = torch.tensor([r.pending_drafts[1:k] for r in reqs], dtype=torch.int32, device=self.device)
        for i, req in enumerate(reqs):
            if k > 1:
                token_pool[req.table_idx, req.cached_len + 2 : req.cached_len + 1 + k] = chain[i]
        return chain

    def clear(self, req) -> None:
        self.index.pop(req.uid, None)
