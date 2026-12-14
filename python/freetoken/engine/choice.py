"""Constrained decoding to a fixed set of answers (``SamplingParams.choice_edges``).

The tokenizer worker turns a request's answers into a token graph (``choice_graph``): a state is the text written so
far (a prefix of some answer), and an edge is any vocabulary token whose text continues it. Any tokenization of an
answer is allowed, not only the canonical one, so the model can spell it the way it naturally would (the canonical
tokens of ``"DENY"`` are not the ones the model writes after a quote).

Before sampling, a constrained row keeps only its state's tokens (and end of sequence once a whole answer is written);
after sampling, the state follows the sampled token. The state lives on the device and advances on the sampling
stream, so it is current even when overlapped scheduling prepares the next step before the host has the last token,
and no step waits on the host. A constrained request never speculates (the scheduler keeps its batch on plain steps),
so only ``Sampler.sample`` applies the masks."""

from __future__ import annotations

from collections import deque

import torch

# bounds on the graph built per answer set (states are answer prefixes, edges the tokens between them)
MAX_CHOICE_TEXT = 8192
MAX_EDGES = 500_000


def choice_graph(choices: list[str], vocab: list[tuple[int, str]]) -> tuple[list[int], list[int]]:
    """``(edges, accept)``: edges flattened as ``src, token, dst`` triples from state 0 (nothing written) and the
    states where a whole answer is written. ``vocab`` lists ``(token id, text)`` of the tokens an answer may use.
    ValueError when an answer cannot be written with the vocabulary."""
    if sum(len(c) for c in choices) > MAX_CHOICE_TEXT:
        raise ValueError(f"constrained answers are limited to {MAX_CHOICE_TEXT} characters in all")
    pieces = [(i, t) for i, t in vocab if t and any(t in c for c in choices)]
    prefixes = {c[:n] for c in choices for n in range(len(c) + 1)}
    state = {"": 0}
    edges: list[tuple[int, int, str]] = []
    queue = deque([""])
    while queue:
        text = queue.popleft()
        for tok, piece in pieces:
            nxt = text + piece
            if nxt not in prefixes:
                continue
            if nxt not in state:
                state[nxt] = len(state)
                queue.append(nxt)
            edges.append((state[text], tok, nxt))
            if len(edges) > MAX_EDGES:
                raise ValueError("constrained answers are too long to enforce")
    missing = [c for c in choices if c not in state]
    if missing:
        raise ValueError(f"answer {missing[0]!r} cannot be written with this model's vocabulary")
    # keep only states that can still reach a whole answer, so every state has an allowed token
    into: dict[str, list[str]] = {}
    for src, _, dst in edges:
        into.setdefault(dst, []).append(src)
    names = {v: k for k, v in state.items()}
    live = set(choices)
    queue = deque(choices)
    while queue:
        for src in into.get(queue.popleft(), ()):
            if names[src] not in live:
                live.add(names[src])
                queue.append(names[src])
    renumber = {text: i for i, text in enumerate(sorted(live, key=lambda t: state[t]))}
    flat: list[int] = []
    for src, tok, dst in edges:
        if names[src] in live and dst in live:
            flat += [renumber[names[src]], tok, renumber[dst]]
    return flat, sorted(renumber[c] for c in set(choices))


class ChoiceTrie:
    def __init__(self, edges: list[int], accept: list[int], eos_ids, device: torch.device):
        if not edges or len(edges) % 3 or not accept:
            raise ValueError("a constrained answer graph needs edges and accepting states")
        self.device = device
        num_states = max(max(edges[0::3]), max(edges[2::3]), max(accept)) + 1
        self.allowed: list[set[int]] = [set() for _ in range(num_states)]
        for s, t in zip(edges[0::3], edges[1::3]):
            self.allowed[s].add(int(t))
        self.eos_ids = sorted({int(e) for e in eos_ids})
        if not self.eos_ids:
            raise ValueError("constrained decoding needs an end-of-sequence token")
        for s in accept:
            self.allowed[s].update(self.eos_ids)
        self.src = torch.tensor(edges[0::3], dtype=torch.long, device=device)
        self.tok = torch.tensor(edges[1::3], dtype=torch.long, device=device)
        self.dst = torch.tensor(edges[2::3], dtype=torch.long, device=device)
        self.state = torch.zeros(1, dtype=torch.long, device=device)
        self._mask: torch.Tensor | None = None

    @classmethod
    def from_sequences(cls, choices: list[list[int]], eos_ids, device: torch.device) -> "ChoiceTrie":
        """A trie of exactly these token sequences (tests, and callers that already tokenized)."""
        children: list[dict[int, int]] = [{}]
        accept = set()
        edges: list[int] = []
        for seq in choices:
            if not seq:
                raise ValueError("choices must be non-empty token sequences")
            node = 0
            for tok in seq:
                nxt = children[node].get(int(tok))
                if nxt is None:
                    nxt = children[node][int(tok)] = len(children)
                    children.append({})
                    edges += [node, int(tok), nxt]
                node = nxt
            accept.add(node)
        return cls(edges, sorted(accept), eos_ids, device)

    def mask(self, vocab: int) -> torch.Tensor:
        """[states, vocab] bool: the tokens allowed in each state."""
        if self._mask is None or self._mask.shape[1] != vocab:
            mask = torch.zeros(len(self.allowed), vocab, dtype=torch.bool)
            for s, ids in enumerate(self.allowed):
                ids = [t for t in ids if t < vocab]
                if not ids:
                    raise ValueError("a constrained answer uses tokens outside the model's vocabulary")
                mask[s, ids] = True
            self._mask = mask.to(self.device)
        return self._mask

    def restrict(self, logits: torch.Tensor, row: int) -> None:
        """Keep only the allowed tokens of ``row`` (in place)."""
        allowed = self.mask(logits.shape[-1]).index_select(0, self.state)[0]
        logits[row].masked_fill_(~allowed, float("-inf"))

    def advance(self, token: torch.Tensor) -> None:
        """Follow the sampled ``token`` (a 1-element device tensor); end of sequence leaves the state as it is."""
        hit = (self.src == self.state) & (self.tok == token.long())
        nxt = (hit.long() * self.dst).sum(dim=0, keepdim=True)
        self.state.copy_(torch.where(hit.any(), nxt, self.state))


class ChoiceConstraints:
    """The graphs of the running constrained requests, keyed by uid."""

    def __init__(self, eos_ids, device: torch.device):
        self.eos_ids = list(eos_ids)
        self.device = device
        self._tries: dict[int, ChoiceTrie] = {}

    def rows(self, reqs) -> list[tuple[int, ChoiceTrie]]:
        out = []
        for row, req in enumerate(reqs):
            edges = getattr(req.sampling_params, "choice_edges", None)
            if not edges or not req.can_decode:
                continue
            trie = self._tries.get(req.uid)
            if trie is None:
                trie = self._tries[req.uid] = ChoiceTrie(edges, req.sampling_params.choice_accept, self.eos_ids, self.device)
            out.append((row, trie))
        return out

    def forget(self, uid: int) -> None:
        self._tries.pop(uid, None)


__all__ = ["ChoiceConstraints", "ChoiceTrie", "choice_graph"]
