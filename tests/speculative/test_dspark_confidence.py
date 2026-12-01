"""DSpark's confidence head: per-draft probabilities, and the block cut it drives under FREETOKEN_SPEC_DRAFT_MIN_P."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.env import ENV
from freetoken.speculative.dspark import NO_DRAFT, DSparkDrafter

DIM, RANK, VOCAB, BLOCK = 8, 4, 16, 6


class _Weights:
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.t = {
            "output_norm.weight": torch.ones(DIM),
            "markov_w1.weight": torch.randn(VOCAB, RANK, generator=g),
            "markov_w2.weight": torch.randn(VOCAB, RANK, generator=g),
            # zero weights: every logit is 0, so every position's confidence is 0.5
            "conf_proj.weight": torch.zeros(1, DIM + RANK),
        }

    def get(self, name, expert=None):
        return self.t[name]


def _drafter() -> DSparkDrafter:
    d = DSparkDrafter.__new__(DSparkDrafter)
    d.device = d.compute_device = torch.device("cpu")
    d.dtype = torch.float32
    d.block_size, d.draft_tokens, d.mask_token_id = BLOCK + 1, BLOCK, 0
    d.weights = _Weights()
    hidden = torch.randn(BLOCK + 1, DIM, generator=torch.Generator().manual_seed(1))
    d.model = SimpleNamespace(
        args=SimpleNamespace(norm_eps=1e-6),
        context=lambda taps, pos: [],
        forward=lambda emb, pos, kv: hidden,
    )
    logits = torch.randn(BLOCK, VOCAB, generator=torch.Generator().manual_seed(2))
    d.target_model = SimpleNamespace(
        model=SimpleNamespace(embed=SimpleNamespace(forward=lambda ids: torch.zeros(len(ids), DIM))),
        head=SimpleNamespace(quant_method=SimpleNamespace(apply=lambda head, x: logits)),
    )
    d.context_window = 4
    return d


def _run(d: DSparkDrafter) -> torch.Tensor:
    return d._generate(torch.zeros(2, 1), torch.arange(2), anchor=3, anchor_position=10)


def test_confidence_is_a_sigmoid_of_the_head_over_hidden_and_markov_embedding(monkeypatch):
    monkeypatch.setattr(ENV.SPEC_DRAFT_MIN_P, "value", None)
    d = _drafter()
    proj = torch.randn(1, DIM + RANK, generator=torch.Generator().manual_seed(3))
    d.weights.t["conf_proj.weight"] = proj
    _run(d)
    conf = d.last_confidence
    assert len(conf) == BLOCK and all(0.0 < c < 1.0 for c in conf)
    # position 0 sees the anchor's Markov embedding, position j the embedding of the token drafted just before it
    hidden = d.model.forward(None, None, None)[:BLOCK]
    first = torch.sigmoid(torch.cat((hidden[0], d.weights.t["markov_w1.weight"][3])) @ proj[0])
    assert conf[0] == pytest.approx(float(first), abs=1e-5)


def test_no_threshold_keeps_every_draft(monkeypatch):
    monkeypatch.setattr(ENV.SPEC_DRAFT_MIN_P, "value", None)
    assert NO_DRAFT not in _run(_drafter()).tolist()


def test_threshold_cuts_the_block_at_the_first_unsure_draft_and_still_verifies_it(monkeypatch):
    d = _drafter()
    monkeypatch.setattr(ENV.SPEC_DRAFT_MIN_P, "value", 0.9)
    # confidence 0.5 everywhere: draft 1 is verified regardless, and the chain stops there
    out = _run(d).tolist()
    assert out[0] != NO_DRAFT and out[1:] == [NO_DRAFT] * (BLOCK - 1)


def test_confident_block_keeps_all_drafts(monkeypatch):
    d = _drafter()
    monkeypatch.setattr(ENV.SPEC_DRAFT_MIN_P, "value", 0.4)
    assert NO_DRAFT not in _run(d).tolist()
