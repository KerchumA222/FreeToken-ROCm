"""FREETOKEN_SPEC_LAST_MIN_P: drafts 1..k-1 are always verified and draft k only when the joint probability of all k
drafts reaches the threshold. CPU only; reuses the confidence-adaptive depth harness."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from test_adaptive_depth import _PlannedEngine, _chain_drafter, _peaked
from test_verify_rollback import _decoding_req, _prepare_verify, _scheduler

from freetoken.core import Batch
from freetoken.scheduler.scheduler import ForwardInput
from freetoken.speculative.accept import keeps_last_draft, last_min_p, tracks_confidence


@pytest.fixture
def gate(monkeypatch):
    from freetoken.env import ENV

    def set_p(last, every=None):
        monkeypatch.setattr(ENV.SPEC_LAST_MIN_P, "value", last)
        monkeypatch.setattr(ENV.SPEC_DRAFT_MIN_P, "value", every)

    return set_p


def test_modes(gate):
    gate(None)
    assert last_min_p() is None and not tracks_confidence()
    gate(0.4)
    assert last_min_p() == 0.4 and tracks_confidence()
    gate(0.4, every=0.5)  # gating every draft takes precedence
    assert last_min_p() is None and tracks_confidence()
    assert keeps_last_draft([0.1, 0.45], 0.4) and not keeps_last_draft([0.1, 0.39], 0.4) and keeps_last_draft([0.4], 0.4)


def _conf(row):
    return float(torch.exp(row.max() - torch.logsumexp(row, 0)))


@pytest.mark.parametrize("first_conf, last_sure, kept", [(0.9, True, 3), (0.9, False, 2), (0.05, True, 2)])
def test_real_chain_builds_every_draft_and_keeps_the_last_only_on_a_confident_joint(monkeypatch, gate, first_conf, last_sure, kept):
    gate(0.5)
    logits = [_peaked(2, True)[None], _peaked(5, True)[None], _peaked(1, last_sure)[None]]
    drafter, steps, context, backend = _chain_drafter(monkeypatch, logits, 1)
    reqs = [SimpleNamespace(table_idx=0, pending_slot=0, cached_len=5)]
    spec = SimpleNamespace(k=4, reqs=reqs, first_drafts=[1], first_conf=[first_conf])
    pool = torch.zeros((1, 16), dtype=torch.int32)
    drafts = drafter.draft_chain(SimpleNamespace(spec=spec), pool, context, backend, mrope=False)
    joint = first_conf * _conf(logits[0][0]) * _conf(logits[1][0]) * _conf(logits[2][0])
    assert (joint >= 0.5) == (kept == 3)
    assert len(steps) == 3  # the chain never stops early: only the verify is cut
    assert drafts.tolist() == [[2, 5, 1][:kept]]
    assert pool[0, 7 : 7 + kept].tolist() == [2, 5, 1][:kept]


def test_real_chain_keeps_the_last_draft_when_any_request_is_confident(monkeypatch, gate):
    gate(0.5)
    logits = [torch.stack([_peaked(2, True), _peaked(3, True)]), torch.stack([_peaked(5, True), _peaked(6, False)])]
    drafter, steps, context, backend = _chain_drafter(monkeypatch, logits, 2)
    reqs = [SimpleNamespace(table_idx=i, pending_slot=0, cached_len=5) for i in range(2)]
    spec = SimpleNamespace(k=3, reqs=reqs, first_drafts=[1, 1], first_conf=[0.9, 0.9])
    drafts = drafter.draft_chain(SimpleNamespace(spec=spec), torch.zeros((2, 16), dtype=torch.int32), context, backend, mrope=False)
    assert drafts.shape == (2, 2)


def test_real_chain_at_k_two_can_drop_to_no_chain(monkeypatch, gate):
    gate(0.5)
    drafter, steps, context, backend = _chain_drafter(monkeypatch, [_peaked(2, False)[None]], 1)
    reqs = [SimpleNamespace(table_idx=0, pending_slot=0, cached_len=5)]
    spec = SimpleNamespace(k=2, reqs=reqs, first_drafts=[1], first_conf=[0.9])
    assert drafter.draft_chain(SimpleNamespace(spec=spec), torch.zeros((1, 16), dtype=torch.int32), context, backend, mrope=False) is None
    assert len(steps) == 1


def test_shortlist_confidence_maps_through_the_lut_and_normalises_over_the_shortlist(monkeypatch):
    from freetoken.speculative.draft_head import DraftHead

    head = object.__new__(DraftHead)
    head.lut = torch.tensor([40, 41, 42, 43])
    rows = torch.tensor([[0.0, 3.0, 1.0, 0.0], [2.0, 2.0, 2.0, 2.0]])
    head.logits = lambda x: rows.to(x.dtype)
    token, conf = head.tokens_and_conf(torch.zeros(2, 1, dtype=torch.bfloat16))
    assert token.dtype == torch.int32 and token.tolist() == [41, 40]
    assert conf.dtype == torch.float32
    assert conf.tolist() == pytest.approx([_conf(rows[0]), 0.25])


class _GatedEngine(_PlannedEngine):
    """draft_chain under FREETOKEN_SPEC_LAST_MIN_P: the joint of the first draft's and the chain's confidences decides."""

    def draft_chain(self, batch, token_pool):
        spec = batch.spec
        self.first_conf_seen = spec.first_conf
        joint = [fc * torch.tensor(self.confs[i]).prod().item() for i, fc in enumerate(spec.first_conf)]
        depth = spec.k if keeps_last_draft(joint, last_min_p()) else spec.k - 1
        for i, req in enumerate(self.reqs):
            c = req.cached_len
            token_pool[req.table_idx, c + 2 : c + 1 + depth] = torch.tensor(self.chain[i][: depth - 1], dtype=torch.int32)
        self.last_chain = torch.tensor([row[: depth - 1] for row in self.chain], dtype=torch.int32)
        return self.last_chain


@pytest.mark.parametrize("last_conf, depth", [(0.9, 4), (0.2, 3)])
def test_scheduler_cuts_the_verify_to_the_kept_drafts(gate, last_conf, depth):
    gate(0.5)
    k = 4
    s, _pool = _scheduler(1, k)
    req = _decoding_req(s, 6)
    req.pending_draft, req.pending_conf = 31, 0.95
    verify = s._stage_speculation(Batch(reqs=[req], phase="decode"))
    assert verify.spec.k == k and verify.spec.first_conf == [0.95]
    s.cache_manager.allocate_paged(verify.reqs)
    sample_args, input_mapping, write_mapping = _prepare_verify(s, verify)
    s.engine = _GatedEngine(s, [req], [[32, 33, 34]], [[0.95, 0.95, last_conf]])
    assert s._forward(ForwardInput(verify, sample_args, input_mapping, write_mapping)) == "output"
    assert verify.spec.k == depth and verify.spec.staged_k == k
    assert verify.size == depth + 1 and s.engine.input_ids[1:] == [31, 32, 33, 34][:depth]
