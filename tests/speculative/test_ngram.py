"""NgramDrafter: prompt-lookup drafts from a request's own history."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from freetoken.speculative.ngram import NgramDrafter


def _drafter(k=4, min_n=2, max_n=4, slope=100, monkeypatch=None):
    from freetoken.env import ENV

    monkeypatch.setattr(ENV.SPEC_NGRAM_MIN, "value", min_n)
    monkeypatch.setattr(ENV.SPEC_NGRAM_MAX, "value", max_n)
    monkeypatch.setattr(ENV.SPEC_NGRAM_SLOPE, "value", slope)
    return NgramDrafter(SimpleNamespace(speculative_num_draft_tokens=k), device=torch.device("cpu"))


def _req(tokens, uid=1):
    return SimpleNamespace(uid=uid, input_ids=torch.tensor(tokens, dtype=torch.int32))


def test_continues_the_latest_earlier_occurrence_of_the_suffix(monkeypatch):
    d = _drafter(monkeypatch=monkeypatch)
    # ... 7 8 9 10 11 ... then the history ends on 7 8 again
    assert d.propose(_req([1, 7, 8, 9, 10, 11, 2, 3, 7, 8])) == [9, 10, 11, 2]


def test_no_repeat_means_no_draft(monkeypatch):
    assert _drafter(monkeypatch=monkeypatch).propose(_req([1, 2, 3, 4, 5, 6])) == []


def test_prefers_the_longest_match(monkeypatch):
    d = _drafter(monkeypatch=monkeypatch)
    # suffix [5, 6, 7]: the 3-gram occurs once (followed by 100); the 2-gram [6, 7] also follows 9 earlier (followed by 200)
    assert d.propose(_req([9, 6, 7, 200, 0, 5, 6, 7, 100, 0, 5, 6, 7])) == [100, 0, 5, 6]


def test_the_suffix_does_not_match_itself(monkeypatch):
    assert _drafter(monkeypatch=monkeypatch).propose(_req([4, 4, 9, 9])) == []


def test_incremental_calls_see_tokens_appended_since(monkeypatch):
    d = _drafter(monkeypatch=monkeypatch)
    assert d.propose(_req([1, 2, 3, 4, 5])) == []
    # the history grows by the committed tokens; the request keeps its uid
    assert d.propose(_req([1, 2, 3, 4, 5, 9, 1, 2])) == [3, 4, 5, 9]


def test_draft_is_capped_at_k_and_at_the_end_of_history(monkeypatch):
    d = _drafter(k=2, monkeypatch=monkeypatch)
    assert d.propose(_req([7, 8, 1, 2, 3, 7, 8])) == [1, 2]
    d = _drafter(k=6, monkeypatch=monkeypatch)
    assert d.propose(_req([7, 8, 1, 7, 8], uid=2)) == [1, 7, 8]


def test_clear_forgets_the_request(monkeypatch):
    d = _drafter(monkeypatch=monkeypatch)
    req = _req([1, 2, 3, 1, 2])
    d.propose(req)
    d.clear(req)
    assert req.uid not in d.index


def test_a_short_match_drafts_fewer_tokens_than_a_long_one(monkeypatch):
    d = _drafter(k=8, slope=2, monkeypatch=monkeypatch)
    # a 2-gram match drafts 2 * (2 - 1) = 2 tokens
    assert d.propose(_req([7, 8, 1, 2, 3, 4, 5, 7, 8])) == [1, 2]
    # a 4-gram match drafts 2 * (4 - 1) = 6 tokens
    assert d.propose(_req([5, 6, 7, 8, 1, 2, 3, 4, 9, 9, 9, 5, 6, 7, 8], uid=2)) == [1, 2, 3, 4, 9, 9]


def test_a_request_whose_verify_lost_stops_drafting_and_probes_later(monkeypatch):
    d = _drafter(slope=100, monkeypatch=monkeypatch)
    req = _req([7, 8, 1, 2, 3, 7, 8])
    assert d.propose(req)
    d.observe(req, 3, 0)  # 3 drafts, none accepted: 1 token for ~1.9 plain steps of time
    assert [d.propose(req) for _ in range(4)] == [[]] * 4  # paused for the first backoff
    assert d.propose(req)  # the probe
    d.observe(req, 3, 0)  # the probe loses too: the pause doubles
    assert [d.propose(req) for _ in range(8)] == [[]] * 8
    assert d.propose(req)


def test_verifies_that_win_keep_a_request_drafting(monkeypatch):
    d = _drafter(slope=100, monkeypatch=monkeypatch)
    req = _req([7, 8, 1, 2, 3, 7, 8])
    d.propose(req)
    for _ in range(10):
        d.observe(req, 3, 3)
        assert d.propose(req)
