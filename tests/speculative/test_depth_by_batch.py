"""FREETOKEN_SPEC_DEPTH_BY_BATCH: the draft depth a verify gets depends on how many requests it holds."""
import pytest

from freetoken.core import Batch
from freetoken.scheduler.scheduler import spec_depth_cap
from test_verify_rollback import _decoding_req, _scheduler


@pytest.mark.parametrize(
    "batch, caps, default, expected",
    [(1, "", 3, 3), (2, "", 3, 3), (1, "3,1", 3, 3), (2, "3,1", 3, 1), (4, "3,1", 3, 1), (1, "2", 3, 2), (3, " 3, 2 ,1", 3, 1)],
)
def test_the_cap_list_is_per_batch_size_with_the_last_entry_for_larger_batches(batch, caps, default, expected):
    assert spec_depth_cap(batch, caps, default) == expected


def test_a_two_request_verify_takes_the_batch_cap_and_a_lone_one_the_full_depth(monkeypatch):
    from freetoken.env import ENV

    monkeypatch.setattr(ENV.SPEC_DEPTH_BY_BATCH, "value", "3,1")
    s, _pool = _scheduler(1, 3)
    a, b = _decoding_req(s, 6, uid=0), _decoding_req(s, 7, uid=1)
    a.pending_draft, b.pending_draft = 11, 12
    both = s._stage_speculation(Batch(reqs=[a, b], phase="decode"))
    assert both.spec is not None and both.spec.k == 1 and both.size == 4
    assert [a.device_len - a.cached_len, b.device_len - b.cached_len] == [2, 2]

    s, _pool = _scheduler(1, 3)
    c = _decoding_req(s, 6, uid=2)
    c.pending_draft = 13
    alone = s._stage_speculation(Batch(reqs=[c], phase="decode"))
    assert alone.spec.k == 3 and alone.size == 4
