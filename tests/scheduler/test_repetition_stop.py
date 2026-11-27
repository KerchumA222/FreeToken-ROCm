import pytest
import torch

from freetoken.core import Req, SamplingParams
from freetoken.env import ENV
from freetoken.scheduler.repetition import RepetitionDetector
from freetoken.scheduler.scheduler import Scheduler


def stop_at(tokens, **kw):
    d = RepetitionDetector(64, **kw)
    return next((i for i, t in enumerate(tokens) if d.push(t)), None)


@pytest.mark.parametrize("period", [1, 2, 7, 9, 100, 256])
def test_stops_at_the_first_token_that_completes_the_loop(period):
    prefix = list(range(1000, 1300))
    loop = [period * 10_000 + i for i in range(period)]
    need = max(64, 7 * period)  # the first unit is not a repeat yet
    assert stop_at(prefix + loop * 400) == len(prefix) + period + need - 1


def test_non_repeating_output_never_stops():
    g = torch.Generator().manual_seed(0)
    assert stop_at(torch.randint(0, 50, (20_000,), generator=g).tolist()) is None


def test_a_loop_that_ends_before_the_threshold_does_not_stop():
    assert stop_at([5] * 64 + [6] * 64 + [5, 6, 7]) is None
    assert stop_at(list(range(300)) * 4) is None  # longer than the longest period


def test_the_counted_tokens_must_be_consecutive():
    assert stop_at((([1] * 60) + [2]) * 3) is None


def scheduler_and_req(monkeypatch, tokens_limit, prompt=(1, 2, 3), output=2000):
    monkeypatch.setattr(ENV.LOOP_STOP_TOKENS, "value", tokens_limit)
    s = Scheduler.__new__(Scheduler)
    s.eos_token_ids, s.toolcall_anchor_id = {0}, None
    r = Req.__new__(Req)
    r.__dict__.update(
        input_ids=torch.tensor(prompt), table_idx=0, cached_len=0, output_len=output, uid=7,
        sampling_params=SamplingParams(), cache_handle=None, prompt_len=len(prompt), toolcall_anchor_len=None,
        repetition=None,
    )
    r.device_len, r.max_device_len = len(prompt), len(prompt) + output
    r._alloc_ids_buf()
    return s, r


def test_commit_tokens_stops_a_loop_inside_one_verified_batch(monkeypatch):
    s, r = scheduler_and_req(monkeypatch, 64)
    for i in range(200):
        msg, n = s._commit_tokens(r, torch.tensor([9, 9, 9, 9]))
        if msg.finished:
            break
    assert (msg.finish_reason, i * 4 + n) == ("repetition", 65) and n == len(msg.next_tokens)


def test_judge_token_stops_too(monkeypatch):
    s, r = scheduler_and_req(monkeypatch, 64)
    for i in range(200):
        r.append_host(torch.tensor([9]))
        finished, reason, _ = s._judge_token(r, 9)
        if finished:
            break
    assert (reason, i) == ("repetition", 64)


def test_off_by_default_and_eos_still_wins(monkeypatch):
    assert ENV.LOOP_STOP_TOKENS.value == 0 and not ENV.LOOP_STOP_RETRY
    s, r = scheduler_and_req(monkeypatch, 0)
    msg, n = s._commit_tokens(r, torch.full((1000,), 9))
    assert not msg.finished and n == 1000 and r.repetition is None
    s, r = scheduler_and_req(monkeypatch, 64)
    msg, _ = s._commit_tokens(r, torch.tensor([9] * 60 + [0]))
    assert msg.finish_reason == "stop"
