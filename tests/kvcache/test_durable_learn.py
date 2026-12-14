"""Durable prefixes learned from traffic: two conversations sharing a long prefix register it, the registration
survives a restart, a registered prefix without a file is queued for saving, and the quota evicts the least
recently used snapshot instead of refusing."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch

from freetoken.kvcache.durable_prefix import DurablePrefixes, token_digest

PAGE = 4


def _prefixes(root, **kw):
    kw.setdefault("learn_min", 2 * PAGE + 1)
    kw.setdefault("same_conversation_slack", 2)
    return DurablePrefixes(root, "fp", SimpleNamespace(page_size=PAGE), None, kw.pop("max_bytes", 1 << 20), **kw)


def _req(ids, output_len=16):
    return SimpleNamespace(input_ids=torch.tensor(ids, dtype=torch.int32), output_len=output_len,
                           durable_seed=False, durable_namespace=None)


SHARED = list(range(100, 113))  # 13 tokens: the harness prefix


def _teach(d):
    d.match(_req(SHARED + [1, 2, 3, 4]), 1 << 20)
    d.match(_req(SHARED + [9, 9, 9]), 1 << 20)
    assert d.learned


def test_two_conversations_learn_their_shared_prefix(tmp_path):
    d = _prefixes(tmp_path)
    assert d.match(_req(SHARED + [1, 2, 3, 4]), 1 << 20) is None
    assert not d.pending
    # the same conversation's next turn extends the prompt: nothing to learn
    assert d.match(_req(SHARED + [1, 2, 3, 4, 5, 6, 7]), 1 << 20) is None
    assert not d.pending
    # another conversation diverges after the shared prefix
    assert d.match(_req(SHARED + [9, 9, 9]), 1 << 20) is None
    assert d.pending
    tokens = (len(SHARED) - 1) // PAGE * PAGE + 1  # 13
    digest = token_digest(SHARED[:tokens])
    assert digest in d.seeds[tokens]
    ids = d.take_pending()
    assert ids.tolist() == SHARED[:tokens]
    assert d.take_pending() is None
    learned = json.loads((tmp_path / "learned.json").read_text())
    assert [(e["tokens"], e["sha256"]) for e in learned] == [(tokens, digest)]

    # the internal one-token request for it is a seed
    seed = _req(SHARED[:tokens], output_len=1)
    d.cache.prefix_cache = SimpleNamespace(match_prefix=lambda ids: "empty")
    assert d.match(seed, 1 << 20) == "empty" and seed.durable_seed

    # a restart keeps the registration and queues the missing file on the next match
    again = _prefixes(tmp_path)
    assert digest in again.seeds[tokens]
    again.match(_req(SHARED + [5, 5]), 1 << 20)
    assert again.take_pending().tolist() == SHARED[:tokens]


def test_short_prompts_and_primers_teach_nothing(tmp_path):
    d = _prefixes(tmp_path, learn_min=64 + 1)
    d.match(_req(SHARED + [1]), 1 << 20)
    d.match(_req(SHARED + [2]), 1 << 20)
    assert not d.recent and not d.pending
    d = _prefixes(tmp_path)
    d.match(_req(SHARED + [1, 2, 3, 4]), 1 << 20)
    d.match(_req(SHARED + [9, 9, 9], output_len=1), 1 << 20)  # a primer
    assert len(d.recent) == 1 and not d.pending


def test_learning_off_requires_seeds_json(tmp_path):
    try:
        _prefixes(tmp_path, learn_min=0)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("seeds.json is required without learning")


def test_quota_evicts_least_recently_used_and_keeps_registrations(tmp_path):
    d = _prefixes(tmp_path, max_bytes=250)
    _teach(d)
    learned = next(iter(d.learned))
    old = tmp_path / "other-fp" / (learned + ".safetensors")
    old.parent.mkdir()
    old.write_bytes(b"x" * 100)
    newer = tmp_path / "fp" / ("b" * 64 + ".safetensors")
    newer.write_bytes(b"y" * 100)
    os.utime(old, (1, 1))
    keep = tmp_path / "fp" / ("c" * 64 + ".safetensors")
    with d._writer_lock():
        used = d._evict(100, keep=keep)
    assert used == 100 and not old.exists() and newer.exists()
    # the registration stays, so the next match queues the snapshot again
    assert learned in d.learned
    assert [e["sha256"] for e in json.loads((tmp_path / "learned.json").read_text())] == [learned]
    d.queued.clear()
    d.pending.clear()
    d.match(_req(SHARED + [7, 7, 7]), 1 << 20)
    assert d.pending


def _age_learned(tmp_path):
    entries = json.loads((tmp_path / "learned.json").read_text())
    entries[0]["created"] = 0
    (tmp_path / "learned.json").write_text(json.dumps(entries))
    stale = tmp_path / "fp" / (entries[0]["sha256"] + ".safetensors")
    stale.write_bytes(b"z")
    os.utime(stale, (1, 1))
    return stale


def test_learned_prefixes_do_not_expire_by_default(tmp_path):
    d = _prefixes(tmp_path)
    _teach(d)
    stale = _age_learned(tmp_path)
    again = _prefixes(tmp_path)
    assert again.learned and stale.exists()


def _teach_from(d, base):
    d.match(_req(base + [1, 2, 3, 4]), 1 << 20)
    d.match(_req(base + [9, 9, 9]), 1 << 20)


def test_count_cap_drops_the_least_recently_used(tmp_path):
    d = _prefixes(tmp_path, learn_max=2)
    _teach_from(d, list(range(100, 113)))
    _teach_from(d, list(range(200, 213)))
    old, used = sorted(d.learned.values(), key=lambda e: e["created"])
    entries = [dict(e, created=0) for e in d.learned.values()]
    (tmp_path / "learned.json").write_text(json.dumps(entries))
    (tmp_path / "fp" / (used["sha256"] + ".safetensors")).write_bytes(b"z")  # the older-learned one was used just now
    (tmp_path / "fp" / (old["sha256"] + ".safetensors")).write_bytes(b"z")
    os.utime(tmp_path / "fp" / (old["sha256"] + ".safetensors"), (1, 1))
    _teach_from(d, list(range(300, 313)))
    assert used["sha256"] in d.learned and old["sha256"] not in d.learned and len(d.learned) == 2


def test_unused_learned_prefixes_expire_with_a_ttl(tmp_path):
    d = _prefixes(tmp_path, learn_ttl_days=14)
    _teach(d)
    entries = json.loads((tmp_path / "learned.json").read_text())
    entries[0]["created"] = 0
    (tmp_path / "learned.json").write_text(json.dumps(entries))
    stale = tmp_path / "fp" / (entries[0]["sha256"] + ".safetensors")
    stale.write_bytes(b"z")
    os.utime(stale, (1, 1))
    again = _prefixes(tmp_path, learn_ttl_days=14)
    assert not again.learned and not stale.exists()
    assert json.loads((tmp_path / "learned.json").read_text()) == []


def test_first_turns_parting_near_their_end_are_different_conversations(tmp_path):
    """Two first turns of the same length that part a few tokens before the end (the working directory in the
    system prompt) share a harness prefix; neither continues the other."""
    d = _prefixes(tmp_path, same_conversation_slack=16)
    d.match(_req(SHARED + [1, 2, 3, 4]), 1 << 20)
    d.match(_req(SHARED + [5, 6, 7, 8]), 1 << 20)
    assert len(d.pending) == 1
