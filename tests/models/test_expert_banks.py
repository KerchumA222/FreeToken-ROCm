"""Two-bank GGUF naming (models/gguf/experts.py expert_block) and the expert-count check that accepts it."""

from types import SimpleNamespace

import pytest

from freetoken.models.gguf.config import routed_expert_count
from freetoken.models.gguf.experts import expert_block


def _info(experts: int):
    return SimpleNamespace(ne=(2560, 640, experts))


def test_expert_block_plain_file():
    index = {"blk.0.ffn_gate_exps.weight": _info(512)}
    assert expert_block(index, 0, 0) == ("blk.0", "")
    assert expert_block(index, 2, 5) == ("blk.7", "")


def test_expert_block_two_banks_interleave():
    index = {"blk.0.ffn_gate_exps.weight": _info(256), "blk.0.ffn_gate_exps.b1.weight": _info(256)}
    assert [expert_block(index, 0, v) for v in range(4)] == [("blk.0", ""), ("blk.0", ".b1"), ("blk.1", ""), ("blk.1", ".b1")]


def test_routed_expert_count_accepts_banks_that_add_up():
    index = {"blk.0.ffn_gate_exps.weight": _info(256), "blk.0.ffn_gate_exps.b1.weight": _info(256)}
    assert routed_expert_count("m.gguf", 512, index) == 512


def test_routed_expert_count_still_refuses_a_prune():
    index = {"blk.0.ffn_gate_exps.weight": _info(256)}
    with pytest.raises(NotImplementedError):
        routed_expert_count("m.gguf", 512, index)


def test_bank_split_kernel_matches_the_torch_path():
    import torch

    from freetoken.layers.moe_banks import TwoBankExperts

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(512, generator=g)
    bank_of = torch.zeros(512, dtype=torch.int64)
    bank_of[perm[256:]] = 1
    local_of = torch.empty(512, dtype=torch.int64)
    local_of[perm[:256]] = torch.arange(256)
    local_of[perm[256:]] = torch.arange(256)
    ids = torch.stack([torch.randperm(512, generator=g)[:10] for _ in range(5)])
    ids[0] = perm[:10]  # a token with no bank-1 route: its bank-1 stand-in is local 0
    w = torch.rand(5, 10, generator=g)
    want = TwoBankExperts._split(ids, w, bank_of, local_of)
    got = TwoBankExperts._split(ids.cuda(), w.cuda(), bank_of.cuda(), local_of.cuda())
    for a, b in zip(want, got):
        assert torch.equal(a, b.cpu())
    assert int(want[0][1, 0].max()) == 0 and bool(want[2][1, 0].all())
