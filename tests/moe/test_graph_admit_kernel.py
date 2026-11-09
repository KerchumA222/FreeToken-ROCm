"""The kernel handshake of graph admission (FT_ADMIT_KERNEL): same answers as the host thread would give, in eager mode and in a replayed graph."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class FakeTier:
    layer_layout = [0] * 8

    def __init__(self):
        self.calls = []

    def ensure(self, layer, ids):
        self.calls.append((layer, list(ids)))
        return [100 * layer + i for i in range(len(ids))]


@pytest.fixture
def admission(monkeypatch):
    from freetoken.kernel import host_call
    from freetoken.moe import graph_admit

    if host_call.probe(torch.device("cuda")) is not None:
        pytest.skip("this runtime cannot do host calls from a graph")
    monkeypatch.setattr(graph_admit, "_KERNEL", True)
    tier = FakeTier()
    adm = graph_admit.GraphAdmission(tier, 16, torch.device("cuda"))
    if not adm._kernel:
        adm.close()
        pytest.skip("the host_call extension predates ready_word/done_word; rebuild it")
    yield adm, tier
    adm.close()


def test_a_layer_with_misses_gets_the_host_slots(admission):
    adm, tier = admission
    num = torch.tensor([3], dtype=torch.int64, device="cuda")
    src = torch.zeros(16, dtype=torch.int32, device="cuda")
    src[:3] = torch.tensor([5, 7, 9], dtype=torch.int32)
    adm.record(2, num, src, 16)
    torch.cuda.synchronize()
    assert src[:3].tolist() == [200, 201, 202]
    assert tier.calls == [(2, [5, 7, 9])]  # the task word is layer + 1, and _serve handles layer = task - 1
    assert adm.take_error() is None


def test_a_layer_without_misses_never_calls_the_host(admission):
    adm, tier = admission
    num = torch.zeros(1, dtype=torch.int64, device="cuda")
    src = torch.arange(16, dtype=torch.int32, device="cuda")
    adm.record(4, num, src, 16)
    torch.cuda.synchronize()
    assert src.tolist() == list(range(16)) and tier.calls == []


def test_replayed_graph_admits_every_layer_every_time(admission):
    adm, tier = admission
    num = torch.zeros(1, dtype=torch.int64, device="cuda")
    src = torch.zeros(16, dtype=torch.int32, device="cuda")
    ids = [torch.arange(1, 1 + k, dtype=torch.int32, device="cuda") for k in (0, 2, 5, 1)]
    outs = []
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer, row in enumerate(ids):
            num.fill_(len(row))
            src[: len(row)] = row
            adm.record(layer, num, src, 16)
            outs.append(src[:5].clone())
    for _ in range(50):
        tier.calls.clear()
        graph.replay()
        torch.cuda.synchronize()
        assert [c[0] for c in tier.calls] == [1, 2, 3]  # layer 0 had no misses
        for layer, row in enumerate(ids):
            assert outs[layer][: len(row)].tolist() == [100 * layer + j for j in range(len(row))]
    assert adm.take_error() is None
