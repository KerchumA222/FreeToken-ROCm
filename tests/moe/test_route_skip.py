"""FT_ROUTE_SKIP: which routes a decode step drops, what the kept ones become, and that it never stacks with the bias."""

import importlib
from types import SimpleNamespace

import pytest
import torch

from freetoken.moe import route_bias, route_skip


@pytest.fixture
def skip(monkeypatch):
    """The module with a 0.12 share, cache-aware, no renormalization."""
    monkeypatch.setattr(route_skip, "_SKIP", 0.12)
    monkeypatch.setattr(route_skip, "_MISS_ONLY", True)
    monkeypatch.setattr(route_skip, "_RENORM", False)
    return route_skip


def _cache(
    resident: dict[int, list[int]], layers: int = 3, experts: int = 16, stats: bool = False, device="cpu", host: dict[int, list[int]] | None = None
):
    slot_for_id = torch.full((layers, experts), -1, dtype=torch.int32)
    for layer, ids in resident.items():
        slot_for_id[layer, ids] = torch.arange(len(ids), dtype=torch.int32)
    held = torch.zeros(layers, experts, dtype=torch.bool)
    for layer, ids in (host or {}).items():
        held[layer, ids] = True
    return SimpleNamespace(
        slot_for_id=slot_for_id.to(device), collect_stats=stats, skip_counts=torch.zeros(4, dtype=torch.int32, device=device),
        host_tier=None if host is None else SimpleNamespace(resident=held),
    )


IDS = torch.tensor([[2, 5, 7, 9], [3, 2, 11, 5]], dtype=torch.int32)
WEIGHTS = torch.tensor([[0.50, 0.30, 0.15, 0.05], [0.10, 0.60, 0.20, 0.10]])


def test_layer_range_restricts_where_routes_drop(skip, monkeypatch):
    monkeypatch.setattr(route_skip, "_LAYERS", (1, 1))
    assert route_skip.apply(_cache({}), 0, IDS, WEIGHTS) is None
    assert route_skip.apply(_cache({}), 1, IDS, WEIGHTS) is not None
    assert route_skip.apply(_cache({}), 2, IDS, WEIGHTS) is None


@pytest.mark.parametrize("spec,want", [("", (0, 1 << 30)), ("3-9", (3, 9)), ("5-", (5, 1 << 30)), ("-7", (0, 7))])
def test_layer_range_parsing(spec, want):
    assert route_skip._layer_range(spec) == want


def test_bands_give_each_layer_range_its_own_ratio(skip, monkeypatch):
    monkeypatch.setattr(route_skip, "_BANDS", route_skip._bands("0-0:0.5, 1-1:0.12"))
    assert route_skip.enabled()
    weights = torch.tensor([[0.50, 0.30, 0.15, 0.05]])
    ids = IDS[:1]
    drop = lambda layer: route_skip.apply(_cache({}), layer, ids, weights)
    assert drop(0)[2].tolist() == [[False, True, True, True]]   # 0.5 of the total: only the top route stays
    assert drop(1)[2].tolist() == [[False, False, False, True]]  # 0.12: only the 0.05 route goes
    assert drop(2) is None  # in no band


def test_band_parsing():
    assert route_skip._bands("") == []
    assert route_skip._bands("0-12:0.5,13-:0.15") == [(0, 12, 0.5), (13, 1 << 30, 0.15)]


def test_off_by_default(monkeypatch):
    monkeypatch.setattr(route_skip, "_SKIP", 0.0)
    assert not route_skip.enabled()
    assert route_skip.apply(_cache({}), 1, IDS, WEIGHTS) is None


def test_cache_aware_drops_only_small_missing_routes(skip):
    # experts 2 and 5 are resident: row 1's 5 is small (0.10 < 0.12) but a hit, so it stays
    _, _, dropped = skip.apply(_cache({1: [2, 5]}), 1, IDS, WEIGHTS)
    assert dropped.tolist() == [[False, False, False, True], [True, False, False, False]]


def test_host_aware_keeps_routes_the_host_pool_holds(skip, monkeypatch):
    monkeypatch.setattr(route_skip, "_HOST_AWARE", True)
    # expert 9 (row 0) is held by the host pool and expert 3 (row 1) is not: only the disk-bound route goes
    _, _, dropped = skip.apply(_cache({1: [2, 5]}, host={1: [9]}), 1, IDS, WEIGHTS)
    assert dropped.tolist() == [[False, False, False, False], [True, False, False, False]]


def test_host_aware_without_a_host_tier_is_the_gpu_rule(skip, monkeypatch):
    monkeypatch.setattr(route_skip, "_HOST_AWARE", True)
    _, _, dropped = skip.apply(_cache({1: [2, 5]}), 1, IDS, WEIGHTS)
    assert dropped.tolist() == [[False, False, False, True], [True, False, False, False]]


def test_weight_only_drops_hits_too(skip, monkeypatch):
    monkeypatch.setattr(route_skip, "_MISS_ONLY", False)
    _, _, dropped = skip.apply(_cache({1: [2, 5]}), 1, IDS, WEIGHTS)
    assert dropped.tolist() == [[False, False, False, True], [True, False, False, True]]


def test_the_top_route_is_never_dropped_even_when_every_route_is_small(skip, monkeypatch):
    monkeypatch.setattr(route_skip, "_SKIP", 0.5)
    _, _, dropped = skip.apply(_cache({}), 1, IDS[:1], torch.full((1, 4), 0.25))
    assert dropped.tolist() == [[False, True, True, True]]


def test_threshold_is_a_share_of_the_total_weight(skip):
    # the same shape scaled by 2.5 (GLM-style routed scaling) drops the same routes
    assert torch.equal(skip.apply(_cache({}), 1, IDS, WEIGHTS)[2], skip.apply(_cache({}), 1, IDS, WEIGHTS * 2.5)[2])


def test_prefill_sized_batches_are_untouched(skip):
    assert skip.apply(_cache({}), 1, torch.zeros(9, 4, dtype=torch.int32), torch.rand(9, 4)) is None


def test_a_dropped_route_repeats_the_top_expert_with_zero_weight(skip):
    ids, weights, dropped = skip.apply(_cache({1: [2, 5]}), 1, IDS, WEIGHTS)
    assert ids.tolist() == [[2, 5, 7, 2], [2, 2, 11, 5]]
    assert weights[dropped].eq(0).all() and torch.equal(weights[~dropped], WEIGHTS[~dropped])
    assert IDS.tolist() == [[2, 5, 7, 9], [3, 2, 11, 5]]  # the router's tensors are left alone


def test_renorm_restores_the_weight_sum(skip, monkeypatch):
    monkeypatch.setattr(route_skip, "_RENORM", True)
    _, weights, dropped = skip.apply(_cache({}), 1, IDS, WEIGHTS)
    assert torch.allclose(weights.sum(dim=1), WEIGHTS.sum(dim=1))
    assert weights[dropped].eq(0).all()


def test_dropped_routes_become_inactive_after_the_cache_lookup(skip):
    _, _, dropped = skip.apply(_cache({1: [2, 5]}), 1, IDS, WEIGHTS)
    slots = torch.tensor([[0, 1, 4, 0], [0, 0, 5, 1]], dtype=torch.int32)
    assert skip.deactivate(slots.clone(), dropped, -1).tolist() == [[0, 1, 4, -1], [-1, 0, 5, 1]]
    assert skip.deactivate(slots.clone(), dropped, 0).tolist() == [[0, 1, 4, 0], [0, 0, 5, 1]]


def test_counts_accumulate_only_with_stats_on(skip):
    cache = _cache({}, stats=True)
    skip.apply(cache, 1, IDS, WEIGHTS)
    assert skip.take_stats(cache) == (3, 8)
    assert skip.take_stats(cache) == (0, 0)
    cache.collect_stats = False
    skip.apply(cache, 1, IDS, WEIGHTS)
    assert skip.take_stats(cache) == (0, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel needs a GPU")
@pytest.mark.parametrize("miss_only", [True, False])
@pytest.mark.parametrize("renorm", [False, True])
@pytest.mark.parametrize("host_aware", [False, True])
def test_the_kernel_matches_the_torch_reference(skip, monkeypatch, miss_only, renorm, host_aware):
    monkeypatch.setattr(route_skip, "_HOST_AWARE", host_aware)
    monkeypatch.setattr(route_skip, "_MISS_ONLY", miss_only)
    monkeypatch.setattr(route_skip, "_RENORM", renorm)
    monkeypatch.setattr(route_skip, "_SKIP", 0.12)
    gen = torch.Generator().manual_seed(0)
    experts, layers = 64, 3
    for rows, k in [(1, 8), (4, 10), (8, 6), (3, 8)]:
        resident = {layer: torch.randperm(experts, generator=gen)[:20].tolist() for layer in range(layers)}
        held = {layer: torch.randperm(experts, generator=gen)[:30].tolist() for layer in range(layers)}
        cpu = _cache(resident, layers, experts, stats=True, host=held)
        gpu = _cache(resident, layers, experts, stats=True, device="cuda", host=held)
        ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(rows)]).to(torch.int32)
        weights = torch.softmax(torch.randn(rows, k, generator=gen) * 2, dim=1)
        if rows == 3:
            ids[2] = -1  # a padded row of a graph batch keeps everything
            weights[2] = 0
        for layer in range(layers):
            want = route_skip.apply(cpu, layer, ids, weights)
            got = route_skip.apply(gpu, layer, ids.cuda(), weights.cuda())
            assert torch.equal(got[0].cpu(), want[0])
            assert torch.allclose(got[1].cpu(), want[1])
            assert torch.equal(got[2].cpu().bool(), want[2])
            slots = torch.randint(0, 20, ids.shape, dtype=torch.int32)
            assert torch.equal(
                route_skip.deactivate(slots.cuda(), got[2], -1).cpu(), route_skip.deactivate(slots.clone(), want[2], -1)
            )
        assert route_skip.take_stats(gpu) == route_skip.take_stats(cpu)


@pytest.mark.parametrize("bias", ["FT_ROUTE_BIAS", "FT_ROUTE_BIAS_PREFILL", "FT_ROUTE_BIAS_HOST"])
def test_skip_stacks_with_bias(monkeypatch, bias):
    monkeypatch.setenv("FT_ROUTE_SKIP", "0.3")
    monkeypatch.setenv(bias, "0.5")
    importlib.reload(route_bias)
    try:
        importlib.reload(route_skip)
        assert route_skip.enabled() and route_bias.active()
        cache = _cache({0: [2]}, host={0: [3]})
        experts = SimpleNamespace(layer_id=0, offload_cache=cache)
        rows = 9 if bias == "FT_ROUTE_BIAS_PREFILL" else 1
        assert route_bias.selection_bias(experts, rows, IDS.device).max() == 0.5
        assert route_skip.apply(cache, 0, IDS, WEIGHTS) is not None
        with route_bias.exact_routing():
            assert not route_bias.active()
            assert route_bias.selection_bias(experts, rows, IDS.device) is None
            assert route_skip.apply(cache, 0, IDS, WEIGHTS) is None
        assert route_bias.active()
        assert route_skip.apply(cache, 0, IDS, WEIGHTS) is not None
    finally:
        monkeypatch.undo()
        importlib.reload(route_bias)
        importlib.reload(route_skip)


@pytest.mark.parametrize("ratio", ["1.5", "-0.1"])
def test_ratio_must_be_in_unit_interval(monkeypatch, ratio):
    monkeypatch.setenv("FT_ROUTE_SKIP", ratio)
    try:
        with pytest.raises(ValueError, match="expected a ratio"):
            importlib.reload(route_skip)
    finally:
        monkeypatch.undo()
        importlib.reload(route_skip)


# ---- FT_ROUTE_SKIP_WINDOW: one decision over the batch's rows (an MTP verify) --------------------------------------------------

@pytest.fixture
def window(skip, monkeypatch):
    def set_window(rank=0):
        monkeypatch.setattr(route_skip, "_WINDOW", True)
        monkeypatch.setattr(route_skip, "_WINDOW_RANK", rank)
        return route_skip

    return set_window


def test_window_restores_a_dropped_route_whose_expert_another_row_keeps(window):
    window()
    # row 0 drops expert 9 (0.05) and row 1 keeps it (its 0.30 is above the share); expert 7 is dropped by row 0 only
    ids = torch.tensor([[2, 5, 7, 9], [3, 9, 11, 4]], dtype=torch.int32)
    w = torch.tensor([[0.50, 0.40, 0.05, 0.05], [0.40, 0.30, 0.20, 0.10]])
    cache = _cache({}, stats=True)
    out_ids, out_w, skipped = route_skip.apply(cache, 1, ids, w)
    assert skipped.tolist() == [[False, False, True, False], [False, False, False, True]]
    assert out_ids[0].tolist() == [2, 5, 2, 9] and out_w[0, 3] == pytest.approx(0.05)
    assert route_skip.take_stats(cache) == (2, 8)
    assert route_skip.take_window_stats(cache) == (1, 0)


def test_without_the_window_each_row_decides_alone(skip):
    ids = torch.tensor([[2, 5, 7, 9], [3, 9, 11, 4]], dtype=torch.int32)
    w = torch.tensor([[0.50, 0.40, 0.05, 0.05], [0.40, 0.30, 0.20, 0.10]])
    _, _, skipped = route_skip.apply(_cache({}), 1, ids, w)
    assert skipped[0].tolist() == [False, False, True, True]
    assert route_skip.take_window_stats(_cache({})) is None


def test_tail_rank_drops_a_missing_expert_every_row_ranks_low(window):
    window(rank=2)
    # every weight is above the 0.12 share, so only the tail rule drops. Expert 8 is rank 2 in row 0 and rank 3 in row 1: dropped
    # in both. Expert 3 is rank 2 in row 1: dropped. Expert 6 is rank 1 in both: kept. Expert 4 (rank 3) is resident: kept.
    ids = torch.tensor([[1, 6, 8, 4], [2, 6, 3, 8]], dtype=torch.int32)
    w = torch.tensor([[0.40, 0.25, 0.20, 0.15], [0.35, 0.30, 0.20, 0.15]])
    cache = _cache({1: [4]}, stats=True)
    _, out_w, skipped = route_skip.apply(cache, 1, ids, w)
    assert skipped.tolist() == [[False, False, True, False], [False, False, True, True]]
    assert out_w[0, 2] == 0 and out_w[1, 2] == 0 and out_w[1, 3] == 0
    route_skip.take_stats(cache)
    assert route_skip.take_window_stats(cache) == (0, 3)
    # a tail expert some row ranks above the line is kept everywhere
    ids2 = torch.tensor([[1, 6, 8, 4], [8, 6, 3, 2]], dtype=torch.int32)
    _, _, skipped = route_skip.apply(cache, 1, ids2, w)
    assert skipped.tolist() == [[False, False, False, False], [False, False, True, True]]


def test_tail_rank_never_drops_a_token_top_route(window):
    window(rank=1)
    ids = torch.tensor([[7, 1, 2]], dtype=torch.int32)
    w = torch.tensor([[0.5, 0.3, 0.2]])
    _, _, skipped = route_skip.apply(_cache({}), 1, ids, w)
    assert skipped.tolist() == [[False, True, True]]


def test_renorm_turns_the_window_off(window, monkeypatch):
    window()
    monkeypatch.setattr(route_skip, "_RENORM", True)
    ids = torch.tensor([[2, 5, 7, 9], [3, 9, 11, 4]], dtype=torch.int32)
    w = torch.tensor([[0.50, 0.40, 0.05, 0.05], [0.40, 0.30, 0.20, 0.10]])
    _, _, skipped = route_skip.apply(_cache({}), 1, ids, w)
    assert skipped[0].tolist() == [False, False, True, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel needs a GPU")
@pytest.mark.parametrize("miss_only", [True, False])
@pytest.mark.parametrize("host_aware", [False, True])
@pytest.mark.parametrize("rank", [0, 7, 3])
def test_the_window_kernel_matches_the_torch_reference(window, monkeypatch, miss_only, host_aware, rank):
    window(rank)
    monkeypatch.setattr(route_skip, "_HOST_AWARE", host_aware)
    monkeypatch.setattr(route_skip, "_MISS_ONLY", miss_only)
    gen = torch.Generator().manual_seed(1)
    experts, layers = 24, 3  # few experts, so rows share them often
    for rows, k in [(1, 8), (4, 10), (5, 10), (8, 6), (3, 8), (2, 10)]:
        resident = {layer: torch.randperm(experts, generator=gen)[:8].tolist() for layer in range(layers)}
        held = {layer: torch.randperm(experts, generator=gen)[:12].tolist() for layer in range(layers)}
        cpu = _cache(resident, layers, experts, stats=True, host=held)
        gpu = _cache(resident, layers, experts, stats=True, device="cuda", host=held)
        ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(rows)]).to(torch.int32)
        weights = torch.softmax(torch.randn(rows, k, generator=gen) * 2, dim=1)
        if rows == 3:
            ids[2] = -1  # a padded row of a graph batch keeps everything
            weights[2] = 0
        for layer in range(layers):
            want = route_skip.apply(cpu, layer, ids, weights)
            got = route_skip.apply(gpu, layer, ids.cuda(), weights.cuda())
            assert torch.equal(got[2].cpu().bool(), want[2]), (rows, k, layer)
            assert torch.equal(got[0].cpu(), want[0])
            assert torch.allclose(got[1].cpu(), want[1])
        assert route_skip.take_stats(gpu) == route_skip.take_stats(cpu)
        assert route_skip.take_window_stats(gpu) == route_skip.take_window_stats(cpu)
