"""The opt-in cache / copy-plan / probe traces: off they write nothing, on they write the schema the offline replay tools read."""

import importlib
import json
from types import SimpleNamespace

import pytest
import torch
from flashlib.kernels.slot_cache import N_STATS, Stat

from freetoken.moe import cache_probe, cache_trace, copy_plan_trace


def _cache():
    """Two layers in two pools of 2 slots each; staging buffer 0 borrows slots 0-1, buffer 1 slots 1-2."""
    return SimpleNamespace(
        num_layers=2,
        num_experts=4,
        cache_size=4,
        bank_schema=("gate_up", "down"),
        banks=[(None, torch.zeros(64, dtype=torch.uint8)), (None, torch.zeros(32, dtype=torch.uint8))],
        layer_layout=[0, 1],
        pool_of_layer=[0, 1],
        pool_sizes=[2, 2],
        _row_bytes=[[10, 5], [6, 2]],
        _inval=[slice(0, 2), torch.tensor([1, 2])],
        _copy_dst_ptrs_pool=[torch.tensor([100, 200]), torch.tensor([300, 400])],
        _copy_src_ptrs=[torch.tensor([1, 2]), torch.tensor([3, 4])],
        _copy_feat_bytes=[torch.tensor([10, 5]), torch.tensor([6, 2])],
        device=torch.device("cpu"),
        id_of_slot=torch.tensor([1, -1, 6, -1], dtype=torch.int32),
        slot_for_id=torch.tensor([[-1, 0, -1, -1], [-1, -1, 0, -1]], dtype=torch.int32),
        lru_stats=torch.zeros((2, N_STATS), dtype=torch.int64),
        collect_stats=False,
    )


@pytest.fixture
def load(tmp_path, monkeypatch):
    mods = []

    def _load(mod, enabled):
        path = tmp_path / f"{mod.__name__.rsplit('.', 1)[-1]}.jsonl"
        env = getattr(mod, "TRACE_ENV", None) or mod.PROBE_ENV
        monkeypatch.setenv(env, str(path) if enabled else "")
        mods.append(importlib.reload(mod))
        return path

    yield _load
    for mod in mods:
        mod._close()
        monkeypatch.undo()
        importlib.reload(mod)


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_disabled_traces_write_nothing(load):
    paths = [load(m, False) for m in (cache_trace, copy_plan_trace, cache_probe)]
    cache = _cache()
    cache_trace.record(cache, 0, [1], [True])
    cache_trace.record_invalidate(cache, 0, [3])
    copy_plan_trace.record_counts(cache, 0, "prefill_stage", gpu=1)
    cache_probe.prefill_begin(cache)
    assert not any(p.exists() for p in paths) and not cache.collect_stats


def test_cache_and_copy_plan_traces_write_one_header_per_cache(load):
    trace, plans = load(cache_trace, True), load(copy_plan_trace, True)
    cache = _cache()
    cache_trace.record(cache, 0, [1, 2], [True, False])
    cache_trace.record(cache, 1, [3], [False])
    cache_trace.record(cache, 0, [1], [True])
    cache_trace.record_invalidate(cache, 0, [1])
    rows = _rows(trace)
    assert [r["kind"] for r in rows] == ["header", "call", "call", "call", "invalidate"]
    assert rows[0]["pools"] == [{"slots": 2, "layers": [0], "nbytes": 15}, {"slots": 2, "layers": [1], "nbytes": 8}]
    assert [r["forward"] for r in rows[1:4]] == [0, 0, 1] and rows[1]["hit"] == [1, 0]

    copy_plan_trace.record_plan(cache, 1, "decode", torch.tensor([1, 0, 9]), torch.tensor([3, 2, 9]), torch.tensor([2]))
    copy_plan_trace.record_counts(cache, 0, "prefill_stage", gpu=1, hit=2, staged=0)
    rows = _rows(plans)
    assert [r["kind"] for r in rows] == ["header", "plan", "counts"]
    assert rows[0]["layers"][1] == {"pool": 1, "dst_ptrs": [300, 400], "src_ptrs": [3, 4], "feat": [6, 2]}
    assert (rows[1]["n"], rows[1]["dst"], rows[1]["src"]) == (2, [1, 0], [3, 2])


def test_probe_counts_the_destroyed_experts_and_their_return(load):
    path = load(cache_probe, True)
    cache = _cache()
    cache_probe.prefill_begin(cache)
    assert cache.collect_stats
    cache.lru_stats[1, Stat.MISS] = 3
    cache_probe.step(cache, SimpleNamespace(is_prefill=False, reqs=[], size=1, spec=None))
    rows = _rows(path)
    assert [r["kind"] for r in rows] == ["geometry", "prefill", "step"]
    # borrowed slots 0-2; slots 0 (expert 1 of layer 0) and 2 (expert 2 of layer 1) were occupied
    assert rows[0]["borrowed_union_slots"] == 3 and rows[0]["borrowed_union_bytes"] == 15 + 15 + 8
    assert (rows[1]["occupied_slots"], rows[1]["occupied_bytes"], rows[1]["occupied_layers"]) == (2, 23, {"0": 1, "1": 1})
    assert (rows[2]["miss"], rows[2]["bytes"]) == ([0, 3], 24)
    assert rows[2]["destroyed"] == 2 and rows[2]["destroyed_resident"] == 2
