"""Host-RAM tier for QSA K/V pages (kvcache/qsa_tier.py, FT_QSA_KV_TIER_MB)."""

from __future__ import annotations

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (pinned zero-copy copies)")



@pytest.fixture(autouse=True, params=["fused", "torch"])
def _path(request, monkeypatch):
    monkeypatch.setenv("FT_QSA_KV_TIER_TORCH", "1" if request.param == "torch" else "0")


PAGE, HEADS, HALF = 64, 2, 16  # small head_dim 32: K/V rows of 64 * 2 * 16 bytes, metadata rows of 64 * 2 * 2


def _tier(layers=3, pages=9, slots=12):
    from freetoken.kvcache.qsa_tier import QSAKVTier

    g = torch.Generator().manual_seed(0)
    host = {
        "k": torch.randint(0, 255, (layers, pages, PAGE, HEADS, HALF), generator=g, dtype=torch.uint8).pin_memory(),
        "v": torch.randint(0, 255, (layers, pages, PAGE, HEADS, HALF), generator=g, dtype=torch.uint8).pin_memory(),
        "k_scale": torch.randn(layers, pages, PAGE, HEADS, generator=g).half().pin_memory(),
        "v_scale": torch.randn(layers, pages, PAGE, HEADS, generator=g).half().pin_memory(),
        "v_zero": torch.randn(layers, pages, PAGE, HEADS, generator=g).half().pin_memory(),
    }
    return QSAKVTier(host, slots, layers, pages, torch.device("cuda")), host


def _check_resident(tier, host, layer, pages):
    for p in pages:
        s = int(tier.slot_of_id[layer * tier.num_pages + p])
        assert s >= 0, f"page {p} of layer {layer} not resident"
        for name, t in host.items():
            assert torch.equal(tier.cache[name][s].cpu(), t[layer, p]), (name, layer, p)


def test_prepare_fetches_selected_and_written_pages_and_remaps():
    tier, host = _tier()
    # two requests: req 0 owns pages [4, 2, 7], req 1 owns [5, 1]
    bt = torch.tensor([[4, 2, 7], [5, 1, 0]], dtype=torch.int32, device="cuda")
    # row 0 (req 0) selects tokens on its 1st and 3rd page, row 1 (req 1) on its 2nd; -1 pads
    idx = torch.tensor([[3, 130, -1, -1], [70, 71, 64, -1]], dtype=torch.int32, device="cuda")
    t2r = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    out_loc = torch.tensor([7 * PAGE + 10, 1 * PAGE + 9], dtype=torch.int64, device="cuda")
    bt_c, loc_c = tier.prepare(1, idx, bt, t2r, out_loc, PAGE)
    torch.cuda.synchronize()
    _check_resident(tier, host, 1, [4, 7, 1])
    slot = lambda p: int(tier.slot_of_id[1 * tier.num_pages + p])
    assert int(bt_c[0, 0]) == slot(4) and int(bt_c[0, 2]) == slot(7) and int(bt_c[1, 1]) == slot(1)
    assert loc_c.tolist() == [slot(7) * PAGE + 10, slot(1) * PAGE + 9]
    assert int(tier.slot_of_id[1 * tier.num_pages + 2]) == -1  # page 2 of req 0 was not selected


def test_lru_evicts_across_layers_and_refetches_correct_contents():
    tier, host = _tier(layers=3, pages=9, slots=10)
    t2r = torch.zeros(1, dtype=torch.int32, device="cuda")
    bt = torch.arange(9, dtype=torch.int32, device="cuda").view(1, 9)
    every = torch.arange(0, 9 * PAGE, PAGE, dtype=torch.int32, device="cuda").view(1, 9)  # one token on each page
    out = torch.tensor([0], dtype=torch.int64, device="cuda")
    for layer in (0, 1, 2, 0):  # 9 pages per layer through a 10-slot cache: every layer evicts the previous one
        tier.prepare(layer, every, bt, t2r, out, PAGE)
        torch.cuda.synchronize()
        _check_resident(tier, host, layer, range(9))


def test_write_through_updates_host_and_invalidate_forces_refetch():
    tier, host = _tier()
    bt = torch.tensor([[3, 6]], dtype=torch.int32, device="cuda")
    t2r = torch.zeros(3, dtype=torch.int32, device="cuda")
    idx = torch.full((3, 2), -1, dtype=torch.int32, device="cuda")
    out_loc = torch.tensor([6 * PAGE + 1, 6 * PAGE + 2, 3 * PAGE], dtype=torch.int64, device="cuda")
    _, loc_c = tier.prepare(2, idx, bt, t2r, out_loc, PAGE)
    s6 = int(tier.slot_of_id[2 * tier.num_pages + 6])
    tier.cache["k"][s6, 1].fill_(17)  # what the store kernel would do
    tier.cache["v_zero"][s6, 2].fill_(3.0)
    tier.write_through(2, out_loc, loc_c, PAGE)
    torch.cuda.synchronize()
    assert torch.all(host["k"][2, 6, 1] == 17) and torch.all(host["v_zero"][2, 6, 2] == 3.0)
    # a host-side rewrite (durable restore) followed by invalidate: the next prepare must fetch the new bytes
    host["k"][2, 6].fill_(99)
    tier.invalidate_pages(torch.tensor([6]))
    assert int(tier.slot_of_id[2 * tier.num_pages + 6]) == -1
    tier.prepare(2, idx, bt, t2r, out_loc, PAGE)
    torch.cuda.synchronize()
    _check_resident(tier, host, 2, [6, 3])


def test_captured_graph_survives_write_plan_growth():
    """Decode graphs bake in the plan buffers' device pointers: after an eager prefill chunk past the initial size
    grows them, a graph captured before the growth must neither write into memory the tier gave back nor lose its
    host writes."""
    if os.environ.get("FT_QSA_KV_TIER_TORCH", "0") == "1":
        pytest.skip("the torch path plans writes with fresh tensors; nothing is baked into graphs")
    tier, host = _tier()
    bt = torch.tensor([[3, 6]], dtype=torch.int32, device="cuda")
    t2r = torch.zeros(1, dtype=torch.int32, device="cuda")
    idx = torch.full((1, 2), -1, dtype=torch.int32, device="cuda")
    out_loc = torch.tensor([6 * PAGE + 1], dtype=torch.int64, device="cuda")
    for _ in range(3):  # warmup: JIT compiles the kernels outside the capture
        _, loc_c = tier.prepare(2, idx, bt, t2r, out_loc, PAGE)
        tier.write_through(2, out_loc, loc_c, PAGE)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, loc_c = tier.prepare(2, idx, bt, t2r, out_loc, PAGE)
        tier.write_through(2, out_loc, loc_c, PAGE)
    plan_size = tier._wsrc.numel()
    # an eager prefill chunk past the initial plan size grows the buffers
    rows = plan_size + 1
    big_out = torch.tensor([(i % 9) * PAGE for i in range(rows)], dtype=torch.int64, device="cuda")
    big_idx = torch.full((rows, 2), -1, dtype=torch.int32, device="cuda")
    big_t2r = torch.zeros(rows, dtype=torch.int32, device="cuda")
    tier.prepare(2, big_idx, bt, big_t2r, big_out, PAGE)
    torch.cuda.synchronize()
    assert tier._wsrc.numel() > plan_size
    # same-size requests get back any block the growth freed; a replay that still writes its plan there would
    # overwrite these sentinels
    sentinels = [torch.full((plan_size,), -7, dtype=torch.int32, device="cuda") for _ in range(8)]
    s6 = int(tier.slot_of_id[2 * tier.num_pages + 6])
    tier.cache["k"][s6, 1].fill_(17)
    graph.replay()
    torch.cuda.synchronize()
    assert all(bool(torch.all(t == -7)) for t in sentinels), "the captured graph wrote into freed plan buffers"
    assert torch.all(host["k"][2, 6, 1] == 17)


def test_kv_cost_moves_kv_pages_off_the_gpu(monkeypatch):
    from types import SimpleNamespace

    from freetoken.attention import AttnType
    from freetoken.kvcache.qsa_pool import QSAKVCache

    spec = SimpleNamespace(is_swa=False, num_kv_heads=2, head_dim=256, num_layers=11, mla=False, attn_type=AttnType.QSA,
                           index_head_dim=128, num_index_layers=11, index_ratio=4)
    config = SimpleNamespace(
        max_running_req=2, speculative_algorithm=None, page_size=64, kv_cache_dtype="turboquant_4bit_nc", dtype=torch.float16,
        tp_info=SimpleNamespace(size=1), model_config=SimpleNamespace(kv_cache_group_specs=lambda: [spec], model_is_mrope=False),
    )
    monkeypatch.delenv("FT_QSA_KV_TIER_MB", raising=False)
    page, fixed, _, _ = QSAKVCache.kv_cost(config)
    monkeypatch.setenv("FT_QSA_KV_TIER_MB", "640")
    page_t, fixed_t, _, _ = QSAKVCache.kv_cost(config)
    assert page - page_t == 64 * (256 + 6) * 2 * 11  # the K/V codes and metadata of a page, every layer
    assert fixed_t - fixed == 640 << 20


def test_fused_admission_keeps_a_page_set_resident_under_churn():
    """Random page sets through a small cache: after every prepare, each needed page is resident with its host bytes,
    and the maps stay a bijection (the ring never hands out a slot this step already uses)."""
    tier, host = _tier(layers=4, pages=16, slots=24)
    g = torch.Generator().manual_seed(1)
    bt = torch.randperm(16, generator=g).to(torch.int32).view(1, 16).cuda()
    t2r = torch.zeros(2, dtype=torch.int32, device="cuda")
    for step in range(40):
        layer = step % 4
        idx = torch.randint(-1, 16 * PAGE, (2, 12), generator=g).to(torch.int32).cuda()
        out = torch.tensor([int(bt[0, step % 16]) * PAGE + 5], dtype=torch.int64, device="cuda")
        bt_c, loc_c = tier.prepare(layer, idx, bt, t2r, out, PAGE)
        torch.cuda.synchronize()
        cols = sorted({int(i) // PAGE for i in idx.flatten().tolist() if i >= 0})
        need = {int(bt[0, c]) for c in cols} | {int(out[0]) // PAGE}
        _check_resident(tier, host, layer, need)
        for c in cols:
            assert int(bt_c[0, c]) == int(tier.slot_of_id[layer * 16 + int(bt[0, c])])
        sid = tier.slot_of_id[:-1].cpu()
        live = sid[sid >= 0]
        assert live.unique().numel() == live.numel()
        ios = tier.id_of_slot[:-1].cpu()
        for i in torch.nonzero(sid >= 0).flatten().tolist():
            assert int(ios[sid[i]]) == i
