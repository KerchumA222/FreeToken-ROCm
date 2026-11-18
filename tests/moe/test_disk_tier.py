"""The MoE disk tier (--moe-disk-tier): GGUF experts read from their files into a bounded pinned host cache.

Factuality only: every expert row the tier hands to the GPU must be byte-identical to the row the complete-bank loader builds, through
pool hits, misses, evictions, prefill staging and mixed per-layer ggml types; and a real model must decode the same greedy tokens with the
tier on (and a host cache forced tiny) as with every expert in host RAM."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from freetoken.distributed import set_tp_info, try_get_tp_info

_ALIGN = 32
Q4_0, Q8_0 = 2, 8
E, H, I, TOP_K = 8, 64, 32, 3


def _init_tp():
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, value) -> bytes:
    if isinstance(value, str):
        return _str(key) + struct.pack("<I", 8) + _str(value)
    return _str(key) + struct.pack("<IH", 2, value)  # u16


def _write_gguf(path, kv: dict, tensors) -> None:
    """A minimal GGUF v3 writer: ``tensors`` are (name, ggml type, ne in ggml order, packed bytes)."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(_kv(k, v) for k, v in kv.items())
    infos, data = b"", b""
    for name, ggml_type, ne, raw in tensors:
        data += b"\0" * (-len(data) % _ALIGN)
        infos += _str(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", n) for n in ne) + struct.pack("<IQ", ggml_type, len(data))
        data += raw
    body = head + infos
    with open(path, "wb") as f:
        f.write(body + b"\0" * (-len(body) % _ALIGN) + data)


def _rows(ggml_type: int, rows: int, k: int, rng) -> bytes:
    """Random blocks with finite fp16 scales."""
    block = {Q4_0: 18, Q8_0: 34}[ggml_type]
    raw = rng.integers(0, 256, (rows, k // 32, block), dtype=np.uint8)
    raw[..., :2] = np.array([np.float16(rng.uniform(0.01, 1.0)).view(np.uint16)], dtype=np.uint16).view(np.uint8)
    return raw.tobytes()


def _clear_caches():
    from freetoken.models.gguf import reader

    for fn in (reader._reader, reader.load_gguf_metadata, reader.gguf_split_paths, reader.gguf_tensor_index):
        fn.cache_clear()


@pytest.fixture
def expert_gguf(tmp_path):
    """Three MoE layers split over two files, layer 1 in Q4_0 and the others in Q8_0; returns the path of split 1 and the layer count."""
    rng = np.random.default_rng(0)
    types = [Q8_0, Q4_0, Q8_0]
    per_split: dict[int, list] = {1: [], 2: []}
    for layer, t in enumerate(types):
        split = 1 if layer < 2 else 2
        per_split[split] += [
            (f"blk.{layer}.ffn_gate_exps.weight", t, (H, I, E), _rows(t, E * I, H, rng)),
            (f"blk.{layer}.ffn_up_exps.weight", t, (H, I, E), _rows(t, E * I, H, rng)),
            (f"blk.{layer}.ffn_down_exps.weight", t, (I, H, E), _rows(t, E * H, I, rng)),
        ]
    paths = []
    for no in (1, 2):
        path = str(tmp_path / f"m-{no:05d}-of-00002.gguf")
        _write_gguf(path, {"general.architecture": "qwen35moe", "split.no": no - 1, "split.count": 2}, per_split[no])
        paths.append(path)
    _clear_caches()
    yield paths[0], len(types)
    _clear_caches()


def _resident(path: str, layers: int):
    from freetoken.models.gguf.experts import load_gguf_expert_banks

    return load_gguf_expert_banks(path, layers, device=torch.device("cpu"))


@pytest.mark.parametrize("io_mode", ["direct", "buffered"])
def test_store_reads_the_rows_the_bank_loader_builds(expert_gguf, io_mode):
    from freetoken.moe.disk_tier import GgufExpertStore

    path, layers = expert_gguf
    banks = _resident(path, layers)
    store = GgufExpertStore(path, layers, io_mode=io_mode)
    try:
        # layer 2 lives in split 2: its parts must address that file
        assert {p.path for p in store.parts["down"][2]} == {path.replace("00001-of", "00002-of")}
        for bank in ("gate_up", "down"):
            for layer in range(layers):
                ref = banks.sources[bank][layer]
                assert store.expert_bytes(bank, layer) == ref[0].numel()
                for e in range(E):
                    dst = np.full(ref[0].numel(), 0xAB, dtype=np.uint8)
                    store.read_expert(bank, layer, e, dst)
                    assert np.array_equal(dst, ref[e].numpy().reshape(-1)), (bank, layer, e)
    finally:
        store.close()


def test_disk_tier_meta_banks_match_the_loaded_banks(expert_gguf):
    from freetoken.models.gguf.experts import load_gguf_expert_banks

    path, layers = expert_gguf
    meta, ref = load_gguf_expert_banks(path, layers, on_disk=True), _resident(path, layers)
    assert meta.on_disk and not ref.on_disk
    assert (meta.layer_tags, meta.row_tail_bytes) == (ref.layer_tags, ref.row_tail_bytes)
    for bank in ("gate_up", "down"):
        for m, r in zip(meta.sources[bank], ref.sources[bank]):
            assert m.is_meta and (m.shape, m.dtype) == (r.shape, r.dtype)


def test_dense_prefix_offset_selects_the_matching_gguf_expert_blocks(expert_gguf):
    from freetoken.models.gguf.experts import load_gguf_expert_banks
    from freetoken.moe.disk_tier import GgufExpertStore

    path, _ = expert_gguf
    offset_banks = load_gguf_expert_banks(path, 2, first_layer=1, device=torch.device("cpu"))
    block1 = load_gguf_expert_banks(path, 1, first_layer=1, device=torch.device("cpu"))
    block2 = load_gguf_expert_banks(path, 1, first_layer=2, device=torch.device("cpu"))
    for bank in ("gate_up", "down"):
        assert torch.equal(offset_banks.sources[bank][0], block1.sources[bank][0])
        assert torch.equal(offset_banks.sources[bank][1], block2.sources[bank][0])

    store = GgufExpertStore(path, 2, first_layer=1, io_mode="buffered")
    try:
        for layer, reference in enumerate((block1, block2), start=0):
            for bank in ("gate_up", "down"):
                for expert in range(E):
                    row = reference.sources[bank][0][expert].contiguous().view(torch.uint8).numpy().reshape(-1)
                    actual = np.empty_like(row)
                    store.read_expert(bank, layer, expert, actual)
                    assert np.array_equal(actual, row), (bank, layer, expert)
    finally:
        store.close()


@pytest.mark.parametrize("on_disk", [False, True])
def test_expert_bank_dispatch_passes_the_dense_prefix_offset(monkeypatch, on_disk):
    from types import SimpleNamespace

    from freetoken.layers.quantization import QuantKind
    from freetoken.moe import expert_banks

    calls = []
    monkeypatch.setattr(
        "freetoken.models.gguf.experts.load_gguf_expert_banks",
        lambda *args, **kwargs: calls.append((args, kwargs)) or "loaded",
    )
    config = SimpleNamespace(num_moe_layers=2, first_k_dense_replace=1)
    method = SimpleNamespace(kind=QuantKind.GGUF)
    loaded = expert_banks.load_expert_banks(
        "synthetic.gguf",
        config,
        method=method,
        device=torch.device("cpu"),
        dummy=not on_disk,
        parallel=False,
        on_disk=on_disk,
    )
    assert loaded == "loaded"
    assert calls[0][1]["first_layer"] == 1


def _tier(path: str, layers: int, capacities, workers: int = 4):
    from freetoken.moe.disk_tier import GgufExpertStore, HostExpertTier
    from freetoken.moe.offload_cache import bank_layouts

    meta = _meta(path, layers)
    keys = bank_layouts(meta.sources, meta.layer_tags)
    unique = list(dict.fromkeys(keys))
    store = GgufExpertStore(path, layers, io_mode="buffered")
    return HostExpertTier(
        store, E, ("gate_up", "down"), [k for _, k in unique], [unique.index(k) for k in keys], capacities, pin=False, workers=workers
    )


def _meta(path: str, layers: int):
    from freetoken.models.gguf.experts import load_gguf_expert_banks

    return load_gguf_expert_banks(path, layers, on_disk=True)


def test_host_tier_lru_serves_exact_rows_through_evictions(expert_gguf):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    tier = _tier(path, layers, [TOP_K, TOP_K])  # pools of the Q8_0 layers (0, 2) and the Q4_0 layer (1), one step's worth each
    rng = np.random.default_rng(1)
    try:
        for _ in range(60):
            for layer in range(layers):
                experts = rng.choice(E, TOP_K, replace=False).tolist()
                slots = tier.ensure(layer, experts)
                assert len(set(slots)) == TOP_K
                for e, s in zip(experts, slots):
                    for k, bank in enumerate(("gate_up", "down")):
                        assert torch.equal(tier.pool(layer, k)[s], ref[bank][layer][e]), (layer, e, s)
        assert tier.misses > 0 and tier.hits > 0
        # a repeated step is all hits and keeps its slots
        again = tier.ensure(0, [1, 2, 3])
        before = tier.misses
        assert tier.ensure(0, [1, 2, 3]) == again and tier.misses == before
        with pytest.raises(RuntimeError, match="host pool holds"):
            tier.ensure(1, [0, 1, 2, 3])
    finally:
        tier.close()


def test_host_tier_prewarm_starts_with_the_preferred_experts(expert_gguf, monkeypatch, tmp_path):
    from freetoken.moe import route_bias

    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    favoured = {0: [E - 1, E - 3], 1: [E - 2]}
    prefer = tmp_path / "prefer.json"
    prefer.write_text('{"layers": {"0": %s, "1": %s}}' % (favoured[0], favoured[1]))
    monkeypatch.setattr(route_bias, "_PREFER_MAP", str(prefer))
    route_bias.preferred_experts.cache_clear()
    tier = _tier(path, layers, [2 * E, 4])  # layer 1 has room for four experts: the favoured one, then the first three
    try:
        tier.prewarm()
        held = {layer: [e for e in range(E) if tier.slot_of(layer, e) >= 0] for layer in range(layers)}
        assert held[1] == sorted([E - 2, 0, 1, 2])
        assert E - 1 in held[0] and E - 3 in held[0]
        for layer in (0, 1):
            for e in favoured[layer]:
                for k, bank in enumerate(("gate_up", "down")):
                    assert torch.equal(tier.pool(layer, k)[tier.slot_of(layer, e)], ref[bank][layer][e])
    finally:
        tier.close()
        route_bias.preferred_experts.cache_clear()


def test_host_tier_prewarm_fills_the_free_slots_with_exact_rows(expert_gguf):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    tier = _tier(path, layers, [2 * E, 4])  # every expert of layers 0 and 2, four of layer 1
    try:
        assert tier.prewarm() == 2 * E + 4
        for layer in range(layers):
            for e in range(E):
                s = tier.slot_of(layer, e)
                assert (s >= 0) == (layer != 1 or e < 4) and bool(tier.resident[layer, e]) == (s >= 0)
                for k, bank in enumerate(("gate_up", "down")):
                    assert s < 0 or torch.equal(tier.pool(layer, k)[s], ref[bank][layer][e]), (layer, e)
        misses = tier.misses
        tier.ensure(2, list(range(TOP_K)))
        assert tier.misses == misses
    finally:
        tier.close()


def test_host_tier_prefill_stages_misses_without_evicting(expert_gguf):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    tier = _tier(path, layers, [4, 4])
    try:
        warm = tier.ensure(0, [5, 6])
        hits, staged = tier.prefill(0, [0, 1, 5, 6, 7])
        # 5 and 6 are pool hits, two misses fill the free slots, the last one is staged
        assert sorted(e for e, _ in hits) == [0, 1, 5, 6] and staged == [7]
        assert dict(hits)[5] == warm[0] and dict(hits)[6] == warm[1]
        for e, s in hits:
            for k, bank in enumerate(("gate_up", "down")):
                assert torch.equal(tier.pool(0, k)[s], ref[bank][0][e])
        for k, bank in enumerate(("gate_up", "down")):
            assert torch.equal(tier.stage(0, k)[7], ref[bank][0][7])
        # the decode residents survive the prefill
        assert tier.slot_of(0, 5) == warm[0] and tier.slot_of(0, 6) == warm[1]
    finally:
        tier.close()


def test_host_tier_prefetch_serves_exact_rows_and_stays_invisible_to_the_bias(expert_gguf):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    tier = _tier(path, layers, [E, E])
    try:
        assert tier.prefetch(0, [1, 2, 3]) == 3
        tier.drain()
        # read but never demanded: held in a slot, yet the host-residency bias must not see it
        assert all(tier.slot_of(0, e) >= 0 and not bool(tier.resident[0, e]) for e in (1, 2, 3))
        assert all(bool(tier.held[0, e]) for e in (1, 2, 3))  # but the predictor sees them as already read
        before = tier.misses
        slots = tier.ensure(0, [2, 3, 4])
        assert tier.misses == before + 1  # only expert 4 was read on demand
        assert tier.prefetch_hits == 2 and bool(tier.resident[0, 2]) and bool(tier.resident[0, 3]) and not bool(tier.resident[0, 1])
        for e, s in zip([2, 3, 4], slots):
            for k, bank in enumerate(("gate_up", "down")):
                assert torch.equal(tier.pool(0, k)[s], ref[bank][0][e]), e
        assert tier.prefetch(0, [2, 3]) == 0  # resident experts are not read again
    finally:
        tier.close()


def test_host_tier_ensure_waits_for_an_inflight_prefetch_instead_of_rereading(expert_gguf):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    tier = _tier(path, layers, [E, E])
    reads = []
    real = tier.store.read_expert

    def slow(bank, layer, expert, dst):
        reads.append((bank, layer, expert))
        time.sleep(0.05)
        real(bank, layer, expert, dst)

    tier.store.read_expert = slow
    try:
        tier.prefetch(1, [5])
        slots = tier.ensure(1, [5])  # arrives while the read is still running
        assert sorted(r for r in reads if r[2] == 5) == [("down", 1, 5), ("gate_up", 1, 5)]
        for k, bank in enumerate(("gate_up", "down")):
            assert torch.equal(tier.pool(1, k)[slots[0]], ref[bank][1][5])
        assert tier.prefetch_hits == 1
    finally:
        tier.close()


def test_host_tier_prefetch_never_takes_the_slots_the_last_ensure_returned(expert_gguf):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    tier = _tier(path, layers, [TOP_K, TOP_K])  # a pool holds exactly one step's experts
    try:
        slots = tier.ensure(0, [0, 1, 2])
        assert tier.prefetch(0, [3, 4, 5]) == 0  # every slot is the last ensure's: nothing may be evicted for a guess
        tier.drain()
        for e, s in zip([0, 1, 2], slots):
            for k, bank in enumerate(("gate_up", "down")):
                assert torch.equal(tier.pool(0, k)[s], ref[bank][0][e])
        # once a later ensure moves on, unused prefetches are the first victims and are counted as wasted
        tier.ensure(0, [3, 4, 5])
        assert tier.prefetch(0, [6, 7]) == 0
    finally:
        tier.close()


def test_host_tier_unused_prefetches_are_evicted_first(expert_gguf):
    path, layers = expert_gguf
    tier = _tier(path, layers, [E, E])
    try:
        tier.ensure(2, [0, 1])
        tier.ensure(2, [2, 3])  # recent = {2, 3}
        tier.prefetch(2, [4, 5])
        tier.drain()
        tier.ensure(2, [6, 7])  # pool of 8 still has room: nothing evicted yet
        assert tier.prefetch_wasted == 0
        tier.ensure(2, [0, 1, 2, 3, 6, 7])  # pool full of demanded entries plus the two unused prefetches
        tier.ensure(2, [4])  # demand 4: it was prefetched, so it is a hit
        assert tier.prefetch_hits == 1 and tier.prefetch_wasted == 0
        tier.ensure(0, [0])  # layer 0 shares this pool: its new expert needs a slot, and the oldest entry is the unused prefetch of 5
        assert tier.prefetch_wasted == 1 and tier.slot_of(2, 5) < 0
        assert all(tier.slot_of(2, e) >= 0 for e in (0, 1, 2, 3, 4, 6, 7))
    finally:
        tier.close()


def test_host_tier_prefill_drains_prefetches_first(expert_gguf):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    tier = _tier(path, layers, [E, E])
    try:
        tier.prefetch(0, [1, 6])
        hits, staged = tier.prefill(0, [1, 6, 7])
        assert staged == [] and sorted(e for e, _ in hits) == [1, 6, 7]
        for e, s in hits:
            for k, bank in enumerate(("gate_up", "down")):
                assert torch.equal(tier.pool(0, k)[s], ref[bank][0][e])
    finally:
        tier.close()


def test_host_tier_resident_mask_tracks_the_pools(expert_gguf):
    path, layers = expert_gguf
    tier = _tier(path, layers, [TOP_K + 1, TOP_K + 1])
    rng = np.random.default_rng(2)

    def check():
        for layer in range(layers):
            for e in range(E):
                assert bool(tier.resident[layer, e]) == (tier.slot_of(layer, e) >= 0), (layer, e)
                assert bool(tier.held[layer, e]) == bool(tier.resident[layer, e]), (layer, e)

    try:
        check()
        for step in range(40):
            for layer in range(layers):
                experts = rng.choice(E, TOP_K, replace=False).tolist()
                if step % 5 == 4:
                    tier.prefill(layer, experts)
                else:
                    tier.ensure(layer, experts)
                check()
    finally:
        tier.close()


def test_split_host_capacity_follows_layer_counts():
    from freetoken.moe.disk_tier import split_host_capacity

    assert split_host_capacity(3000, [0, 1, 0], [100, 50], 8, 2) == [16, 8]  # capped at the layers' experts
    assert split_host_capacity(600, [0, 1, 0], [100, 50], 64, 2) == [4, 4]
    assert split_host_capacity(1, [0, 1, 0], [100, 50], 64, 3) == [3, 3]
    # the narrow pool is full at 8 slots: the 100 bytes it leaves go to the wide one
    assert split_host_capacity(1500, [0, 1, 0], [100, 50], 8, 1) == [11, 8]


def _cache(path: str, layers: int, host_bytes: int, device: torch.device, cache_size: int):
    from freetoken.moe.disk_tier import GgufExpertStore
    from freetoken.moe.offload_cache import OffloadMoeCache, bank_layouts
    from freetoken.moe.pool_policy import group_layers

    _init_tp()
    meta = _meta(path, layers)
    groups = group_layers("unified", bank_layouts(meta.sources, meta.layer_tags), [1] * layers)
    pool_of_layer = [next(p for p, g in enumerate(groups) if layer in g) for layer in range(layers)]
    sizes = [cache_size] * len(groups)
    cache = OffloadMoeCache(
        num_layers=layers, num_experts=E, cache_size=sum(sizes), device=device, prefill_overlap=False,
        quant_format="gguf", pool_of_layer=pool_of_layer, pool_sizes=sizes,
    )
    cache.attach_disk_tier(GgufExpertStore(path, layers, io_mode="buffered"), host_bytes, TOP_K)
    cache.set_bank_sources(meta.sources, layer_tags=meta.layer_tags, row_tail_bytes=meta.row_tail_bytes)
    return cache


def test_offload_cache_refuses_meta_banks_without_the_tier(expert_gguf):
    from freetoken.moe.offload_cache import OffloadMoeCache

    _init_tp()
    path, layers = expert_gguf
    meta = _meta(path, 1)
    cache = OffloadMoeCache(num_layers=1, num_experts=E, cache_size=2 * E, device=torch.device("cpu"), quant_format="gguf")
    with pytest.raises(ValueError, match="attach_disk_tier"):
        cache.set_bank_sources(meta.sources, layer_tags=meta.layer_tags, row_tail_bytes=meta.row_tail_bytes)
    with pytest.raises(ValueError, match="overlap"):
        OffloadMoeCache(num_layers=1, num_experts=E, cache_size=2 * E, device=torch.device("cpu"), prefill_overlap=True).attach_disk_tier(None, 1, 1)


def _check_prefill(cache, ref, layers: int, rng) -> None:
    for layer in range(layers):
        ids = torch.from_numpy(rng.integers(0, E, (5, TOP_K))).to(torch.int32).to(cache.device)
        views = cache.materialize_routed(layer, ids)
        if cache.device.type == "cuda":
            torch.cuda.synchronize()
        tails = [t for t in cache._pad_bytes[cache.layer_layout[layer]]]
        for e in torch.unique(ids).tolist():
            for (bank, view), tail in zip(zip(("gate_up", "down"), views), tails):
                assert torch.equal(view[e].cpu(), ref[bank][layer][e]), (layer, e, bank)
                if tail and e + 1 < E and e + 1 not in ids:
                    # the next expert's rows are what an MMQ tail of e's last row reads: never stale bytes
                    assert not view[e + 1].view(torch.uint8).reshape(-1)[:tail].any()
        cache.release_prefill_layer(layer)


def test_prefill_stages_the_routed_experts_on_cpu(expert_gguf):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    cache = _cache(path, layers, 1, torch.device("cpu"), 2 * E)
    assert cache.host_tier.capacities == [TOP_K, TOP_K]
    rng = np.random.default_rng(2)
    for _ in range(4):
        _check_prefill(cache, ref, layers, rng)
    assert cache.prefill_hit_rows > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("host_bytes", [1, 1 << 30], ids=["tiny-host-cache", "whole-model-host-cache"])
def test_decode_and_prefill_slots_hold_the_resident_rows(expert_gguf, host_bytes):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    cache = _cache(path, layers, host_bytes, torch.device("cuda"), E + 2)
    rng = np.random.default_rng(3)

    def decode(steps: int, batch: int = 1) -> None:
        for _ in range(steps):
            for layer in range(layers):
                ids = np.stack([rng.choice(E, TOP_K, replace=False) for _ in range(batch)])
                experts = torch.from_numpy(ids).to(torch.int32).cuda()
                cache.ensure_experts(layer, experts)
                cache.copy_missing()
                torch.cuda.synchronize()
                views = cache.pool_bank_views(layer)
                for e, s in zip(ids.reshape(-1).tolist(), experts.reshape(-1).tolist()):
                    for bank, view in zip(("gate_up", "down"), views):
                        assert torch.equal(view[s].cpu(), ref[bank][layer][e]), (layer, e, s)

    decode(30)
    if host_bytes == 1:
        assert cache.host_tier.misses > cache.host_tier.hits
        with pytest.raises(RuntimeError, match="host pool holds"):
            decode(1, batch=4)  # more distinct experts in one step than the pool can hold
    else:
        decode(1, batch=2)
    _check_prefill(cache, ref, layers, rng)
    decode(30)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_lookahead_prefetch_keeps_rows_exact_and_cuts_demand_reads(expert_gguf):
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    rng = np.random.default_rng(5)
    steps = 40
    plan = [[rng.choice(E, TOP_K, replace=False) for _ in range(layers)] for _ in range(steps)]

    def run(predict: bool):
        cache = _cache(path, layers, 1, torch.device("cuda"), E + 2)  # the smallest host cache: nearly every step reads from disk
        for step in plan:
            for layer, ids in enumerate(step):
                experts = torch.from_numpy(ids).to(torch.int32).cuda().view(1, -1)
                if predict and layer + 1 < layers:
                    # an exact guess of the next layer's experts, as a perfect predictor would give
                    guess = torch.from_numpy(step[layer + 1]).to(torch.int32).cuda().view(1, -1)
                    cache.set_lookahead(layer, guess, torch.tensor([TOP_K], dtype=torch.int64, device="cuda"))
                want = ids.tolist()
                cache.ensure_experts(layer, experts)
                cache.copy_missing()
                torch.cuda.synchronize()
                views = cache.pool_bank_views(layer)
                for e, s in zip(want, experts.reshape(-1).tolist()):
                    for bank, view in zip(("gate_up", "down"), views):
                        assert torch.equal(view[s].cpu(), ref[bank][layer][e]), (layer, e, s)
        tier = cache.host_tier
        tier.drain()
        return tier.misses, tier.prefetch_hits, tier.prefetch_started

    base_misses, _, _ = run(False)
    misses, used, started = run(True)
    assert started > 0 and used > 0
    assert misses < base_misses  # experts the prefetch had read are not counted as demand misses


def test_disk_tier_config_turns_off_graphs_and_prefill_overlap(expert_gguf):
    from types import SimpleNamespace

    from freetoken.engine.engine import _adjust_disk_tier_config

    path, _ = expert_gguf

    def config(**kw):
        base = dict(model_path=path, moe_strategy="offload", moe_cpu_layers=None, moe_prefill_overlap=True, moe_prefill_hit_d2d=True, cuda_graph_bs=None, cuda_graph_max_bs=4)
        return SimpleNamespace(**(base | kw))

    def override(cfg):
        return lambda name, value: setattr(cfg, name, value)

    cfg = config()
    _adjust_disk_tier_config(cfg, override(cfg))
    assert (cfg.moe_prefill_overlap, cfg.moe_prefill_hit_d2d, cfg.cuda_graph_bs, cfg.cuda_graph_max_bs) == (False, False, [], 0)
    cfg = config(moe_strategy="hybrid")
    _adjust_disk_tier_config(cfg, override(cfg))
    assert cfg.moe_strategy == "offload"
    for bad in (config(moe_strategy="cpu"), config(moe_cpu_layers="4"), config(moe_strategy="fused"), config(model_path=os.path.dirname(path))):
        with pytest.raises(ValueError, match="disk-tier"):
            _adjust_disk_tier_config(bad, override(bad))


def _graph_cache(path: str, layers: int, host_bytes: int):
    """A cache with graph admission on, or a skip when this GPU cannot record the stream waits."""
    cache = _cache(path, layers, host_bytes, torch.device("cuda"), E + 2)
    reason = cache.enable_graph_admission()
    if reason is not None:
        pytest.skip(reason)
    return cache


class _Probe:
    """One decode step over every layer, eager or captured: the route bias of each layer, then ensure + copy, then the rows the slots hold."""

    def __init__(self, cache, graph: bool):
        from types import SimpleNamespace

        self.cache, self.layers = cache, cache.num_layers
        self.experts = torch.arange(TOP_K, dtype=torch.int32, device="cuda").repeat(self.layers, 1)
        self.slots = torch.zeros_like(self.experts)
        self.bias = torch.zeros(self.layers, E, dtype=torch.float32, device="cuda")
        views = [cache.pool_bank_views(layer) for layer in range(self.layers)]
        self.rows = [[torch.zeros(TOP_K, *v.shape[1:], dtype=v.dtype, device="cuda") for v in vs] for vs in views]
        self.stubs = [SimpleNamespace(offload_cache=cache, layer_id=layer) for layer in range(self.layers)]
        self.graph = None
        self.step()  # warm the kernels outside capture
        if graph:
            self.graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(self.graph):
                self.step()

    def step(self) -> None:
        from freetoken.moe.route_bias import selection_bias

        for layer in range(self.layers):
            if (bias := selection_bias(self.stubs[layer], 1, self.experts.device)) is not None:
                self.bias[layer].copy_(bias)
            self.slots[layer].copy_(self.experts[layer])
            self.cache.ensure_experts(layer, self.slots[layer])
            self.cache.copy_missing()
            for dst, view in zip(self.rows[layer], self.cache.pool_bank_views(layer)):
                dst.copy_(view[self.slots[layer].long()])

    def run(self, ids: np.ndarray) -> None:
        self.experts.copy_(torch.from_numpy(ids))
        if self.graph is None:
            self.step()
            torch.cuda.synchronize()
            return
        self.graph.replay()
        done = torch.cuda.Event()
        done.record()
        deadline = time.monotonic() + 60
        while not done.query():
            assert time.monotonic() < deadline, "the replay never returned from its host call"
            time.sleep(0.001)
        self.cache.raise_admission_error()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("host_bytes", [1, 1 << 30], ids=["tiny-host-cache", "whole-model-host-cache"])
def test_graph_admission_matches_eager_admission(expert_gguf, monkeypatch, host_bytes):
    """Replays that miss the GPU slots, the host pool and the file give the eager path's slots, rows, host-tier state and route bias."""
    from freetoken.moe import route_bias

    monkeypatch.setattr(route_bias, "_ROUTE_BIAS", 1.0)
    monkeypatch.setattr(route_bias, "_HOST_BIAS", 0.5)
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    eager = _Probe(_cache(path, layers, host_bytes, torch.device("cuda"), E + 2), graph=False)
    graphed = _Probe(_graph_cache(path, layers, host_bytes), graph=True)
    for p in (eager, graphed):
        p.cache.reset()
    rng = np.random.default_rng(5)
    for step in range(60):
        ids = np.stack([rng.choice(E, TOP_K, replace=False) for _ in range(layers)]).astype(np.int32)
        eager.run(ids)
        graphed.run(ids)
        assert torch.equal(graphed.slots, eager.slots), step
        assert torch.equal(graphed.bias, eager.bias), step
        for layer in range(layers):
            for bank, got in zip(("gate_up", "down"), graphed.rows[layer]):
                for k, e in enumerate(ids[layer].tolist()):
                    assert torch.equal(got[k].cpu(), ref[bank][layer][e]), (step, layer, e, bank)
    te, tg = eager.cache.host_tier, graphed.cache.host_tier
    assert (tg.hits, tg.misses) == (te.hits, te.misses)
    assert torch.equal(tg.resident, te.resident)
    assert torch.equal(graphed.cache.slot_for_id, eager.cache.slot_for_id)
    assert tg.misses > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_graph_admission_failure_releases_the_stream_and_raises(expert_gguf, monkeypatch):
    path, layers = expert_gguf
    probe = _Probe(_graph_cache(path, layers, 1 << 30), graph=True)
    probe.cache.reset()

    def broken(layer, experts):
        raise OSError("disk gone")

    monkeypatch.setattr(probe.cache.host_tier, "ensure", broken)
    probe.experts.copy_(torch.tensor([[0, 1, 2]] * layers, dtype=torch.int32))
    probe.graph.replay()
    done = torch.cuda.Event()
    done.record()
    deadline = time.monotonic() + 60
    while not done.query():
        assert time.monotonic() < deadline, "a failed admission left the stream waiting"
        time.sleep(0.001)
    with pytest.raises(RuntimeError, match="disk gone"):
        probe.cache.raise_admission_error()
    probe.cache.raise_admission_error()  # reported once


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_graph_steps_feed_the_decode_stats(expert_gguf, monkeypatch):
    path, layers = expert_gguf
    cache = _graph_cache(path, layers, 1 << 30)
    monkeypatch.setattr(cache, "stats_every", 3)
    logged = []
    monkeypatch.setattr(cache, "_log_decode_stats", lambda: logged.append(cache._stats_steps))
    for _ in range(7):
        cache.note_graph_step()
    assert logged == [3, 6]


def test_graph_admission_serves_a_layer_and_parks_a_failure():
    from freetoken.moe.graph_admit import GraphAdmission

    class Tier:
        def ensure(self, layer, experts):
            if layer == 2:
                raise OSError("disk gone")
            return [e + 100 * layer for e in experts]

    adm = object.__new__(GraphAdmission)
    adm.tier, adm.error = Tier(), None
    adm._n = np.zeros(1, dtype=np.int64)
    adm._ids = np.array([5, 6, 7, 8], dtype=np.int32)
    adm._slots = np.full(4, -1, dtype=np.int32)
    adm._n[0] = 3
    adm._serve(2)  # layer 1
    assert adm._slots.tolist() == [105, 106, 107, -1] and adm.error is None
    adm._serve(3)  # layer 2 fails: zero slots (a valid pool row for the copy), error parked
    assert adm._slots.tolist() == [0, 0, 0, -1] and isinstance(adm.error, OSError)
    assert isinstance(adm.take_error(), OSError) and adm.take_error() is None


def test_graph_admission_starts_prefetches_only_when_a_layer_asks_and_never_past_the_last_layer():
    from freetoken.moe.graph_admit import GraphAdmission

    class Tier:
        layer_layout = [0] * 4  # four layers
        calls: list = []

        def ensure(self, layer, experts):
            return [e + 100 * layer for e in experts]

        def prefetch(self, layer, experts):
            self.calls.append((layer, experts))

    adm = object.__new__(GraphAdmission)
    adm.tier, adm.error = Tier(), None
    adm.pf_width, adm.pf_ahead = 2, 3
    adm._n = np.zeros(1, dtype=np.int64)
    adm._miss_n = np.zeros(1, dtype=np.int64)
    adm._pf_n = np.zeros(1, dtype=np.int64)
    adm._ids = np.array([5, 6, 7, 8], dtype=np.int32)
    adm._slots = np.full(4, -1, dtype=np.int32)
    adm._pf_ids = np.array([10, 11, 20, 21, 30, 31], dtype=np.int32)  # three rows of two predicted ids

    adm._miss_n[0], adm._pf_n[0] = 2, 0  # misses only: demand served, nothing prefetched
    adm._serve(1)
    assert adm._slots[:2].tolist() == [5, 6] and Tier.calls == []

    adm._miss_n[0], adm._pf_n[0] = 0, 4  # no misses, predictions pending: layer 0 prefetches layers 1..3
    adm._serve(1)
    assert Tier.calls == [(1, [10, 11]), (2, [20, 21]), (3, [30, 31])]

    Tier.calls.clear()
    adm._serve(3)  # layer 2 has only one layer left ahead
    assert Tier.calls == [(3, [10, 11])]
    Tier.calls.clear()
    adm._serve(4)  # the last layer prefetches nothing
    assert Tier.calls == [] and adm.error is None


def test_disk_tier_graph_flag_keeps_the_graphs(expert_gguf, monkeypatch):
    from types import SimpleNamespace

    from freetoken.engine.engine import _adjust_disk_tier_config
    from freetoken.env import ENV

    path, _ = expert_gguf
    cfg = SimpleNamespace(model_path=path, moe_strategy="offload", moe_cpu_layers=None, moe_prefill_overlap=True, moe_prefill_hit_d2d=True, cuda_graph_bs=[1], cuda_graph_max_bs=1)
    monkeypatch.setattr(ENV.DISK_TIER_GRAPH, "value", True)
    _adjust_disk_tier_config(cfg, lambda name, value: setattr(cfg, name, value))
    assert (cfg.moe_prefill_overlap, cfg.moe_prefill_hit_d2d, cfg.cuda_graph_bs, cfg.cuda_graph_max_bs) == (False, False, [1], 1)


def test_graph_admission_stays_off_with_a_reason(expert_gguf, monkeypatch):
    from freetoken.kernel import host_call
    from freetoken.moe.offload_cache import OffloadMoeCache

    _init_tp()
    assert OffloadMoeCache(num_layers=1, num_experts=E, cache_size=2 * E, device=torch.device("cpu"), quant_format="gguf").enable_graph_admission() == "no disk tier is attached"
    path, layers = expert_gguf
    cache = _cache(path, layers, 1 << 30, torch.device("cpu"), E + 2)
    monkeypatch.setattr(host_call, "probe", lambda device: "the runtime does not record stream memory operations in a captured graph")
    assert "stream memory operations" in cache.enable_graph_admission()
    assert cache._graph_admit is None and not cache.host_tier.resident.is_pinned()


def test_capturing_without_graph_admission_names_the_flag(expert_gguf, monkeypatch):
    path, layers = expert_gguf
    cache = _cache(path, layers, 1 << 30, torch.device("cpu"), E + 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="FREETOKEN_DISK_TIER_GRAPH"):
        cache._admit_from_disk(0, 3)


_QWEN36 = os.path.expanduser("~/models/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-MTP-Q4exp.gguf")

_RUN = r"""
import json, sys, torch
from freetoken.core import SamplingParams
from freetoken.llm import LLM
path, extra, out = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
llm = LLM(model_path=path, dtype=torch.bfloat16, max_running_req=1, max_seq_len_override=2048, moe_strategy="offload", **extra)
prompts = ["The capital of France is", "Write a haiku about the sea.\n", "def fibonacci(n):"]
res = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True))
tier = llm.engine.moe_offload_cache.host_tier
json.dump({"tokens": [r["token_ids"] for r in res], "tier": None if tier is None else [tier.hits, tier.misses]}, open(out, "w"))
"""


def _greedy(tmp_path, name: str, extra: dict, model: str = _QWEN36) -> dict:
    out = tmp_path / f"{name}.json"
    script = tmp_path / "run.py"
    script.write_text(_RUN)
    extra = {"moe_cache_size": 512} | extra if model == _QWEN36 else extra
    proc = subprocess.run([sys.executable, str(script), model, json.dumps(extra), str(out)], capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(out.read_text())


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available() or not os.path.isfile(_QWEN36), reason="needs a GPU and the Qwen3.6-35B-A3B GGUF")
def test_qwen36_greedy_decode_is_the_same_with_the_disk_tier(tmp_path):
    """Every expert in pinned host RAM (eager, and the default CUDA-graph + prefill-overlap run) against the disk tier with a host cache of
    one decode step per layer (every miss read from disk) and with a 4 GiB one (hits and misses): the same greedy tokens."""
    eager = _greedy(tmp_path, "eager", {"cuda_graph_max_bs": 0, "moe_prefill_overlap": False})
    graphs = _greedy(tmp_path, "graphs", {})
    tiny = _greedy(tmp_path, "tiny", {"moe_disk_tier": True, "moe_host_cache_mem": 1})
    big = _greedy(tmp_path, "big", {"moe_disk_tier": True, "moe_host_cache_mem": 4 << 30})
    assert all(len(t) == 32 for t in eager["tokens"])
    assert tiny["tier"][0] == 0 and tiny["tier"][1] > 0
    assert big["tier"][0] > 0 and big["tier"][1] > 0
    assert tiny["tokens"] == eager["tokens"]
    assert big["tokens"] == eager["tokens"]
    assert graphs["tokens"] == eager["tokens"]


_FLASH_NEXT_IQ1_M = os.path.expanduser("~/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf")


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available() or not os.path.isfile(_FLASH_NEXT_IQ1_M), reason="needs a GPU and the Flash-Next IQ1_M GGUF")
def test_flash_next_greedy_decode_is_the_same_with_the_disk_tier(tmp_path):
    """Flash-Next's experts come in several ggml types (one host pool per slot layout); its IQ1_M experts (23 GiB) still fit in host RAM,
    so the tier with a tiny host cache can be checked against every expert pinned."""
    cache = {"moe_cache_size": 4096, "kv_reserve_tokens": 4096}
    base = _greedy(tmp_path, "base", cache | {"cuda_graph_max_bs": 0, "moe_prefill_overlap": False}, _FLASH_NEXT_IQ1_M)
    tier = _greedy(tmp_path, "tier", cache | {"moe_disk_tier": True, "moe_host_cache_mem": 1}, _FLASH_NEXT_IQ1_M)
    assert tier["tier"][1] > 0
    assert tier["tokens"] == base["tokens"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("host_bytes", [1, 1 << 30], ids=["tiny-host-cache", "whole-model-host-cache"])
def test_prefill_look_ahead_stages_every_expert_between_decode_steps(expert_gguf, device, host_bytes):
    """FREETOKEN_DISK_TIER_PREFILL_AHEAD: each layer's buffer holds every expert's exact rows (read while the previous
    layer is staged), the two buffers alternate without clobbering each other, and decode around it still sees its rows."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    path, layers = expert_gguf
    ref = _resident(path, layers).sources
    dev = torch.device(device)
    cache = _cache(path, layers, host_bytes, dev, 2 * E + 2)
    rng = np.random.default_rng(5)

    def decode() -> None:
        for layer in range(layers):
            ids = torch.from_numpy(rng.choice(E, TOP_K, replace=False)[None]).to(torch.int32).to(dev)
            want = ids.reshape(-1).tolist()
            cache.ensure_experts(layer, ids)
            cache.copy_missing()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            for e, s in zip(want, ids.reshape(-1).tolist()):
                for bank, view in zip(("gate_up", "down"), cache.pool_bank_views(layer)):
                    assert torch.equal(view[s].cpu(), ref[bank][layer][e]), ("decode", layer, e)

    for i in range(3):
        decode() if dev.type == "cuda" else None
        cache.tier_ahead_end()
        mode = torch.inference_mode(i == 1)  # the server prefills under inference mode; the worker thread must follow it
        mode.__enter__()
        held = []
        for layer in range(layers):
            views = cache.tier_ahead_wait(layer)
            cache.tier_ahead_submit(layer + 1)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            for e in range(E):
                for bank, view in zip(("gate_up", "down"), views):
                    assert torch.equal(view[e].cpu(), ref[bank][layer][e]), ("prefill", layer, e, bank)
            held.append(views)
            cache.tier_ahead_release(layer)
        mode.__exit__(None, None, None)
        assert not cache._ahead_pending
    assert cache.prefill_total_rows == 3 * layers * E


def test_look_ahead_stage_comes_out_of_the_host_budget(expert_gguf, monkeypatch):
    """The second pinned stage is allocated at startup and paid for from --moe-host-cache-mem, so turning the
    look-ahead on does not grow the pinned total (beyond rounding to whole pool slots)."""
    from freetoken.env import ENV

    path, layers = expert_gguf
    budget = 120_000  # below the whole model, so the pools are what the stage comes out of
    sizes = {}
    for on in (False, True):
        monkeypatch.setattr(ENV.DISK_TIER_PREFILL_AHEAD, "value", on)
        cache = _cache(path, layers, budget, torch.device("cpu"), 2 * E + 2)
        sizes[on] = cache.host_tier.host_bytes
        assert (cache.host_tier._stage_views_2 is not None) == on
    slot = max(sum(rows) for rows in cache._row_bytes)
    assert sizes[True] <= sizes[False] + len(cache.host_tier.capacities) * slot


def test_split_host_capacity_fills_the_wanted_experts_first():
    from freetoken.moe.disk_tier import split_host_capacity

    # pool 0 holds two layers of 100-byte slots, pool 1 one layer of 50-byte slots, 64 experts a layer; sizes are per pool.
    # An equal split of 6000 bytes gives each layer 2000 bytes: 40 slots for pool 0, 40 for pool 1
    assert split_host_capacity(6000, [0, 1, 0], [100, 50], 64, 2) == [40, 40]
    # wanting 60 and 30 experts (7,500 bytes) moves bytes from the narrow pool to the wide one
    assert split_host_capacity(7500, [0, 1, 0], [100, 50], 64, 2, wanted=[60, 30]) == [60, 30]
    # what the wanted sets leave over goes on to more experts, up to the layers' own
    assert split_host_capacity(9000, [0, 1, 0], [100, 50], 64, 2, wanted=[60, 30]) == [70, 40]
    # a budget below what is wanted is still shared by the equal rule
    assert split_host_capacity(600, [0, 1, 0], [100, 50], 64, 2, wanted=[60, 30]) == [4, 4]


def test_host_tier_prewarm_shares_a_pool_between_its_layers(expert_gguf, monkeypatch, tmp_path):
    from freetoken.moe import route_bias

    path, layers = expert_gguf
    prefer = tmp_path / "prefer.json"
    prefer.write_text('{"layers": {"0": [%d, %d], "2": [%d]}}' % (E - 1, E - 2, E - 3))
    monkeypatch.setattr(route_bias, "_PREFER_MAP", str(prefer))
    route_bias.preferred_experts.cache_clear()
    tier = _tier(path, layers, [E, 4])  # layers 0 and 2 share one pool of E slots: E // 2 each, their favoured experts first
    try:
        tier.prewarm()
        for layer, want in ((0, (E - 1, E - 2)), (2, (E - 3,))):
            held = [e for e in range(E) if tier.slot_of(layer, e) >= 0]
            assert len(held) == E // 2 and all(e in held for e in want), (layer, held)
    finally:
        tier.close()
        route_bias.preferred_experts.cache_clear()
