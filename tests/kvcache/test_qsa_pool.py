"""QSAKVCache tiers (paged K/V, compressed index slab, pending ring, scratch).

Pins the three things the QSA kernels and the startup budget both depend on: the compressed
slab is a 1/index_ratio shadow of the K/V pages with the scratch rows behind it, the ring and
scratch are fixed (concurrency-sized) and priced apart from the per-token slider, and the K/V
slabs cover the sparse layers only. The PLE conv history rides the GDN slots, so it must
follow every slot operation and show up in the state-pool byte account.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.attention import AttnType
from freetoken.kvcache.base import spec_kv_bytes_per_token
from freetoken.kvcache.qsa_pool import QSAKVCache
from freetoken.models.config import KVCacheGroupSpec

DEV = torch.device("cpu")

# Qwen3.8-Flash-Next: 48 layers, every 4th is QSA; 2 kv heads x 256, indexer 128 wide, ratio 4.
FULL_LAYER_IDS = tuple(range(3, 48, 4))
REAL_KV_BYTES = 2 * 256 * 2 * 2 * 12
REAL_INDEX_BYTES = 128 * 12 * 2 // 4


@pytest.fixture(autouse=True)
def _tp(monkeypatch):
    from freetoken.distributed.info import DistributedInfo

    monkeypatch.setattr(
        "freetoken.kvcache.mha_pool.get_tp_info",
        lambda: DistributedInfo(rank=0, size=1),
    )


def _pool(num_pages=4, page_size=64, index_ratio=4, num_req_slots=4, ring_capacity=None, kv_cache_dtype="model"):
    return QSAKVCache(
        num_kv_heads=2,
        num_layers=8,
        head_dim=64,
        num_pages=num_pages,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=DEV,
        index_head_dim=32,
        num_index_layers=4,
        index_ratio=index_ratio,
        num_req_slots=num_req_slots,
        ring_capacity=ring_capacity,
        layer_ids=(1, 3, 5, 7),
        kv_cache_dtype=kv_cache_dtype,
    )


def _spec(*, index_ratio=4, attn_type=AttnType.QSA, num_kv_heads=2, head_dim=64,
          index_head_dim=32, num_index_layers=4, layer_ids=(1, 3, 5, 7)):
    return KVCacheGroupSpec(
        name="full",
        layer_ids=layer_ids,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=None,
        index_head_dim=index_head_dim,
        num_index_layers=num_index_layers,
        index_ratio=index_ratio,
        attn_type=attn_type,
    )


def _config(spec, *, page_size=64, max_running_req=3):
    mc = SimpleNamespace(num_layers=8, has_swa_attention=False, has_linear_attention=True, model_is_mrope=False)
    mc.kv_cache_group_specs = lambda: (spec,)
    return SimpleNamespace(
        model_config=mc,
        page_size=page_size,
        dtype=torch.bfloat16,
        tp_info=SimpleNamespace(size=1),
        max_running_req=max_running_req,
    )


# --------------------------------------------------------------------- slab / ring geometry


def test_slab_ring_and_scratch_shapes():
    pool = _pool(num_pages=4)
    # 4 pages x 64 tokens / ratio 4 = 64 shadow rows, then one scratch row per request slot
    assert pool.cmp_scratch_base == 64
    assert pool.cmp_k_cache(0).shape == (64 + 4, 32)
    assert pool.cmp_k_cache(3).shape == (64 + 4, 32)
    assert pool.pending_ring(0).shape == (4, QSAKVCache.ring_capacity_for(4), 32)
    assert pool.cmp_k_cache(0).abs().sum().item() == 0.0
    assert pool.k_cache(1).shape == (4, 64, 2, 64)


def test_kv_slabs_cover_sparse_layers_only():
    # Copying the BSA branch (no layer_ids) would back all 8 model layers instead of 4.
    pool = _pool()
    assert pool._kv_buffer.shape[1] == 4
    pool.k_cache(7)
    with pytest.raises(KeyError):
        pool.k_cache(0)


def test_ring_capacity_and_ratio_are_parameters():
    pool = _pool(num_pages=8, index_ratio=2, num_req_slots=3, ring_capacity=6)
    assert pool.index_ratio == 2 and pool.ring_capacity == 6
    assert pool.cmp_scratch_base == 8 * 64 // 2
    assert pool.pending_ring(0).shape == (3, 6, 32)


def test_ring_capacity_formula_and_floor():
    assert QSAKVCache.ring_capacity_for(4) == 4
    assert QSAKVCache.ring_capacity_for(8) == 8
    assert QSAKVCache.ring_capacity_for(4, num_speculative_tokens=3) == 8
    with pytest.raises(ValueError, match="ring_capacity"):
        _pool(ring_capacity=2, index_ratio=4)


def test_group_must_not_straddle_a_page():
    with pytest.raises(ValueError, match="divisible"):
        _pool(page_size=6, index_ratio=4)


def test_index_slab_needs_a_two_byte_dtype():
    with pytest.raises(AssertionError, match="2 bytes"):
        QSAKVCache(
            num_kv_heads=2, num_layers=8, head_dim=64, num_pages=4, page_size=64,
            dtype=torch.float32, device=DEV, index_head_dim=32, num_index_layers=4,
            index_ratio=4, num_req_slots=4, layer_ids=(1, 3, 5, 7),
        )


def test_shadow_row_is_shared_by_a_whole_group():
    pool = _pool()
    cmp = pool.cmp_k_cache(2)
    row = torch.randn(32, dtype=torch.bfloat16)
    for slot in (64, 65, 66, 67):
        assert slot // pool.index_ratio == 16
    cmp[16] = row
    assert torch.equal(pool.cmp_k_cache(2)[16], row)
    # the other sparse layers keep their own rows
    assert pool.cmp_k_cache(1)[16].abs().sum().item() == 0.0


def test_durable_prefix_restores_qsa_pages_and_state_to_new_locations(tmp_path):
    import json

    from freetoken.core import Req, SamplingParams
    from freetoken.kvcache.durable_prefix import DurablePrefixes, token_digest
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.models.config import LinearGatedDeltaGroupConfig, SlotStateSpec
    from freetoken.scheduler.cache import CacheManager
    from freetoken.scheduler.utils import PendingReq

    group = LinearGatedDeltaGroupConfig(name="linear", layer_ids=(0,), num_key_heads=2,
                                        num_value_heads=2, key_head_dim=16, value_head_dim=16,
                                        conv_kernel_dim=4, output_gate="silu")
    spec = SlotStateSpec(name="ple_conv", shape=(4, 3), layer_ids=(1,))
    states = LinearStatePool(group, 8, torch.bfloat16, DEV, tp_size=1, slot_states=(spec,))
    pool = _pool(kv_cache_dtype="turboquant_4bit_nc")
    page_table = torch.zeros((1, 256), dtype=torch.int32)
    source = CacheManager(4, 64, page_table, "hybrid_radix", linear_state_pool=states, radix_lookahead=True)
    tokens = torch.arange(129, dtype=torch.int32)
    (tmp_path / "seeds.json").write_text(json.dumps([{"tokens": 129, "sha256": token_digest(tokens)}]))
    source.durable_prefixes = DurablePrefixes(tmp_path, "test", source, pool, 8 << 20)
    approximate_start = source._allocate(1)
    pages = source._allocate(2)
    approximate_end = source._allocate(1)
    approximate_slot, = states.alloc(1)
    slot, = states.alloc(1)
    locations = (pages[:, None] + torch.arange(64, dtype=torch.int32)).flatten()
    kk, vv = pool.k_cache(1), pool.v_cache(7)
    kk[1].fill_(17)
    kk[2].fill_(93)
    vv[1:3].fill_(32)
    pool.k_norm_cache(1)[64:192].fill_(.75)
    pool.v_scale_cache(1)[64:192].fill_(.125)
    pool.v_zero_cache(1)[64:192].fill_(.25)
    pool.cmp_k_cache(0)[16:32].fill_(.5)
    pool.cmp_k_cache(0)[32:48].fill_(.625)
    states.conv_states[:, slot].fill_(1.5)
    states.recurrent_states[:, slot].fill_(2.5)
    states.slot_states["ple_conv"][:, slot].fill_(3.5)
    approximate_locations = (
        torch.cat((approximate_start, approximate_end))[:, None] + torch.arange(64, dtype=torch.int32)
    ).flatten()
    source.prefix_cache.insert(source._keys(tokens, 128), approximate_locations, approximate_slot)
    params = SamplingParams(max_tokens=1)
    pending = PendingReq(0, tokens, params)
    assert source.prefix_cache.match_prefix(source._keys(tokens, 128)).cached_len == 128
    assert source.match_req(pending).cuda_handle.cached_len == 0
    assert pending.durable_seed
    page_table[0, :128] = locations
    spare, = states.alloc(1)
    seed = Req(input_ids=tokens, table_idx=0, cached_len=128, output_len=1, uid=0,
               sampling_params=params, cache_handle=None, prompt_len=len(tokens),
               durable_seed=True, durable_namespace=pending.durable_namespace,
               mamba_last_track_seqlen=128, mamba_ping_pong=(slot, spare), mamba_next_track_idx=1)
    assert source.durable_prefixes.save_seed(seed)

    restored_states = LinearStatePool(group, 8, torch.bfloat16, DEV, tp_size=1, slot_states=(spec,))
    restored_pool = _pool(kv_cache_dtype="turboquant_4bit_nc")
    dest = CacheManager(4, 64, page_table, "hybrid_radix", linear_state_pool=restored_states, radix_lookahead=True)
    dest.durable_prefixes = DurablePrefixes(tmp_path, "test", dest, restored_pool, 8 << 20)
    wrong = tokens.clone()
    wrong[-1] += 1
    assert dest.match_req(PendingReq(0, wrong, None)).cuda_handle.cached_len == 0
    hit = dest.match_req(PendingReq(1, tokens, None))
    assert hit.cuda_handle.cached_len == 128 and hit.mamba_value != slot
    assert torch.equal(hit.cuda_handle.get_matched_indices(), torch.arange(128, dtype=torch.int32))
    torch.testing.assert_close(restored_pool.k_cache(1)[:2], kk[1:3], rtol=0, atol=0)
    torch.testing.assert_close(restored_pool.v_cache(7)[:2], vv[1:3], rtol=0, atol=0)
    for name in ("k_norm_cache", "v_scale_cache", "v_zero_cache"):
        torch.testing.assert_close(getattr(restored_pool, name)(1)[:128], getattr(pool, name)(1)[64:192], rtol=0, atol=0)
    torch.testing.assert_close(restored_pool.cmp_k_cache(0)[:32], pool.cmp_k_cache(0)[16:48], rtol=0, atol=0)
    for a, b in ((restored_states.conv_states, states.conv_states),
                 (restored_states.recurrent_states, states.recurrent_states),
                 (restored_states.slot_states["ple_conv"], states.slot_states["ple_conv"])):
        torch.testing.assert_close(a[:, hit.mamba_value], b[:, slot], rtol=0, atol=0)

    assert dest.flush() == 128
    packed, = (tmp_path / "test").glob("*.safetensors")
    with packed.open("r+b") as f:
        f.seek(-1, 2)
        value = f.read(1)[0]
        f.seek(-1, 2)
        f.write(bytes((value ^ 1,)))
    assert dest.match_req(PendingReq(2, tokens, None)).cuda_handle.cached_len == 0
    assert len(dest.free_slots) == 4 and restored_states.num_free_slots == 7


def test_rebuild_resizes_every_tier_and_keeps_identity():
    pool = _pool(num_pages=4)
    ident = id(pool)
    pool.rebuild(16)
    assert id(pool) == ident
    assert pool.k_cache(1).shape == (16, 64, 2, 64)
    assert pool.cmp_scratch_base == 16 * 64 // 4
    assert pool.cmp_k_cache(0).shape == (16 * 64 // 4 + 4, 32)
    assert pool.pending_ring(3).shape == (4, pool.ring_capacity, 32)
    assert pool._kv_buffer.shape[1] == 4  # sparse-layer slabs survive the resize
    pool.k_cache(7)


# ------------------------------------------------------------------------------ budgeting


def test_spec_bytes_per_token_divides_the_index_slab():
    spec = _spec(num_kv_heads=2, head_dim=256, index_head_dim=128, num_index_layers=12,
                 layer_ids=FULL_LAYER_IDS)
    config = _config(spec)
    assert spec_kv_bytes_per_token(spec, config) == REAL_KV_BYTES + REAL_INDEX_BYTES
    assert spec_kv_bytes_per_token(spec, config) == 24576 + 768

    # BSA/DSA keep one index row per token (ratio 1)
    bsa = _spec(num_kv_heads=2, head_dim=256, index_head_dim=128, num_index_layers=12,
                layer_ids=FULL_LAYER_IDS, index_ratio=1, attn_type=AttnType.BSA)
    assert spec_kv_bytes_per_token(bsa, config) == REAL_KV_BYTES + 128 * 12 * 2


def test_kv_cost_prices_ring_and_scratch_as_fixed():
    spec = _spec()
    config = _config(spec, max_running_req=3)
    per_page, fixed, page_tokens, min_reserve = QSAKVCache.kv_cost(config)
    assert per_page == spec_kv_bytes_per_token(spec, config) * 64
    assert page_tokens == 64 and min_reserve == 0
    row = 32 * 4 * 2
    assert fixed == 4 * row * (QSAKVCache.ring_capacity_for(4) + 1)


def test_unit_bytes_matches_the_cost_model():
    spec = _spec()
    config = _config(spec)
    pool = _pool()
    kv_bytes, swa_bytes = pool.unit_bytes()
    assert swa_bytes == 0
    # the scratch rows and the ring must NOT inflate the per-token slider
    assert kv_bytes == spec_kv_bytes_per_token(spec, config)
    assert kv_bytes * 64 == QSAKVCache.kv_cost(config)[0]


def test_resolve_pool_class_and_factory():
    from freetoken.kvcache import create_kvcache_pool, resolve_pool_class

    spec = _spec()
    mc = SimpleNamespace(
        model_is_mrope=False,
        num_layers=8, has_swa_attention=False, has_linear_attention=True,
        num_kv_heads=2, head_dim=64, dsv4_args=None, kv_layer_count=8,
    )
    mc.kv_cache_group_specs = lambda: (spec,)
    assert resolve_pool_class(mc) is QSAKVCache

    pool = create_kvcache_pool(
        mc, num_pages=4, page_size=64, dtype=torch.bfloat16, device=DEV, num_req_slots=4
    )
    assert isinstance(pool, QSAKVCache)
    assert pool._kv_buffer.shape[1] == 4  # not the model's 8 layers
    assert pool.cmp_k_cache(0).shape == (4 * 64 // 4 + 4, 32)

    with pytest.raises(ValueError, match="num_req_slots"):
        create_kvcache_pool(mc, num_pages=4, page_size=64, dtype=torch.bfloat16, device=DEV)


# ------------------------------------------------------------------------------ TurboQuant


def test_turboquant_pool_stores_codes_and_metadata_and_keeps_index_tiers_in_model_dtype():
    pool = _pool(num_pages=4, kv_cache_dtype="turboquant_4bit_nc")
    assert pool.k_cache(1).shape == (4, 64, 2, 32) and pool.k_cache(1).dtype == torch.uint8
    assert pool.v_cache(7).shape == (4, 64, 2, 32)
    for meta in (pool.k_norm_cache(3), pool.v_scale_cache(3), pool.v_zero_cache(3)):
        assert meta.shape == (4 * 64, 2) and meta.dtype == torch.float16
    assert pool.turboquant_rotation.shape == (64, 64)
    assert pool.cmp_k_cache(0).dtype == torch.bfloat16 and pool.pending_ring(0).dtype == torch.bfloat16
    assert pool.cmp_k_cache(0).shape == (64 + 4, 32)
    assert pool._compute_dtype == torch.bfloat16
    with pytest.raises(KeyError):
        pool.k_cache(0)
    # zeroed like the model-dtype slab, so no read can see recycled bit patterns
    assert not pool.k_cache(1).any() and not pool.v_scale_cache(1).any() and not pool.v_zero_cache(1).any()


def test_turboquant_unit_bytes_and_kv_cost_match_and_shrink_the_slider():
    spec = _spec()
    config = _config(spec)
    config.kv_cache_dtype = "turboquant_4bit_nc"
    pool = _pool(kv_cache_dtype="turboquant_4bit_nc")
    kv_bytes, swa_bytes = pool.unit_bytes()
    # codes (head_dim bytes in total) + fp16 K norm, V scale and V zero per head, over the 4 sparse layers, plus the slab
    expected = (64 + 6) * 2 * 4 + 32 * 4 * 2 // 4
    assert (kv_bytes, swa_bytes) == (expected, 0)
    assert spec_kv_bytes_per_token(spec, config) == expected
    per_page, fixed, page_tokens, reserve = QSAKVCache.kv_cost(config)
    assert per_page == expected * 64 and page_tokens == 64 and reserve == 0
    ring = 4 * (32 * 4 * 2) * (QSAKVCache.ring_capacity_for(4) + 1)
    assert fixed == ring + (64 * 64 + 16 + 15) * 4
    config.kv_cache_dtype = "model"
    assert QSAKVCache.kv_cost(config)[0] > per_page and QSAKVCache.kv_cost(config)[1] == ring


def test_turboquant_rebuild_resizes_codes_metadata_and_index_tiers():
    pool = _pool(num_pages=4, kv_cache_dtype="turboquant_4bit_nc")
    pool.rebuild(16)
    assert pool.k_cache(1).shape == (16, 64, 2, 32)
    assert pool.k_norm_cache(1).shape == (16 * 64, 2)
    assert pool.cmp_k_cache(0).shape == (16 * 64 // 4 + 4, 32)
    assert pool.unit_bytes()[0] == (64 + 6) * 2 * 4 + 32 * 4 * 2 // 4


def test_qsa_pool_rejects_q8_0():
    with pytest.raises(ValueError, match="turboquant_4bit_nc"):
        _pool(kv_cache_dtype="q8_0")


def test_factory_builds_a_turboquant_qsa_pool(monkeypatch):
    from freetoken.kvcache import create_kvcache_pool

    mc = SimpleNamespace(
        model_is_mrope=False,
        num_layers=8, has_swa_attention=False, has_linear_attention=True,
        num_kv_heads=2, head_dim=64, dsv4_args=None, kv_layer_count=8,
    )
    mc.kv_cache_group_specs = lambda: (_spec(),)
    pool = create_kvcache_pool(
        mc, num_pages=4, page_size=64, dtype=torch.bfloat16, device=DEV, num_req_slots=4,
        kv_cache_dtype="turboquant_4bit_nc",
    )
    assert isinstance(pool, QSAKVCache) and pool.kv_cache_dtype == "turboquant_4bit_nc"
