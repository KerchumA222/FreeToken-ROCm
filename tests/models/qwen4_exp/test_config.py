"""qwen4_exp.parse_config against synthetic configs shaped like the released checkpoints."""

from types import SimpleNamespace

import pytest

from freetoken.attention import AttnType
from freetoken.models.config import (
    FullAttentionGroupConfig,
    LinearGatedDeltaGroupConfig,
)
from freetoken.models.qwen4_exp.config import parse_config

from .common import LOVEDHEART_NVFP4_FP8, NVIDIA_NVFP4, QWEN_FP8, RADIXARK_NVFP4


def _text_config():
    return SimpleNamespace(
        num_hidden_layers=48,
        hidden_size=2560,
        vocab_size=248320,
        head_dim=256,
        num_attention_heads=24,
        num_key_value_heads=2,
        layer_types=[
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)
        ],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
        max_position_embeddings=262144,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=640,
        shared_expert_intermediate_size=640,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=320,
        ple_layer_ids=[2],
        ple_embed_dim=2560,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20000000,
        make_ngram_vocab_size_divisible_by=128,
        split_ngram_parts=128,
        bos_token_id=248044,
        eos_token_id=248044,
    )


def _hf_config(quantization_config=RADIXARK_NVFP4):
    return SimpleNamespace(
        model_type="qwen4_exp",
        architectures=["Qwen4ExpForConditionalGeneration"],
        image_token_id=248056,
        text_config=_text_config(),
        quantization_config=quantization_config,
    )


def test_groups_and_layer_split():
    cfg = parse_config(_hf_config())
    full = [g for g in cfg.attention_groups if isinstance(g, FullAttentionGroupConfig)]
    linear = [g for g in cfg.attention_groups if isinstance(g, LinearGatedDeltaGroupConfig)]
    assert len(full) == 1 and len(linear) == 1
    assert full[0].layer_ids == tuple(range(3, 48, 4))
    assert len(linear[0].layer_ids) == 36
    assert full[0].index_head_dim == 128
    assert full[0].num_index_layers == 12
    assert full[0].index_ratio == 4
    assert full[0].rotary_config.rotary_dim == 64
    assert full[0].rotary_config.scaling is None
    assert linear[0].output_gate == "sigmoid"
    assert linear[0].num_key_heads == 16 and linear[0].num_value_heads == 48


def test_kv_specs_resolve_qsa():
    cfg = parse_config(_hf_config())
    specs = {s.name: s for s in cfg.kv_cache_group_specs()}
    assert specs["full"].attn_type is AttnType.QSA
    assert specs["full"].index_ratio == 4
    assert cfg.attn_type_for_layer(3) is AttnType.QSA
    assert cfg.attn_type_for_layer(0) is AttnType.LINEAR
    assert cfg.has_linear_attention


def test_moe_dims():
    cfg = parse_config(_hf_config())
    assert cfg.num_experts == 512
    assert cfg.num_experts_per_tok == 10
    assert cfg.norm_topk_prob is True
    assert cfg.moe_enabled


def test_gguf_config_reconstructs_verified_qwen38_geometry(monkeypatch):
    from freetoken.models.qwen4_exp.gguf import parse_gguf_config

    metadata = {
        "qwen4exp.block_count": 49,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.embedding_length": 2560,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.head_count": 24,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.rope.dimension_sections": [11, 11, 10],
        "qwen4exp.rope.freq_base": 10_000_000,
        "qwen4exp.rope.dimension_count": 64,
        "qwen4exp.context_length": 262144,
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.expert_count": 512,
        "qwen4exp.expert_used_count": 10,
        "qwen4exp.expert_feed_forward_length": 640,
        "qwen4exp.expert_shared_feed_forward_length": 640,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.time_step_rank": 48,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.inner_size": 6144,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.attention.compress_ratios": [4],
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.hyper_connection.low_rank": 320,
        "qwen4exp.attention.indexer.head_count": 4,
        "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.attention.indexer.top_k": 2048,
        "qwen4exp.ple.layers": [1],
        "qwen4exp.embedding_length_per_layer_input": 160,
        "qwen4exp.ple.ngram_size": 3,
        "qwen4exp.ple.heads_per_ngram": 8,
        "qwen4exp.ple.conv_kernel": 4,
        "qwen4exp.ple.eos_token_id": 248044,
        "qwen4exp.ple.head_vocab_sizes": [20000003],
    }
    shim = SimpleNamespace(
        metadata=metadata,
        vocab_size=248320,
        tie_word_embeddings=False,
        architectures=["Qwen4ExpGGUFForCausalLM"],
        model_path="metadata-only.gguf",
    )
    # metadata only: the file checks (scale tensors, decoder tensors present) see an empty tensor table
    import freetoken.models.qwen4_exp.gguf as qgguf

    monkeypatch.setattr(qgguf, "gguf_tensor_index", lambda path: {})
    monkeypatch.setattr(qgguf, "check_scales", lambda *a, **k: None)

    cfg = parse_gguf_config(shim)

    assert cfg.num_layers == 48  # 49 GGUF blocks include one nextn/MTP block.
    full = next(
        group for group in cfg.attention_groups if isinstance(group, FullAttentionGroupConfig)
    )
    assert full.layer_ids == tuple(range(3, 48, 4))
    assert (full.index_head_dim, full.num_index_layers, full.index_ratio) == (128, 12, 4)
    linear = cfg.linear_attention_group()
    assert len(linear.layer_ids) == 36
    assert (
        linear.num_key_heads,
        linear.num_value_heads,
        linear.key_head_dim,
        linear.value_head_dim,
    ) == (16, 48, 128, 128)
    args = cfg.qwen4_args
    assert args.ple_layer_ids == (1,)
    assert args.ple_embed_dim == 2560 and args.ple_conv_kernel_size == 4
    assert args.num_ngram_heads == 16 and args.ngram_head_dim == 160
    assert args.index_n_heads == 4 and args.index_head_dim == 128
    assert args.index_budget == 2048 and args.index_ratio == 4
    assert args.gdn_out_heads_tiled
    assert args.ngram_vocab_size_base == 20000003


@pytest.mark.parametrize(
    "quantization_config, expert_quant",
    [
        pytest.param(RADIXARK_NVFP4, "nvfp4", id="RadixArk/Qwen3.8-Flash-Next-NVFP4"),
        pytest.param(NVIDIA_NVFP4, "nvfp4", id="nvidia/Qwen3.8-Flash-Next-NVFP4"),
        pytest.param(QWEN_FP8, "fp8_block", id="Qwen/Qwen3.8-Flash-Next-FP8"),
        pytest.param(None, "none", id="Qwen/Qwen3.8-Flash-Next"),
    ],
)
def test_released_checkpoints_expert_quant(quantization_config, expert_quant):
    assert parse_config(_hf_config(quantization_config)).expert_quant == expert_quant


def test_qwen4_args_payload():
    args = parse_config(_hf_config()).qwen4_args
    assert args.ple_layer_ids == (1,)
    assert args.hc_count == 4 and args.hc_lowrank == 320
    assert args.index_topk_blocks == 512
    assert args.num_ngram_heads == 16
    assert args.ngram_head_dim == 160
    assert args.ple_conv_state_len == 9
    assert args.ple_state_width == 10240
    assert args.ngram_boundary_token_id == 248044


def test_ple_on_full_attention_layer_rejected():
    hf = _hf_config()
    hf.text_config.ple_layer_ids = [4]  # one-indexed 4 == zero-based 3, a full_attention layer
    with pytest.raises(ValueError, match="linear_attention"):
        parse_config(hf)


def test_output_gate_null_falls_back_to_hidden_act():
    hf = _hf_config()
    hf.text_config.output_gate_type = None
    linear = [
        g
        for g in parse_config(hf).attention_groups
        if isinstance(g, LinearGatedDeltaGroupConfig)
    ]
    assert linear[0].output_gate == "silu"


def test_eos_token_id_list_uses_the_first_entry():
    base = parse_config(_hf_config()).qwen4_args.ngram_boundary_token_id
    hf = _hf_config()
    hf.text_config.eos_token_id = [base, base + 1]
    assert parse_config(hf).qwen4_args.ngram_boundary_token_id == base


def _vision_config():
    return SimpleNamespace(
        hidden_size=1152, depth=27, num_heads=16, intermediate_size=4304, patch_size=16, temporal_patch_size=2,
        spatial_merge_size=2, num_position_embeddings=2304, out_hidden_size=2560, in_channels=3,
        deepstack_visual_indexes=[],
    )


def test_vision_turns_on_mrope_and_the_tower():
    hf = _hf_config()
    hf.vision_config = _vision_config()
    config = parse_config(hf)
    assert config.is_multimodal and config.model_is_mrope
    assert config.rotary_config.mrope_section == [11, 11, 10]
    assert config.rotary_config.mrope_layout == "interleaved" and config.rotary_config.rotary_dim == 64
    assert config.vision_config.out_hidden_size == 2560 and config.vision_config.deepstack_visual_indexes == ()
    assert config.qwen4_args.image_token_id == 248056


def test_text_only_keeps_the_1d_rope():
    config = parse_config(_hf_config())
    assert not config.is_multimodal and not config.model_is_mrope and config.rotary_config.mrope_section is None
# the merged-projection prefixes the model asks the QuantConfig about (attention.py / layers/linear_attn/gdn.py)
DENSE_PREFIXES = (
    "model.layers.3.self_attn.qkv_proj", "model.layers.3.self_attn.o_proj",
    "model.layers.0.linear_attn.in_proj_qkvz", "model.layers.0.linear_attn.out_proj",
)
BF16_PREFIXES = (
    "model.layers.0.linear_attn.in_proj_ba", "model.layers.0.mlp.shared_expert.gate_up_proj",
    "model.layers.3.self_attn.indexer.index_qk_proj", "lm_head",
)


def _quant(hf, tmp_path):
    from freetoken.models.register import checkpoint_quant_config, get_model_spec

    return checkpoint_quant_config(str(tmp_path), hf, get_model_spec(hf.architectures[0]))


def test_block_fp8_dense_schemes(tmp_path):
    quant = _quant(_hf_config(LOVEDHEART_NVFP4_FP8), tmp_path)
    for prefix in DENSE_PREFIXES:
        scheme = quant.scheme_for(prefix)
        assert str(scheme.kind) == "fp8_block" and scheme.has("weight_scale_inv"), prefix
    for prefix in BF16_PREFIXES:
        assert quant.scheme_for(prefix) is None, prefix
    assert str(quant.scheme_for("model.layers.0.mlp.experts").kind) == "nvfp4"
    assert parse_config(_hf_config(LOVEDHEART_NVFP4_FP8)).expert_quant == "nvfp4"


@pytest.mark.parametrize("quantization_config", [RADIXARK_NVFP4, NVIDIA_NVFP4, None], ids=["RadixArk", "nvidia", "bf16"])
def test_released_checkpoints_keep_the_dense_projections_bf16(quantization_config, tmp_path):
    quant = _quant(_hf_config(quantization_config), tmp_path)
    for prefix in DENSE_PREFIXES + BF16_PREFIXES:
        assert quant.scheme_for(prefix) is None, prefix


# Qwen3.8-Flash-Next model card, "Processing Ultra-Long Texts": the 1M-token override.
MODEL_CARD_YARN = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "rope_type": "yarn",
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
    "factor": 4.0,
    "original_max_position_embeddings": 262144,
}


def _write_checkpoint_config(path, **fields) -> None:
    import json

    text = {k: v for k, v in vars(_text_config()).items()}
    config = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "image_token_id": 248056,
        "text_config": text,
        "quantization_config": RADIXARK_NVFP4,
        **fields,
    }
    (path / "config.json").write_text(json.dumps(config))


def test_the_engine_serves_the_model_card_1m_recipe(tmp_path):
    import torch

    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.mm.config import ENCODER_KINDS, MultimodalConfig

    _write_checkpoint_config(tmp_path)
    config = EngineConfig(
        model_path=str(tmp_path),
        tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16,
        hf_overrides={"text_config": {"rope_parameters": MODEL_CARD_YARN}},
        mm=MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS)),
    )
    rotary = config.model_config.rotary_config
    assert rotary.scaling["rope_type"] == "yarn" and rotary.scaling["factor"] == 4.0 and rotary.mrope_section is None
    assert rotary.max_position == 262144 and rotary.rotary_dim == 64 and rotary.base == 10000000
    assert config.max_seq_len == 4 * 262144
    plain = EngineConfig(model_path=str(tmp_path), tp_info=DistributedInfo(rank=0, size=1), dtype=torch.bfloat16,
                         mm=MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS)))
    assert plain.model_config.rotary_config.scaling is None and plain.max_seq_len == 262144


def _write_loop_adapter_config(path, **fields) -> None:
    import json

    text = _text_config()
    loop = dict(core_start=12, core_end=28, mixer_layers=[15, 19, 23, 27], hc_count=text.hc_count,
                hidden_size=text.hidden_size, entry_rank=8, mixer_rank=8, max_trained_passes=3)
    loop.update(fields)
    (path / "ckpt_best.json").write_text(json.dumps({"format": "looped-qwen4-exp-v1", "loop_config": loop}))


def _loop_engine_config(tmp_path, **fields):
    import torch

    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.mm.config import ENCODER_KINDS, MultimodalConfig

    return EngineConfig(
        model_path=str(tmp_path / "ckpt"), tp_info=DistributedInfo(rank=0, size=1), dtype=torch.bfloat16,
        mm=MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS)), loop_adapter=str(tmp_path / "loop"), **fields,
    )


@pytest.mark.parametrize("max_passes", [2, 3])
@pytest.mark.parametrize("mtp", [False, True], ids=["plain", "mtp"])
def test_loop_cache_ids_follow_the_decoder_and_draft_layers(tmp_path, mtp, max_passes):
    """--loop-adapter: every extra pass of a core layer gets one cache id in its layer's group, numbered after the decoder
    layers and the MTP draft block, so the pools size them and nothing aliases a decoder or draft layer."""
    from freetoken.models.qwen4_exp.config import with_loop_layers
    from freetoken.models.qwen4_exp.loop_adapter import read_loop_adapter_config
    from freetoken.speculative.mtp import with_draft_layer

    _write_loop_adapter_config(tmp_path)
    model = parse_config(_hf_config())
    if mtp:
        model = with_draft_layer(model)
    model = with_loop_layers(model, read_loop_adapter_config(tmp_path), max_passes)
    plan = model.qwen4_args.loop
    n, draft, passes = model.num_layers, int(mtp), max_passes
    groups = {g.name: g for g in model.attention_groups}
    full, linear = groups["full"], groups["linear"]
    assert plan.max_passes == passes and plan.base == n + draft
    assert [plan.cache_id(0, lid) for lid in range(n)] == list(range(n))
    virtual = [plan.cache_id(p, lid) for p in range(1, passes) for lid in range(12, 28)]
    assert virtual == list(range(n + draft, n + draft + 16 * (passes - 1)))
    for p in range(1, passes):
        for lid in range(12, 28):
            assert (plan.cache_id(p, lid) in full.layer_ids) == (lid in full.layer_ids)
            assert (plan.cache_id(p, lid) in linear.layer_ids) == (lid in linear.layer_ids)
    # one KV id per decoder layer, draft block and virtual layer, each in exactly one group
    assert model.kv_layer_count == n + draft + 16 * (passes - 1)
    assert sorted(full.layer_ids + linear.layer_ids) == list(range(model.kv_layer_count))
    assert (n in full.layer_ids) == mtp
    assert full.num_index_layers == len(full.layer_ids) == 12 + draft + 4 * (passes - 1)
    assert len(linear.layer_ids) == 36 + 12 * (passes - 1)
    assert plan.moe_order(1) is None
    assert plan.moe_order(passes) == (*range(28), *(tuple(range(12, 28)) * (passes - 1)), *range(28, n))


def test_the_engine_sizes_the_loop_from_the_adapter(tmp_path):
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "loop").mkdir()
    _write_checkpoint_config(tmp_path / "ckpt")
    _write_loop_adapter_config(tmp_path / "loop")
    config = _loop_engine_config(tmp_path)
    assert config.loop_passes_max == 3  # the adapter's max_trained_passes
    assert config.model_config.qwen4_args.loop.max_passes == 3
    assert config.model_config.kv_layer_count == 48 + 32


@pytest.mark.parametrize(
    "fields, graph_passes",
    [
        ({}, (1, 2, 3)),  # the built-in map: high -> 2, xhigh/max -> 3
        ({"loop_max_passes": 2}, (1, 2)),  # xhigh's 3 clamps to the most passes
        ({"loop_effort_map": "high=1,xhigh=1,max=1"}, (1, 3)),  # a loop_passes field can still ask for the most
    ],
)
def test_graphs_cover_every_pass_count_a_request_gets(tmp_path, fields, graph_passes):
    import torch

    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.mm.config import ENCODER_KINDS, MultimodalConfig

    (tmp_path / "ckpt").mkdir()
    (tmp_path / "loop").mkdir()
    _write_checkpoint_config(tmp_path / "ckpt")
    _write_loop_adapter_config(tmp_path / "loop")
    assert _loop_engine_config(tmp_path, **fields).loop_graph_passes == graph_passes
    plain = EngineConfig(model_path=str(tmp_path / "ckpt"), tp_info=DistributedInfo(rank=0, size=1), dtype=torch.bfloat16,
                         mm=MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS)))
    assert plain.loop_graph_passes == (1,)


def test_loop_adapter_of_another_geometry_is_refused(tmp_path):
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "loop").mkdir()
    _write_checkpoint_config(tmp_path / "ckpt")
    _write_loop_adapter_config(tmp_path / "loop", hc_count=2)
    with pytest.raises(ValueError, match="hc_count"):
        _loop_engine_config(tmp_path).model_config


def test_loop_mixers_run_in_layer_order(tmp_path):
    """The reference treats mixer_layers as a set; the plan keeps them ascending so the forward's spans never repeat."""
    from freetoken.models.qwen4_exp.config import with_loop_layers
    from freetoken.models.qwen4_exp.loop_adapter import read_loop_adapter_config

    _write_loop_adapter_config(tmp_path, mixer_layers=[19, 15, 27, 23])
    model = with_loop_layers(parse_config(_hf_config()), read_loop_adapter_config(tmp_path), 3)
    assert model.qwen4_args.loop.mixer_layers == (15, 19, 23, 27)


def test_durable_seed_zeroes_the_loop_rows():
    """A one-pass seed's recycled pages and snapshot slot may hold an earlier looped request's rows on the virtual ids;
    the file gets zeros there and this prefix's rows everywhere else."""
    from types import SimpleNamespace

    import torch

    from freetoken.kvcache.durable_prefix import DurablePrefixes

    # QSA group: decoder ids 3, 7 and virtual 9; GDN: decoder 0..2 and virtual 8, 10
    layer_map = [-1] * 11
    for dense, lid in enumerate((3, 7, 9)):
        layer_map[lid] = dense
    linear = {0: 0, 1: 1, 2: 2, 8: 3, 10: 4}
    pool = SimpleNamespace(local_index=lambda i: linear[i], is_linear_layer=lambda i: i in linear)
    fake = SimpleNamespace(virtual_ids=(8, 9, 10), kv_pool=SimpleNamespace(_layer_map=layer_map),
                           cache=SimpleNamespace(linear_state_pool=pool))
    payload = {"page.k": torch.ones(3, 2, 4), "page.qsa_index": torch.ones(3, 2, 2, 4),
               "page.rope_positions": torch.ones(1, 2, 4, 3), "state.recurrent": torch.ones(5, 6),
               "state.slot.ple": torch.ones(1, 6)}
    DurablePrefixes._clear_virtual(fake, payload)
    assert payload["page.k"][2].eq(0).all() and payload["page.k"][:2].eq(1).all()
    assert payload["page.qsa_index"][2].eq(0).all() and payload["page.qsa_index"][:2].eq(1).all()
    assert payload["state.recurrent"][3:].eq(0).all() and payload["state.recurrent"][:3].eq(1).all()
    assert payload["page.rope_positions"].eq(1).all() and payload["state.slot.ple"].eq(1).all()


def test_prefill_zeroes_the_spare_passes():
    """A row with fewer passes than its batch still runs the rest; its slot's GDN state of those passes is zeroed at
    prefill, and the passes it runs itself (and the decoder layers) are left alone."""
    import torch

    from freetoken.models.qwen4_exp.config import LoopPlan
    from freetoken.scheduler.scheduler import Scheduler

    # core 1..2 (GDN 1, QSA 2) of 4 layers, 3 passes: virtual ids 4, 5 (pass 1) and 6, 7 (pass 2)
    plan = LoopPlan(core_start=1, core_end=3, mixer_layers=(), max_passes=3, base=4, num_layers=4)
    linear = {0: 0, 1: 1, 4: 2, 6: 3}
    pool = SimpleNamespace(local_index=lambda i: linear[i], is_linear_layer=lambda i: i in linear,
                           conv_states=torch.ones(4, 3, 2), recurrent_states=torch.ones(4, 3, 5))
    fake = SimpleNamespace(config=SimpleNamespace(model_config=SimpleNamespace(qwen4_args=SimpleNamespace(loop=plan))))

    def req(T):
        return SimpleNamespace(linear_slot_idx=1, sampling_params=SimpleNamespace(loop_passes=T))

    Scheduler._clear_spare_passes(fake, pool, req(3))
    assert pool.conv_states.eq(1).all() and pool.recurrent_states.eq(1).all()
    Scheduler._clear_spare_passes(fake, pool, req(2))  # pass 2 (id 6) is spare
    assert pool.recurrent_states[3, 1].eq(0).all() and pool.conv_states[3, 1].eq(0).all()
    assert pool.recurrent_states[:3].eq(1).all() and pool.recurrent_states[3, [0, 2]].eq(1).all()
    Scheduler._clear_spare_passes(fake, pool, req(1))  # passes 1 and 2
    assert pool.recurrent_states[2:, 1].eq(0).all() and pool.recurrent_states[:2].eq(1).all()
