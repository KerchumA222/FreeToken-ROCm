"""Shared model glue (fusion/glue.py) against the library paths it replaces."""

from __future__ import annotations

import pytest
import torch

from freetoken.fusion import glue, reference
from freetoken.fusion.reference import q8_code_delta

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _close_q8(got, want):
    worst, frac = q8_code_delta(got, want)
    assert worst <= 1 and frac < 1e-2, (worst, frac)
    head = lambda q: q.view(q.shape[0], -1, 36)[..., :4].contiguous().view(torch.float16).float()
    torch.testing.assert_close(head(got), head(want), rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
def test_act_mul_q8_reference_is_the_library_formula(act):
    kernel = glue.act_mul_q8_kernel(act, 512, torch.float16)
    gu = torch.randn(3, 1024, dtype=torch.float16) * 3
    fn = glue._ACTS[act]
    want = (fn(gu[:, :512].float()) * gu[:, 512:].float()).half()
    got = reference.evaluate(kernel.plan.graph, {"gu": gu})["xq"]
    _close_q8(got, reference._q8(want.float()))


@cuda
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("width", [512, 768, 1536])
def test_act_mul_q8_matches_silu_and_mul_then_quantize(rows, width):
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.activation import silu_and_mul

    gu = torch.randn(rows, 2 * width, device="cuda", dtype=torch.float16) * 3
    xq = glue.act_mul_q8_kernel("silu", width, torch.float16)({"gu": gu})["xq"]
    _close_q8(xq, ggml.quantize_q8_1(silu_and_mul(gu)))


def _mtp_case(rows, device, hc=4, hidden=2560, weight_dtype=torch.float16):
    torch.manual_seed(rows)
    R = torch.randn(rows, hc * hidden, device=device, dtype=torch.float16) * 2
    e = torch.randn(rows, hidden, device=device, dtype=torch.float16)
    w_h = 0.1 * torch.randn(hc * hidden, device=device, dtype=weight_dtype)
    w_e = 0.1 * torch.randn(hidden, device=device, dtype=weight_dtype)
    Rf, ef = R.float().view(rows, hc, hidden), e.float()
    h = (Rf * torch.rsqrt(Rf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w_h.float().view(hc, hidden))).half()
    en = (ef * torch.rsqrt(ef.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w_e.float())).half()
    x = torch.cat([en.unsqueeze(1).expand(-1, hc, -1), h], -1).reshape(rows * hc, 2 * hidden)
    return {"R": R, "e": e, "w_h": w_h, "w_e": w_e}, x


@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.float32])
def test_mtp_prologue_reference_is_cat_of_the_two_norms(weight_dtype):
    kernel = glue.mtp_prologue_kernel(4, 2560, 1e-6, 1e-6, torch.float16, weight_dtype)
    assert kernel.built[0].n_size == 4  # one writer per stream; concat pieces share that writer
    feed, x = _mtp_case(2, "cpu", weight_dtype=weight_dtype)
    got = reference.evaluate(kernel.plan.graph, feed)["xq"].view(2 * 4, -1)
    _close_q8(got, reference._q8(x.float()))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_norm_outputs_preserve_cast_before_packing(packed, weight_dtype, device):
    torch.manual_seed(103)
    x = torch.randn(3, 1056, device=device)
    w = torch.randn(1056, device=device, dtype=weight_dtype)
    expected = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w.float()).to(weight_dtype)
    kernel = glue.norm_outputs_kernel(1056, 1e-6, x.dtype, weight_dtype, packed)
    feed = {"x": x, "w": w}
    out = kernel(feed) if device == "cuda" else reference.evaluate(kernel.plan.graph, feed)
    torch.testing.assert_close(out["y"], expected, rtol=2e-3, atol=2e-3)
    if packed:
        _close_q8(out["xq"], reference._q8(expected.float()))


@cuda
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.float32])
def test_mtp_prologue_matches_norms_cat_then_quantize(rows, weight_dtype):
    from freetoken.kernel import ggml

    kernel = glue.mtp_prologue_kernel(4, 2560, 1e-6, 1e-6, torch.float16, weight_dtype)
    feed, x = _mtp_case(rows, "cuda", weight_dtype=weight_dtype)
    xq = kernel(feed)["xq"].view(rows * 4, -1)  # per-token blocks are per-(token, stream) rows: 5120 is a multiple of 512
    _close_q8(xq, ggml.quantize_q8_1(x))


def _flash_qk(rows, device, hq=16, hk=2, hd=256, rd=64, positions=4096, weight_dtype=torch.float16):
    torch.manual_seed(rows + 30)
    qg = torch.randn(rows, hq, 2 * hd, device=device, dtype=torch.float16) * 2
    k = torch.randn(rows, hk, hd, device=device, dtype=torch.float16) * 2
    wq = 0.1 * torch.randn(hd, device=device, dtype=weight_dtype)
    wk = 0.1 * torch.randn(hd, device=device, dtype=weight_dtype)
    inv = 1.0 / (1e7 ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    freqs = torch.arange(positions, dtype=torch.float32)[:, None] * inv[None, :]
    cache = torch.cat((freqs.cos(), freqs.sin()), -1).to(device)
    pos = torch.randint(0, positions, (rows,), device=device)
    return qg, k, wq, wk, cache, pos


def _flash_qk_eager(qg, k, wq, wk, cache, pos, hd=256, rd=64):
    def norm(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w.float())).half()

    def rope(x):
        cos, sin = cache[pos].chunk(2, -1)
        cos, sin = torch.cat((cos, cos), -1)[:, None], torch.cat((sin, sin), -1)[:, None]
        xr, xp = x[..., :rd], x[..., rd:]
        rot = torch.cat((-xr[..., rd // 2:], xr[..., :rd // 2]), -1)
        return torch.cat(((xr.float() * cos + rot.float() * sin).half(), xp), -1)

    return rope(norm(qg[..., :hd], wq)).flatten(1), rope(norm(k, wk)).flatten(1)


def _flash_kernel(rows, pos_dtype=torch.int64, weight_dtype=torch.float16):
    return glue.qk_norm_rope_kernel(16, 2, 256, 64, 4096, 1e-6, torch.float16, weight_dtype, True, True, pos_dtype)


@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.float32])
def test_flash_next_qk_prep_reference_matches_eager(weight_dtype):
    qg, k, wq, wk, cache, pos = _flash_qk(3, "cpu", weight_dtype=weight_dtype)
    got = reference.evaluate(_flash_kernel(3, weight_dtype=weight_dtype).plan.graph, {"q": qg.flatten(1), "k": k.flatten(1), "cos_sin": cache,
                                                           "positions": pos, "q_norm_weight": wq, "k_norm_weight": wk})
    q, kk = _flash_qk_eager(qg, k, wq, wk, cache, pos)
    torch.testing.assert_close(got["q_out"], q, rtol=0, atol=0)
    torch.testing.assert_close(got["k_out"], kk, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.float32])
def test_flash_next_qk_prep_matches_the_library_norms_and_rope(rows, weight_dtype):
    from freetoken.layers.norm import GemmaPlusOneRMSNorm
    from freetoken.layers.rotary import RotaryEmbedding

    qg, k, wq, wk, cache, pos = _flash_qk(rows, "cuda", weight_dtype=weight_dtype)
    got = _flash_kernel(rows, weight_dtype=weight_dtype)({"q": qg.flatten(1), "k": k.flatten(1), "cos_sin": cache, "positions": pos,
                               "q_norm_weight": wq, "k_norm_weight": wk})
    qn, kn = GemmaPlusOneRMSNorm(256, 1e-6), GemmaPlusOneRMSNorm(256, 1e-6)
    qn.weight, kn.weight = wq, wk
    q = qg[..., :256].contiguous()
    k2 = k.contiguous()
    qn.forward_inplace(q)
    kn.forward_inplace(k2)
    q, k2 = RotaryEmbedding(256, 64, cache, is_neox=True).forward(pos, q.view(rows, -1), k2.view(rows, -1))
    torch.testing.assert_close(got["q_out"], q, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got["k_out"], k2, rtol=1e-2, atol=1e-2)


@cuda
@pytest.mark.parametrize("ratio,rows", [(4, 1), (128, 4)])
def test_compressor_pool_norm_matches_gated_pool_then_rmsnorm(ratio, rows):
    from freetoken.kernel.triton.dsv4.compress import gated_pool
    from freetoken.kernel.triton.norm import rmsnorm

    kv = torch.randn(rows, ratio, 512, device="cuda")
    score = torch.randn_like(kv) * 5
    w = (torch.randn(512, device="cuda") * 0.1 + 1).bfloat16()
    kernel = glue.softmax_pool_norm_kernel(ratio, 512, 1e-6, torch.float32, torch.bfloat16, torch.bfloat16)
    got = kernel({"kv": kv.flatten(1), "score": score.flatten(1), "w": w})["output"]
    want = rmsnorm(gated_pool(kv, score, torch.bfloat16).view(rows, 512), w, 1e-6)
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)


@cuda
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_shared_down_requires_exact_measurement_and_preserves_swiglu(monkeypatch, tmp_path, rows, dtype):
    from freetoken.fusion import tune
    from freetoken.layers.linear import LinearReplicated
    from freetoken.layers.quantization.linear.base import LinearConfig
    from freetoken.layers.quantization.linear.gguf import GGUFLinearMethod
    from freetoken.layers.quantization.ggml_types import Segment, segment_param
    from freetoken.layers.quantization.requant import quantize_iq4_nl

    if not torch.version.hip:
        pytest.skip("native HIP backend")
    from freetoken.distributed import info
    monkeypatch.setattr(info, "_TP_INFO", info.DistributedInfo(0, 1))
    monkeypatch.setenv("FT_NATIVE_SHARED_DOWN", "1")
    monkeypatch.setattr(tune, "_PATH", tmp_path / "tuned.json")
    tune._write({})
    torch.manual_seed(223)
    k, n = 96, 11
    down = LinearReplicated(k, n, False)
    down.quant_method = GGUFLinearMethod(LinearConfig(k, n))
    down._ggml_segments = [Segment(20, 0, 1, 0, n)]
    setattr(down, segment_param(0), quantize_iq4_nl(torch.randn(n, k, device="cuda") * .03))
    gu = torch.randn(rows, 2 * k, device="cuda", dtype=dtype)
    kernel = glue.native_shared_down_kernel(k, n, gu.dtype, gu.device.index)
    region, _ = glue.shared_down_binding(down, gu.dtype, gu.device)
    try:
        region.prepare(gu.device)
        assert glue.native_shared_down(gu, down) is None
        tune.record(kernel, rows, [glue.KernelConfig()], 1.0)
        assert glue.native_shared_down(gu, down) is None
        tune.record_library([kernel], rows, 10.0)
        region.prepare(gu.device)
        got = glue.native_shared_down(gu, down)
        feed = {"gu": gu, "w": getattr(down, segment_param(0))[:n]}
        torch.testing.assert_close(got, reference.evaluate(kernel.graph, feed)["output"], rtol=2e-3, atol=2e-3)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = glue.native_shared_down(gu, down)
        graph.replay()
        torch.testing.assert_close(captured, got, rtol=0, atol=0)
        gu.mul_(.5)
        graph.replay()
        torch.testing.assert_close(captured, reference.evaluate(kernel.graph, feed)["output"], rtol=2e-3, atol=2e-3)
        assert glue.native_shared_down(gu[:1].expand(rows % 4 + 1, -1).contiguous(), down) is None
        down.bias = torch.zeros(n, device="cuda", dtype=gu.dtype)
        assert glue.native_shared_down(gu, down) is None
        down.bias = None
        monkeypatch.setenv("FT_NATIVE_SHARED_DOWN", "0")
        assert glue.native_shared_down(gu, down) is None
    finally:
        tune._write({})


@cuda
def test_model_region_declaration_prepares_shared_expert_before_capture(monkeypatch, tmp_path):
    from transformers import Qwen3Config
    from freetoken.distributed import info
    from freetoken.fusion import tune
    from freetoken.fusion.backend import prepare_model
    from freetoken.models.qwen3.config import parse_config
    from freetoken.models.qwen3_5_moe.moe import _SharedExpert
    from freetoken.layers.quantization.linear.base import LinearConfig
    from freetoken.layers.quantization.linear.gguf import GGUFLinearMethod
    from freetoken.layers.quantization.ggml_types import Segment, segment_param
    from freetoken.layers.quantization.requant import quantize_iq4_nl

    if not torch.version.hip:
        pytest.skip("native HIP backend")
    monkeypatch.setattr(info, "_TP_INFO", info.DistributedInfo(0, 1))
    monkeypatch.setenv("FT_NATIVE_SHARED_DOWN", "1")
    monkeypatch.setenv("FT_FUSION_BACKEND_CACHE", str(tmp_path / "backends"))
    monkeypatch.setattr(tune, "_PATH", tmp_path / "tuned.json")
    tune._write({})
    config = parse_config(Qwen3Config(hidden_size=32, intermediate_size=96, num_hidden_layers=1,
                                     num_attention_heads=2, num_key_value_heads=2, head_dim=16, vocab_size=64))
    shared = _SharedExpert(config, 32, 96, prefix="test.shared_expert")
    shared.gate_up_proj.weight = torch.randn(192, 32, device="cuda", dtype=torch.float16) * .03
    down = shared.down_proj
    down.quant_method = GGUFLinearMethod(LinearConfig(96, 32))
    down._ggml_segments = [Segment(20, 0, 1, 0, 32)]
    setattr(down, segment_param(0), quantize_iq4_nl(torch.randn(32, 96, device="cuda") * .03))
    reports = prepare_model(shared, torch.float16, shared.gate_up_proj.weight.device)
    assert len(reports) == 1
    region = shared.fusion_regions(torch.float16, shared.gate_up_proj.weight.device)[0][1]
    assert region.is_prepared(shared.gate_up_proj.weight.device)
    kernel = glue.native_shared_down_kernel(96, 32, torch.float16, shared.gate_up_proj.weight.device.index)
    try:
        tune.record(kernel, 2, [glue.KernelConfig()], 1.0)
        tune.record_library([kernel], 2, 10.0)
        region.prepare(shared.gate_up_proj.weight.device)
        x = torch.randn(2, 32, device="cuda", dtype=torch.float16)
        gu = shared.gate_up_proj.forward(x)
        feed = {"gu": gu, "w": getattr(down, segment_param(0))}
        expected = reference.evaluate(region.graph, feed)["output"]
        torch.testing.assert_close(shared.forward(x), expected, rtol=2e-3, atol=2e-3)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = shared.forward(x)
        x.mul_(.5)
        graph.replay()
        torch.testing.assert_close(captured, shared.forward(x), rtol=0, atol=0)
    finally:
        tune._write({})


def test_a_tiled_q8_kernel_writes_its_own_padding():
    kernel = glue.act_mul_q8_kernel("silu", 640, torch.float16)  # 640 values pad to 1024: 12 blocks of zeros
    assert kernel.plan.q8_pad_written == {"xq"} and kernel.built[0].chunk_size == 1024
    assert not any(padded for _, _, _, padded in kernel._allocations)  # so the output is not zero filled first
    exact = glue.act_mul_q8_kernel("silu", 512, torch.float16)
    assert exact.plan.q8_pad_written == set() and exact.built[0].chunk_size == 512


@cuda
@pytest.mark.parametrize("rows", [1, 3])
def test_padded_act_q8_matches_the_library_quantizer_including_the_pad(rows):
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.activation import silu_and_mul

    torch.manual_seed(rows)
    gu = torch.randn(rows, 1280, device="cuda", dtype=torch.float16) * 3
    kernel = glue.act_mul_q8_kernel("silu", 640, torch.float16)
    want = ggml.quantize_q8_1(silu_and_mul(gu))
    for block_k in (32, 256, 1024):
        torch.full((rows, want.shape[1]), 0x55, dtype=torch.uint8, device="cuda")  # dirty the allocator's next block
        xq = kernel({"gu": gu}, [glue.KernelConfig(block_k=block_k, num_warps=4)])["xq"]
        assert xq.shape == want.shape and torch.equal(xq[:, 20 * 36:], torch.zeros_like(xq[:, 20 * 36:]))
        _close_q8(xq, want)
