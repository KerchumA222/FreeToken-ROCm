"""Requantize-at-load for packed GGUF linears (layers/quantization/requant.py, FT_GGUF_REQUANT)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.layers.quantization.ggml_types import Segment, dequantize_cpu, row_bytes, segment_param
from freetoken.layers.quantization.linear import gguf as gguf_linear
from freetoken.layers.quantization.requant import IQ4_NL, IQ4_NL_VALUES, quantize_iq4_nl, quantize_q4_0


def test_iq4_nl_rows_decode_with_the_reference_decoder_and_beat_q4_0():
    torch.manual_seed(0)
    x = torch.randn(16, 512) * 0.03
    packed = quantize_iq4_nl(x)
    assert packed.shape == (16, row_bytes(IQ4_NL, 512))
    back = torch.from_numpy(dequantize_cpu(packed, IQ4_NL, 512))
    q4 = torch.from_numpy(dequantize_cpu(quantize_q4_0(x), 2, 512))
    assert (back - x).norm() < (q4 - x).norm() < 0.12 * x.norm()
    # every decoded value is the block's scale times a codebook entry
    d = packed.view(16, 16, 18)[..., :2].contiguous().view(torch.float16).float()
    ratio = back.view(16, 16, 32) / d
    assert all(min(abs(float(r) - c) for c in IQ4_NL_VALUES) < 1e-3 for r in ratio.flatten()[:200])
    assert torch.equal(torch.from_numpy(dequantize_cpu(quantize_iq4_nl(torch.zeros(1, 32)), IQ4_NL, 32)), torch.zeros(1, 32))


def test_the_plan_reads_formats_and_rejects_an_unknown_target(monkeypatch):
    gguf_linear._requant_plan.cache_clear()
    monkeypatch.setenv(gguf_linear.REQUANT_ENV, "q6_k:iq4_nl,q5_k:q4_0")
    assert gguf_linear._requant_plan() == ({14: 20, 13: 2}, 4.0, False)
    gguf_linear._requant_plan.cache_clear()
    monkeypatch.setenv(gguf_linear.REQUANT_ENV, "q6_k:q3_k")
    with pytest.raises(ValueError):
        gguf_linear._requant_plan()
    gguf_linear._requant_plan.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_layer_is_served_from_its_requantized_copy(monkeypatch, tmp_path):
    from freetoken.kernel import ggml

    monkeypatch.setenv("FT_REQUANT_CACHE", str(tmp_path))
    monkeypatch.setenv(gguf_linear.REQUANT_ENV, "q4_0:iq4_nl")
    monkeypatch.setenv("FT_GGUF_REQUANT_MIN_MB", "0")
    gguf_linear._requant_plan.cache_clear()
    torch.manual_seed(1)
    n, k = 512, 1024
    dense = torch.randn(n, k, device="cuda") * 0.03
    kernel = gguf_linear.GgmlLinearKernel()
    layer = SimpleNamespace(_ggml_segments=[Segment(2, 0, 1, 0, n)], bias=None, quant_method=SimpleNamespace(cfg=SimpleNamespace(in_features=k)))
    setattr(layer, segment_param(0), quantize_q4_0(dense))
    x = torch.randn(3, k, device="cuda", dtype=torch.float16)
    before = kernel.apply(layer, x).float()
    assert gguf_linear.requantize_segments(layer) == 1
    assert layer._ggml_segments[0].ggml_type == IQ4_NL and getattr(layer, segment_param(0)).shape[1] == row_bytes(IQ4_NL, k)
    after = kernel.apply(layer, x).float()
    served = ggml.dequantize(getattr(layer, segment_param(0))[:n].contiguous(), IQ4_NL, k, torch.float32)
    assert (after - x.float() @ served.t()).norm() < 0.02 * after.norm()  # the kernel runs the new format
    assert (after - before).norm() < 0.2 * before.norm()  # and it is the same matrix, to 4-bit accuracy
    assert gguf_linear.requantize_segments(layer) == 0 and len(list(tmp_path.glob("*.bin"))) == 1
    gguf_linear._requant_plan.cache_clear()


def test_cache_identity_covers_rows_outside_the_old_sample():
    from freetoken.layers.quantization.requant import _fingerprint

    w = torch.zeros(256, 18, dtype=torch.uint8)
    original = _fingerprint(w, 2, 32, IQ4_NL)
    changed = w.clone()
    changed[1, 5] = 1
    assert _fingerprint(changed, 2, 32, IQ4_NL) != original
    assert _fingerprint(w.clone(), 2, 32, IQ4_NL) == original


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rows", [1, 3, 8, 9])
def test_a_float_segment_beside_a_packed_one_matches_the_reference(rows):
    """Qwen4 GSQ-RCO's QSA qkv: a packed q run and a float k|v run in one module; decode sizes take the small GEMV, larger ones mm."""
    torch.manual_seed(2)
    n_q, n_kv, k = 256, 128, 512
    wq = torch.randn(n_q, k, device="cuda") * 0.03
    wkv = (torch.randn(n_kv, k, device="cuda") * 0.03).half()
    layer = SimpleNamespace(_ggml_segments=[Segment(2, 0, 1, 0, n_q), Segment(1, 1, 1, n_q, n_kv)], bias=None, ggml_scale=None)
    setattr(layer, segment_param(0), quantize_q4_0(wq.cpu()).cuda())
    setattr(layer, segment_param(1), wkv)
    x = torch.randn(rows, k, device="cuda", dtype=torch.float16)
    y = gguf_linear.GgmlLinearKernel().apply(layer, x).float()
    assert y.shape == (rows, n_q + n_kv)
    ref = x.float() @ wkv.float().t()
    assert (y[:, n_q:] - ref).abs().max() < 2e-2 * ref.abs().max()
