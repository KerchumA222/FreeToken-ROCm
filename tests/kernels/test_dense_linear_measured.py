"""Unquantized linears take the measured backend and tiles for their shape (fusion.library, case small_gemv)."""

import pytest
import torch

requires_hip = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None, reason="needs a HIP GPU")


@requires_hip
@pytest.mark.parametrize("rows", [1, 3, 8])
def test_both_backends_and_any_tile_agree(rows):
    from freetoken.kernel.triton.small_gemv import dense_linear

    torch.manual_seed(rows)
    x = torch.randn(rows, 2560, device="cuda").half()
    w = (torch.randn(640, 2560, device="cuda") * 0.02).half()
    want = torch.nn.functional.linear(x, w).float()
    for params in ({"backend": "library"}, {"backend": "small", "block_n": 2, "block_k": 1024, "warps": 2},
                   {"backend": "small", "block_n": 8, "block_k": 256, "warps": 8}):
        torch.testing.assert_close(dense_linear(x, w, tuning=params).float(), want, rtol=2e-3, atol=2e-3)


@requires_hip
def test_a_measurement_decides_and_the_flag_only_covers_unmeasured_shapes(monkeypatch):
    from freetoken.kernel.triton import small_gemv as sg
    from freetoken.layers.quantization.linear import unquantized

    calls = []
    monkeypatch.setattr(sg, "small_gemv", lambda *a, **k: calls.append(k) or torch.zeros(a[0].shape[0], a[1].shape[0], dtype=a[0].dtype,
                                                                                            device=a[0].device))
    layer = type("L", (), {})()
    layer.weight, layer.bias = (torch.randn(64, 256, device="cuda") * 0.02).half(), None
    x = torch.randn(1, 256, device="cuda").half()
    kernel = unquantized.TorchLinearKernel()
    monkeypatch.setattr(sg, "_measured", lambda rows, w, x: None)
    monkeypatch.setattr(unquantized.ENV.SMALL_GEMV, "value", False)
    monkeypatch.setattr(unquantized.ENV.PREFILL_GEMM_PICK, "value", False)
    kernel.apply(layer, x)
    assert calls == []  # unmeasured, flag off: the library, as before
    monkeypatch.setattr(sg, "_measured", lambda rows, w, x: {"backend": "small", "block_n": 4, "block_k": 512, "warps": 2})
    kernel.apply(layer, x)
    assert calls == [{"block_n": 4, "block_k": 512, "num_warps": 2}]  # measured: this kernel, with the measured tiles
