"""Traced Qwen3 residual boundaries against the original torch norm."""

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from freetoken.fusion.reference import evaluate
from freetoken.models.qwen3.fusion import TracedRMSNormFused, activation_kernel, norm_kernel


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU"))])
def test_residual_boundary_matches_torch(dtype, has_residual, device):
    torch.manual_seed(37)
    x = torch.randn(4, 1024, device=device, dtype=dtype)
    residual = torch.randn_like(x) if has_residual else None
    reference = Qwen3RMSNorm(1024).to(device=device, dtype=dtype)
    with torch.no_grad():
        reference.weight.copy_(torch.randn_like(reference.weight))
    combined = x + residual if has_residual else x
    expected = reference(combined)
    if device == "cuda":
        layer = TracedRMSNormFused(1024, 1e-6)
        layer.weight = reference.weight
        actual, actual_residual = layer.forward(x, residual)
    else:
        kernel = norm_kernel(1024, 1e-6, dtype, has_residual)
        feed = {"hidden_states": x, "weight": reference.weight}
        if has_residual:
            feed["residual"] = residual
        outputs = evaluate(kernel.plan.graph, feed)
        actual = outputs["normalized" if has_residual else "output"]
        actual_residual = outputs["residual_out"] if has_residual else x
    torch.testing.assert_close(actual_residual, combined, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=2e-3 if device == "cuda" else 0, atol=2e-3 if device == "cuda" else 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU"))])
def test_activation_keeps_the_reference_silu_rounding(dtype, device):
    torch.manual_seed(43)
    gu = torch.randn(4, 6144, device=device, dtype=dtype)
    gate, up = gu.chunk(2, -1)
    expected = torch.nn.functional.silu(gate) * up
    kernel = activation_kernel(6144, dtype)
    got = kernel({"gu": gu}) if device == "cuda" else evaluate(kernel.plan.graph, {"gu": gu})
    torch.testing.assert_close(got["output"], expected, rtol=2e-3 if device == "cuda" else 0,
                               atol=2e-3 if device == "cuda" else 0)
