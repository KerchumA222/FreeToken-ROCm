"""Fused hyper-connection kernels against the separate launches they replace (Qwen3.8-Flash-Next shapes)."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HIDDEN, HC = 2560, 4


@pytest.mark.parametrize("rows", [1, 4, 33])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_combine_norm_matches_combine_then_norm(rows: int, dtype: torch.dtype) -> None:
    from freetoken.kernel.triton.hc import grouped_gemma_rmsnorm, hc_combine, hc_combine_norm

    gen = torch.Generator(device="cuda").manual_seed(rows)
    R = torch.randn(rows, HC * HIDDEN, device="cuda", dtype=dtype, generator=gen)
    y = torch.randn(rows, HIDDEN, device="cuda", dtype=dtype, generator=gen)
    s = torch.randn(rows, HC, device="cuda", dtype=dtype, generator=gen)
    w = 0.1 * torch.randn(HC * HIDDEN, device="cuda", dtype=dtype, generator=gen)

    combined = hc_combine(R, y, s, HC)
    normed = grouped_gemma_rmsnorm(combined, w, 1e-6, HC)
    fused_combined, fused_normed = hc_combine_norm(R, y, s, w, 1e-6, HC)

    torch.testing.assert_close(fused_combined, combined, rtol=0, atol=0)
    # same fp32 math, different reduction order: at most one output ulp apart
    torch.testing.assert_close(fused_normed, normed, rtol=1e-2, atol=1e-2)
