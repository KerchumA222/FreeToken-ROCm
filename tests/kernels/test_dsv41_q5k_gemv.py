"""q5k_gemv against ggml's own dequantization (and the CPU reference) for decode-sized row counts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from freetoken.kernel.triton.dsv41.q5k_gemv import Q5K_BLOCK_BYTES, Q5K_GEMV_MAX_M, q5k_gemv
from freetoken.layers.quantization.ggml_types import dequantize_cpu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
Q5_K = 13


def _packed(rows: int, k: int, seed: int) -> np.ndarray:
    raw = np.random.default_rng(seed).integers(0, 256, (rows, k // 256 * Q5K_BLOCK_BYTES), dtype=np.uint8)
    blocks = raw.reshape(rows, k // 256, Q5K_BLOCK_BYTES)
    blocks[..., :4] = np.array([[np.float16(0.02), np.float16(0.01)]], dtype=np.float16).view(np.uint8)  # finite d and dmin
    return raw


@pytest.mark.parametrize("t", list(range(1, Q5K_GEMV_MAX_M + 1)))
@pytest.mark.parametrize("rows,k", [(1024, 4096), (37, 512), (5, 256)])
def test_matches_the_dequantized_reference(t, rows, k):
    raw = _packed(rows, k, seed=rows + t)
    ref = torch.from_numpy(dequantize_cpu(raw, Q5_K, k)).double()
    x = torch.randn(t, k, dtype=torch.float16)
    want = x.double() @ ref.T
    got = q5k_gemv(x.cuda(), torch.from_numpy(raw).cuda()).double().cpu()
    assert got.shape == want.shape and got.dtype == torch.float64
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-2 * float(want.abs().max()) / 100)


def test_rows_beyond_the_requested_count_are_ignored():
    raw = _packed(40, 512, seed=3)  # 8 extra rows stand in for the kernels' zero tail
    x = torch.randn(1, 512, dtype=torch.float16).cuda()
    full = q5k_gemv(x, torch.from_numpy(raw).cuda(), rows=40)
    head = q5k_gemv(x, torch.from_numpy(raw).cuda(), rows=32)
    assert head.shape == (1, 32) and torch.equal(head, full[:, :32])
