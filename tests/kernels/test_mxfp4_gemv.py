"""mxfp4_gemv against the torch dequantization the draft weights loader uses."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from freetoken.kernel.triton.mxfp4_gemv import MXFP4_BLOCK_BYTES, MXFP4_GEMV_MAX_M, mxfp4_gemv
from freetoken.speculative.gguf_weights import _dequantize_mxfp4

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _packed(rows: int, k: int, seed: int) -> np.ndarray:
    raw = np.random.default_rng(seed).integers(0, 256, (rows, k // 32 * MXFP4_BLOCK_BYTES), dtype=np.uint8)
    raw.reshape(rows, k // 32, MXFP4_BLOCK_BYTES)[..., 0] = np.random.default_rng(seed + 1).integers(118, 128, (rows, k // 32), dtype=np.uint8)
    return raw


@pytest.mark.parametrize("t", list(range(1, MXFP4_GEMV_MAX_M + 1)))
@pytest.mark.parametrize("rows,k", [(1024, 5120), (37, 2304), (5, 32)])
def test_matches_the_dequantized_reference(t, rows, k):
    raw = _packed(rows, k, seed=rows + t)
    ref = _dequantize_mxfp4(raw, k, torch.device("cuda")).double()
    x = torch.randn(t, k, dtype=torch.float16).cuda()
    want = x.double() @ ref.T
    got = mxfp4_gemv(x, torch.from_numpy(raw).cuda()).double()
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3 * float(want.abs().max()))
