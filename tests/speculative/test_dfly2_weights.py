"""DFly2 expert repack: the ggml MXFP4 rows decode to the checkpoint's e2m1 values times their e8m0 scales."""

from __future__ import annotations

import numpy as np
import torch

from freetoken.speculative.dfly2_weights import repack_e2m1_to_mxfp4
from freetoken.speculative.gguf_weights import _dequantize_mxfp4

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def _reference(weight: np.ndarray, scale: np.ndarray) -> torch.Tensor:
    """AngelSpec's ``dequant_fp4_packed``: low nibble first, ``2 ** (e - 127)`` per 32 values."""
    packed = torch.from_numpy(weight)
    values = torch.stack([E2M1[(packed & 0x0F).long()], E2M1[(packed >> 4).long()]], dim=-1).flatten(-2)
    factor = torch.exp2(torch.from_numpy(scale).float() - 127).repeat_interleave(32, 1)
    return values * factor


def test_repack_matches_reference_dequant():
    rng = np.random.default_rng(0)
    n, k = 24, 256
    weight = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
    scale = rng.integers(110, 140, size=(n, k // 32), dtype=np.uint8)
    rows = repack_e2m1_to_mxfp4(weight, scale)
    assert rows.shape == (n, k // 32 * 17)
    got = _dequantize_mxfp4(rows, k, torch.device("cpu"))
    torch.testing.assert_close(got, _reference(weight, scale), rtol=0, atol=0)
