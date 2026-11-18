"""grouped_gemv against the reference's grouped einsum ``tgd,grd->tgr`` for decode-sized row counts."""

from __future__ import annotations

import pytest
import torch

from freetoken.kernel.triton.dsv41.grouped_gemv import GROUPED_GEMV_MAX_M, grouped_gemv

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("t", list(range(1, GROUPED_GEMV_MAX_M + 1)))
@pytest.mark.parametrize("groups,n,k", [(8, 1024, 4096), (4, 20, 192), (1, 7, 64)])
def test_matches_grouped_einsum(dtype, t, groups, n, k):
    torch.manual_seed(t * 100 + groups)
    x = torch.randn(t, groups, k, device="cuda", dtype=dtype)
    w = torch.randn(groups * n, k, device="cuda", dtype=dtype) * 0.05
    want = torch.einsum("tgd,grd->tgr", x, w.view(groups, n, k)).flatten(1)
    got = grouped_gemv(x, w)
    assert got.shape == want.shape and got.dtype == want.dtype
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)


def test_strided_activation():
    x = torch.randn(2, 4, 256, device="cuda", dtype=torch.float16)[:, :, :192]
    w = torch.randn(4 * 16, 192, device="cuda", dtype=torch.float16) * 0.05
    want = torch.einsum("tgd,grd->tgr", x, w.view(4, 16, 192)).flatten(1)
    torch.testing.assert_close(grouped_gemv(x, w).float(), want.float(), rtol=2e-2, atol=2e-2)
