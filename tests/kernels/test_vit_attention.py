"""Fused vision-tower attention against SDPA."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("heads,lq,lk,d", [(16, 300, 300, 72), (4, 77, 1000, 72), (2, 129, 64, 64), (3, 50, 70, 80)])
def test_vit_attention_matches_sdpa(heads, lq, lk, d):
    from freetoken.kernel.triton.vit_attention import vit_attention

    torch.manual_seed(0)
    dt = torch.float16
    # q as a strided view out of a fused [L, 3, heads, d] projection, as the tower hands it over
    qkv = torch.randn(max(lq, lk), 3, heads, d, device="cuda", dtype=dt)
    q = qkv[:lq, 0].transpose(0, 1)
    k, v = (torch.randn(heads, lk, d, device="cuda", dtype=dt) for _ in range(2))
    out = vit_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float()).transpose(0, 1)
    assert out.shape == (lq, heads, d) and out.is_contiguous()
    torch.testing.assert_close(out.float(), ref, atol=2e-3, rtol=2e-3)
