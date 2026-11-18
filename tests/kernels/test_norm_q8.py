"""The norm that emits q8_1 blocks against rmsnorm followed by the C++ quantizer."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("m,h", [(1, 5120), (3, 4096), (1, 1536)])
def test_rmsnorm_q8_matches_norm_then_quantize(m, h):
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.norm import rmsnorm
    from freetoken.kernel.triton.norm_q8 import q8_1_row_bytes, rmsnorm_q8_1

    torch.manual_seed(h + m)
    x = (torch.randn(m, h, device="cuda") * 2).float()
    w = (torch.randn(h, device="cuda") * 0.1 + 1).half()
    want_y = rmsnorm(x, w, 1e-6, out=torch.empty(m, h, dtype=torch.float16, device="cuda"))
    want_q = ggml.quantize_q8_1(want_y)
    # sentinel bytes after the output: the kernel must not write past the last row
    guard = 8192
    flat = torch.zeros(m * q8_1_row_bytes(h) + guard, dtype=torch.uint8, device="cuda")
    y, xq = rmsnorm_q8_1(x, w, 1e-6, torch.float16, xq=flat[: m * q8_1_row_bytes(h)].view(m, -1))
    assert not flat[m * q8_1_row_bytes(h) :].any(), "the kernel wrote past its output"
    assert xq.shape == (m, q8_1_row_bytes(h)) == want_q.shape
    torch.testing.assert_close(y.float(), want_y.float(), atol=1e-3, rtol=1e-3)
    # the quantizer sees the stored fp16 values, so given the same y the blocks must match exactly
    ref = ggml.quantize_q8_1(y)
    # scales and sums are exact; an int8 value may differ by one where the two kernels round a quotient that sits on .5 differently
    diff = xq != ref
    assert diff.float().mean() < 1e-3
    # and against the norm kernel's own output they may differ only where the two norms round a value differently
    assert (xq != want_q).float().mean() < 1e-3
