"""The fast Walsh-Hadamard transform equals the dense TurboQuant rotation it replaces, within fp32 rounding."""

import pytest
import torch

from freetoken.kernel.triton.turboquant import hadamard_rotation

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_the_rotation_records_its_signs():
    r = hadamard_rotation(16, torch.device("cpu"))
    s = r._ft_hadamard_signs
    h = torch.ones(1, 1)
    while h.shape[0] < 16:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    assert torch.equal(r, (s[:, None] * h) / 4)


@requires_cuda
@pytest.mark.parametrize("d", [64, 256, 512])
@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fast_transform_matches_the_dense_product(d, transpose, dtype):
    from freetoken.kernel.triton.hadamard import hadamard_rows, rotate_f32, signs_of

    r = hadamard_rotation(d, torch.device("cuda"))
    assert signs_of(r) is not None
    x = torch.randn(3, 37, d, device="cuda").to(dtype)
    exact = x.double() @ (r.double().T if transpose else r.double())
    got = hadamard_rows(x, signs_of(r), transpose=transpose)
    assert got.dtype == dtype and got.shape == x.shape
    torch.testing.assert_close(got.double(), exact.to(dtype).double(), rtol=0, atol=float(exact.abs().max()) * 4e-3)
    f32 = rotate_f32(x, r, transpose=transpose)
    assert f32.dtype == torch.float32 and f32.is_contiguous()
    torch.testing.assert_close(f32.double(), exact, rtol=0, atol=2e-5 * float(exact.abs().max()))
    strided = torch.randn(5, 2 * d, device="cuda").to(dtype)[:, ::2]  # a non-unit inner stride is copied first
    torch.testing.assert_close(hadamard_rows(strided, signs_of(r), transpose=transpose).double(),
                               (strided.double() @ (r.double().T if transpose else r.double())).to(dtype).double(),
                               rtol=0, atol=float(strided.abs().max()) * 0.05)


@requires_cuda
def test_any_other_rotation_keeps_the_dense_product():
    from freetoken.kernel.triton.hadamard import rotate_f32, signs_of

    q = torch.linalg.qr(torch.randn(64, 64, device="cuda"))[0]
    assert signs_of(q) is None
    x = torch.randn(4, 64, device="cuda").half()
    assert torch.equal(rotate_f32(x, q), torch.matmul(x.float(), q.T).contiguous())
