"""The one-launch TurboQuant row store against the multi-kernel path it replaces (norm, divide, rotation GEMM, pack)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("rows,d", [(1, 512), (4, 512), (3, 128)])
def test_fused_store_matches_the_unfused_store(monkeypatch, rows, d):
    from freetoken.kernel.triton.dsv4 import pack
    from freetoken.kernel.triton.turboquant import gaussian_centroids, hadamard_rotation

    torch.manual_seed(rows + d)
    device = torch.device("cuda")
    rotation = hadamard_rotation(d, device)
    _, mids = gaussian_centroids(d)
    mids = mids.to(device).contiguous()
    x = (torch.randn(rows, d, device=device) * 3).half()
    slots = torch.tensor([5, 2, 9, 0][:rows], dtype=torch.int32, device=device)
    pools = []
    for fused in (False, True):
        monkeypatch.setattr(pack, "_FUSED_PACK", fused)
        pool = torch.zeros(12, d // 2 + 2, dtype=torch.uint8, device=device)
        pack.pack_turboquant_rows(x, pool, slots, rotation, mids)
        pools.append(pool)
    ref, got = pools
    assert torch.equal(ref[:, d // 2 :], got[:, d // 2 :])  # the fp16 norms
    codes_ref = torch.stack([ref[:, : d // 2] & 0xF, ref[:, : d // 2] >> 4], dim=-1)
    codes_got = torch.stack([got[:, : d // 2] & 0xF, got[:, : d // 2] >> 4], dim=-1)
    # accumulation order differs, so a value sitting on a bucket boundary may land one code over
    assert (codes_ref != codes_got).float().mean() < 2e-3
    assert (codes_ref.int() - codes_got.int()).abs().max() <= 1


@pytest.mark.parametrize("rows,d", [(1, 512), (4, 512), (16, 512), (3, 128)])
def test_hadamard_store_matches_the_dense_store(monkeypatch, rows, d):
    """A Hadamard rotation stores through the fast transform (one launch, no rotation read): same norms, codes at most one bucket
    apart where a value sits on a boundary, as for the dense fused kernel."""
    from freetoken.kernel.triton import hadamard
    from freetoken.kernel.triton.dsv4 import pack
    from freetoken.kernel.triton.turboquant import gaussian_centroids, hadamard_rotation

    torch.manual_seed(rows * 7 + d)
    device = torch.device("cuda")
    rotation = hadamard_rotation(d, device)
    mids = gaussian_centroids(d)[1].to(device).contiguous()
    x = (torch.randn(rows, d, device=device) * 3).half()
    slots = torch.arange(rows, dtype=torch.int32, device=device).flip(0)
    pools = []
    for fast in (False, True):
        monkeypatch.setattr(hadamard, "ENABLED", fast)
        monkeypatch.setattr(pack, "_FUSED_PACK", False)
        pool = torch.zeros(rows + 2, d // 2 + 2, dtype=torch.uint8, device=device)
        pack.pack_turboquant_rows(x, pool, slots, rotation, mids)
        pools.append(pool)
    ref, got = pools
    assert torch.equal(ref[:, d // 2 :], got[:, d // 2 :])
    codes = lambda p: torch.stack([p[:, : d // 2] & 0xF, p[:, : d // 2] >> 4], dim=-1).int()
    assert (codes(ref) != codes(got)).float().mean() < 2e-3 and (codes(ref) - codes(got)).abs().max() <= 1


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("rows,d", [(64, 512), (5, 128), (1, 512)])
def test_rotate_rows_matches_the_torch_expression(transpose, rows, d):
    from freetoken.kernel.triton.dsv41.sparse_attn import rotate_rows
    from freetoken.kernel.triton.turboquant import hadamard_rotation

    torch.manual_seed(d + rows)
    rotation = hadamard_rotation(d, torch.device("cuda"))
    x = torch.randn(rows, d, device="cuda").half()
    want = torch.matmul(x.float(), rotation.T if transpose else rotation).half()
    got = rotate_rows(x, rotation, transpose=transpose)
    assert got.dtype == x.dtype and got.shape == x.shape
    torch.testing.assert_close(got.float(), want.float(), atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("b,k,ratio", [(1, 512, 4), (3, 1024, 128), (2, 100, 4)])
def test_positions_to_rows_counts_match_the_torch_expression(b, k, ratio):
    from freetoken.attention.dsv41_sparse import DSV41SparseAttnBackend
    from freetoken.kernel.triton.dsv41.rows import positions_to_rows_counts

    torch.manual_seed(k)
    w = 4096
    locs = torch.randint(0, 100000, (b, w), dtype=torch.int32, device="cuda")
    locs[:, ::7] = -1  # unmapped locations
    positions = torch.randint(0, w // ratio, (b, 1, k), dtype=torch.int32, device="cuda")
    positions[..., k - k // 5 :] = -1  # a masked tail
    want_rows = DSV41SparseAttnBackend.positions_to_rows(positions, locs, ratio).to(torch.int32)
    want_counts = (positions >= 0).sum(dim=-1, dtype=torch.int32)
    rows, counts = positions_to_rows_counts(positions, locs, ratio)
    assert torch.equal(rows, want_rows) and torch.equal(counts, want_counts)
