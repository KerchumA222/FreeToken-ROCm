"""Decode-time map from the indexer's compressed positions to global main-pool rows, and the count of live picks, in one launch.

The torch expression (``DSV41SparseAttnBackend.positions_to_rows`` plus the pick count) is about a dozen tiny kernels per indexer layer:
casts, a multiply, two clamps, a gather, a floor divide and two masks. In a captured graph each costs a few microseconds of dispatch gap.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _positions_to_rows_kernel(pos_ptr, locs_ptr, rows_ptr, counts_ptr, K, W, ratio, stride_lb,
                              BLOCK_K: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK_K)
    m = k < K
    pos = tl.load(pos_ptr + b * K + k, mask=m, other=-1).to(tl.int64)
    idx = tl.minimum(tl.maximum(pos * ratio, 0), W - 1)
    full = tl.load(locs_ptr + b * stride_lb + idx, mask=m, other=-1).to(tl.int64)
    rows = tl.where((pos < 0) | (full < 0), -1, full // ratio)
    tl.store(rows_ptr + b * K + k, rows.to(tl.int32), mask=m)
    tl.store(counts_ptr + b, tl.sum(((pos >= 0) & m).to(tl.int32), axis=0))


def positions_to_rows_counts(positions: torch.Tensor, locs: torch.Tensor, ratio: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``positions [B, 1, K]`` (``-1`` masked) -> ``(rows [B, 1, K] int32, counts [B, 1] int32)`` with ``rows = locs[b, p * ratio] // ratio``
    (``-1`` where the position is masked or its location is), and ``counts`` the number of non-negative positions."""
    b, s, k = positions.shape
    assert s == 1 and locs.shape[0] == b and locs.stride(1) == 1
    positions = positions.contiguous()
    rows = torch.empty((b, 1, k), dtype=torch.int32, device=positions.device)
    counts = torch.empty((b, 1), dtype=torch.int32, device=positions.device)
    _positions_to_rows_kernel[(b,)](
        positions, locs, rows, counts, k, locs.shape[1], ratio, locs.stride(0), BLOCK_K=triton.next_power_of_2(k), num_warps=4,
    )
    return rows, counts
