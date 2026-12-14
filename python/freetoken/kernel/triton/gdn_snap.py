"""Conv-state snapshots of a fused GDN verify in one launch.

A verify runs ``k + 1`` rows per request through the conv; a partial accept of ``s + 1`` rows restores the conv window as it
stood after row ``s``: the window before the verify shifted by ``s + 1`` rows, i.e. ``cat(prior, x)[s + 1 : s + 1 + state_len]``.
The torch path builds that as index_select + cat + stack + index_copy (four launches per layer); this kernel reads the live
window and the verify rows directly and writes each snapshot slot. It must run before the conv update, which rolls the live
window (and may update its input) in place; the snapshot slots never alias a live slot.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _conv_snapshots_kernel(conv_ptr, x_ptr, idx_ptr, dst_ptr, stride_slot, stride_ch, stride_t, stride_xr, B, C,
                           STATE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)  # snapshot s * B + i (step-major, like ``dst``)
    i = pid % B
    s = pid // B
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < C
    src = tl.load(idx_ptr + i).to(tl.int64)
    dst = tl.load(dst_ptr + pid).to(tl.int64)
    for t in tl.static_range(STATE):
        pos = s + 1 + t  # position in cat(prior window, verify rows)
        from_prior = pos < STATE
        vp = tl.load(conv_ptr + src * stride_slot + c * stride_ch + pos * stride_t, mask=m & from_prior, other=0.0)
        r = pos - STATE  # verify row r of request i is conv_in row r * B + i (step-major)
        vx = tl.load(x_ptr + (r * B + i).to(tl.int64) * stride_xr + c, mask=m & (pos >= STATE), other=0.0)
        v = tl.where(from_prior, vp, vx.to(conv_ptr.dtype.element_ty))
        tl.store(conv_ptr + dst * stride_slot + c * stride_ch + t * stride_t, v, mask=m)


def write_conv_snapshots(conv: torch.Tensor, conv_in: torch.Tensor, idx: torch.Tensor, dst: torch.Tensor, k: int, B: int,
                         state_len: int) -> None:
    """``conv[dst[s * B + i], :, :state_len] = cat(conv[idx[i], :, :state_len], x_i)[:, s + 1 : s + 1 + state_len]`` for
    ``s < k``, where ``x_i`` is request ``i``'s verify rows of ``conv_in [(k + 1) * B, C]`` (step-major)."""
    C = conv.shape[1]
    assert conv_in.stride(1) == 1 and conv_in.shape[1] == C and dst.numel() == k * B
    block = min(1024, triton.next_power_of_2(C))
    _conv_snapshots_kernel[(k * B, triton.cdiv(C, block))](
        conv, conv_in, idx, dst, conv.stride(0), conv.stride(1), conv.stride(2), conv_in.stride(0), B, C,
        STATE=state_len, BLOCK=block, num_warps=4,
    )


__all__ = ["write_conv_snapshots"]
