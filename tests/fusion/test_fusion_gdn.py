"""The generated GDN output tail against the gated norm, re-tiling and quantizer it replaces."""

from __future__ import annotations

import pytest
import torch

from freetoken.fusion.compile import partition, q8_1_row_bytes
from freetoken.fusion.gdn import TAIL_CONFIG, build_tail_graph

KH, RATIO, V, EPS = 16, 3, 128, 1e-6
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_tail_is_one_row_kernel():
    plan = partition(build_tail_graph(k_heads=KH, ratio=RATIO, head_dim=V, eps=EPS, dtype="f16", gate="sigmoid", tiled=True))
    assert len(plan.kernels) == 1 and plan.kernels[0].contract is None and plan.kernels[0].row_axis == "v"
    assert [plan.buffers[n.id] for n in plan.kernels[0].stores] == ["xq"]


def _payload(q: torch.Tensor) -> torch.Tensor:
    return q.view(q.shape[0], -1, 36)[..., 4:].contiguous().view(torch.int8).to(torch.int16)


@cuda
@pytest.mark.parametrize("rows", [1, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gate", ["sigmoid", "silu"])
@pytest.mark.parametrize("tiled", [True, False])
@pytest.mark.parametrize("kh,ratio", [(16, 3), (8, 2)])  # 6144 values (an exact q8 row) and 2048
def test_tail_matches_norm_tile_quantize(rows, dtype, gate, tiled, kh, ratio):
    from freetoken.fusion.gdn import tail_kernel
    from freetoken.kernel import ggml
    from freetoken.kernel.fla import rms_norm_gated

    heads = kh * ratio
    gen = torch.Generator(device="cuda").manual_seed(rows + heads)
    core = torch.randn(rows, heads * V, device="cuda", dtype=dtype, generator=gen)
    z = torch.randn(rows, heads * V, device="cuda", dtype=dtype, generator=gen)
    w = (1 + 0.1 * torch.randn(V, device="cuda", generator=gen)).to(dtype)

    y = rms_norm_gated(x=core.reshape(-1, V), weight=w, bias=None, z=z.reshape(-1, V), eps=EPS,
                       is_rms_norm=True, norm_before_gate=True, activation=gate).reshape(rows, -1)
    if tiled:
        y = y.view(rows, kh, ratio, V).transpose(1, 2).reshape(rows, -1)
    want = ggml.quantize_q8_1(y.contiguous())

    xq = tail_kernel(kh, ratio, V, EPS, dtype, gate, tiled)({"core": core, "z": z, "w": w}, TAIL_CONFIG)["xq"]
    assert xq.shape == want.shape == (rows, q8_1_row_bytes(heads * V))
    # an int8 code may differ by one where the norms or the two quantizers round a value differently
    delta = (_payload(xq) - _payload(want)).abs()
    assert delta.max() <= 1 and (delta != 0).float().mean() < 5e-3, (delta.max().item(), (delta != 0).float().mean().item())
    # scales and block sums are fp16 of nearly equal fp32 values
    head = lambda q: q.view(rows, -1, 36)[..., :4].contiguous().view(torch.float16).float()
    torch.testing.assert_close(head(xq), head(want), rtol=5e-3, atol=5e-3)
