"""Per-head q/k RMSNorm + rotary embedding traced from the Transformers Qwen3 reference: gather, slices, cat and split regions."""

from __future__ import annotations

import pytest
import torch

from freetoken.fusion import reference
from freetoken.fusion.compile import compile_graph, partition
from freetoken.fusion.trace import TensorSpec, trace

transformers = pytest.importorskip("transformers")
from freetoken.models.qwen3.fusion import QKNormRope as _Module, qk_norm_rope_graph  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
D, POS, EPS = 128, 4096, 1e-6


def QKNormRope(dtype):
    return _Module(D, EPS, dtype)


def graph_for(module, hq, hk, dtype, index_dtype=torch.int64):
    return qk_norm_rope_graph(hq, hk, D, POS, EPS, dtype, index_dtype)


def cache(device):
    inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    freqs = torch.arange(POS, dtype=torch.float32)[:, None] * inv[None, :]
    return torch.cat((freqs.cos(), freqs.sin()), -1).to(device)


def case(rows, hq, hk, dtype, device, seed=0):
    torch.manual_seed(seed)
    module = QKNormRope(dtype).to(device)  # the Transformers norms and rotary, as the model's traced kernel uses them
    with torch.no_grad():
        module.q_norm.weight.copy_(1 + 0.1 * torch.randn(D))
        module.k_norm.weight.copy_(1 + 0.1 * torch.randn(D))
    q = torch.randn(rows, hq, D, device=device, dtype=dtype) * 3
    k = torch.randn(rows, hk, D, device=device, dtype=dtype) * 3
    positions = torch.randint(0, POS, (rows,), device=device)
    feed = {"q": q.flatten(1), "k": k.flatten(1), "cos_sin": cache(device), "positions": positions,
            "q_norm_weight": module.q_norm.weight.detach(), "k_norm_weight": module.k_norm.weight.detach()}
    with torch.no_grad():
        want = module(q, k, feed["cos_sin"], positions)
    return module, feed, {name: t.flatten(1) for name, t in want.items()}


def test_traced_graph_is_one_row_kernel_split_into_q_and_k_regions():
    g = graph_for(QKNormRope(torch.float16), 16, 8, torch.float16)
    assert {n.op for n in g.live()} >= {"gather", "concat", "slice"}
    k, = partition(g).kernels
    assert k.contract is None and k.row_axis == "d"
    src = compile_graph(g).source
    # q (16 heads) and k (8 heads) each get their own program ids in one launch, not a 16 x 8 grid
    assert "if (pid >= 0) & (pid < 16):" in src and "if (pid >= 16) & (pid < 24):" in src, src


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reference_evaluation_matches_the_eager_module(dtype):
    module, feed, want = case(3, 4, 2, dtype, "cpu")
    got = reference.evaluate(graph_for(module, 4, 2, dtype), feed)
    for name in want:
        torch.testing.assert_close(got[name], want[name], rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("rows", [1, 4, 5])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("heads", [(16, 8), (8, 8), (14, 2)])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_generated_kernel_matches_the_eager_module(rows, dtype, heads, index_dtype):
    module, feed, want = case(rows, *heads, dtype, "cuda", seed=rows)
    feed["positions"] = feed["positions"].to(index_dtype)
    got = compile_graph(graph_for(module, *heads, dtype, index_dtype))(feed)
    for name in want:
        # one bf16/fp16 ulp: the eager module rounds the same fp32 values, in a different order
        torch.testing.assert_close(got[name], want[name], rtol=1e-2, atol=1e-2)


@cuda
@pytest.mark.parametrize("rows", [1, 4])
def test_generated_kernel_matches_freetokens_norm_and_rope_kernels(rows):
    from freetoken.kernel.triton.norm import rmsnorm
    from freetoken.kernel.triton.rope import apply_rope_with_cos_sin_cache_inplace

    dtype, hq, hk = torch.float16, 16, 8
    module, feed, _ = case(rows, hq, hk, dtype, "cuda", seed=10 + rows)
    q = feed["q"].clone().view(rows, hq, D)
    k = feed["k"].clone().view(rows, hk, D)
    rmsnorm(q, feed["q_norm_weight"], EPS, out=q)
    rmsnorm(k, feed["k_norm_weight"], EPS, out=k)
    q2, k2 = q.flatten(1), k.flatten(1)
    apply_rope_with_cos_sin_cache_inplace(feed["positions"], q2, k2, D, feed["cos_sin"], is_neox=True)
    got = compile_graph(graph_for(module, hq, hk, dtype))(feed)
    torch.testing.assert_close(got["q_out"], q2, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got["k_out"], k2, rtol=1e-2, atol=1e-2)


@cuda
@pytest.mark.parametrize("rows", [1, 4])
def test_in_place_into_the_qkv_projection_matches(rows):
    """The model writes q and k back into the qkv buffer (the KV store wants k laid out like v)."""
    dtype, hq, hk = torch.float16, 16, 8
    module, feed, want = case(rows, hq, hk, dtype, "cuda", seed=20 + rows)
    qkv = torch.cat([feed["q"], feed["k"], torch.randn(rows, hk * D, device="cuda", dtype=dtype)], 1)
    v_before = qkv[:, (hq + hk) * D:].clone()
    q, k = qkv[:, : hq * D], qkv[:, hq * D:(hq + hk) * D]
    out = compile_graph(graph_for(module, hq, hk, dtype), inplace={"q_out": "q", "k_out": "k"})(
        feed | {"q": q, "k": k, "q_out": q, "k_out": k})
    assert out["q_out"].data_ptr() == q.data_ptr() and out["k_out"].data_ptr() == k.data_ptr()
    torch.testing.assert_close(q, want["q_out"], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k, want["k_out"], rtol=1e-2, atol=1e-2)
    assert torch.equal(qkv[:, (hq + hk) * D:], v_before)

