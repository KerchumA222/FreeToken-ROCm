"""DeepSeek V4.1's mHC boundary as fusion graphs: the same arithmetic as the torch reference, and the kernels the compiler makes of it."""

import pytest
import torch

from freetoken.fusion import reference
from freetoken.fusion.compile import compile_graph
from freetoken.fusion.mhc import build_boundary_graph, build_gates_graph, gate_feed
from freetoken.layers.mhc import mhc_fused_post_pre_single_pass_torch

N, H = 4, 256
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _inputs(t, device="cpu"):
    g = torch.Generator().manual_seed(t)
    r = lambda *s: torch.randn(*s, generator=g)
    return dict(R=r(t, N, H), y=r(t, H).half(), post=torch.rand(t, N, 1, generator=g) * 2,
                comb=torch.softmax(r(t, N, N), -1), pre_in=torch.rand(t, N, generator=g), fn=r(2 * N + N * N, N * H) * 0.02,
                scale=torch.rand(3, generator=g) + 0.5, base=r(2 * N + N * N) * 0.1, w=(torch.rand(H, generator=g) + 0.5).half())


def _torch(i, has_post):
    res, post, comb, pre, li = mhc_fused_post_pre_single_pass_torch(
        i["y"], i["R"], i["post"] if has_post else None, i["comb"] if has_post else None, i["pre_in"], i["fn"], i["scale"], i["base"],
        1e-6, 1e-6, 2.0, 20)
    x = (li.float() * torch.rsqrt(li.float().square().mean(-1, keepdim=True) + 1e-20) * i["w"].float()).half()
    return res, post, comb, pre, x


@pytest.mark.parametrize("has_post", [True, False])
def test_graphs_compute_the_reference_boundary(has_post):
    i, t = _inputs(3), 3
    gb = build_boundary_graph(hidden=H, n=N, rms_eps=1e-6, norm_eps=1e-20, has_post=has_post, x_dtype="f16", residual_dtype="f32",
                              norm_dtype="f16", quantize=False)
    feed = {"R": i["R"], "fn": i["fn"], "pre_in": i["pre_in"], "w": i["w"]}
    if has_post:
        feed.update(comb=i["comb"], post=i["post"].view(t, N), y=i["y"])
    out = reference.evaluate(gb, feed)
    gates = reference.evaluate(build_gates_graph(n=N, hc_eps=1e-6, post_mult=2.0, sinkhorn=20),
                               gate_feed(out["mix"], i["scale"], i["base"], N))
    res, post, comb, pre, x = _torch(i, has_post)
    if has_post:
        torch.testing.assert_close(out["R_out"].view(t, N, H), res, rtol=0, atol=1e-6)
    torch.testing.assert_close(gates["pre_out"], pre, rtol=0, atol=1e-6)
    torch.testing.assert_close(gates["post_out"], post.view(t, N), rtol=0, atol=1e-6)
    torch.testing.assert_close(gates["comb_out"].view(t, N, N), comb, rtol=0, atol=1e-6)
    torch.testing.assert_close(out["x"].view(t, H).float(), x.float(), rtol=0, atol=float(x.abs().max()) * 1e-3)


def test_the_boundary_is_a_row_kernel_and_the_gate_gemv():
    """The layer input and its norm do not depend on the gate GEMV, so they run in the row kernel beside the streams they read;
    the scale and bias windows depend on inputs alone and go to the kernel that uses them."""
    gb = build_boundary_graph(hidden=5120, n=N, rms_eps=1e-6, norm_eps=1e-20, has_post=True, x_dtype="f16", residual_dtype="f32",
                              norm_dtype="f16", quantize=True)
    for split in (True, False):
        plan = compile_graph(gb, split).plan
        assert len(plan.kernels) == 2
        row, gemv = plan.kernels
        assert row.contract is None and gemv.contract is not None
        stored = {plan.buffers[n.id] for n in row.stores}
        assert {"R_out", "x", "xq"} <= stored and {plan.buffers[n.id] for n in gemv.stores} == {"mix"}
    assert len(compile_graph(build_gates_graph(n=N, hc_eps=1e-6, post_mult=2.0, sinkhorn=20)).plan.kernels) == 1


@requires_cuda
@pytest.mark.parametrize("has_post", [True, False])
def test_generated_boundary_matches_the_hand_kernels(has_post):
    from freetoken.fusion import mhc, verify
    from freetoken.kernel.triton.mhc import mhc_fused_post_pre_single_pass_triton
    from freetoken.kernel.triton.norm import rmsnorm

    i = {k: v.cuda() for k, v in _inputs(1).items()}
    want = mhc_fused_post_pre_single_pass_triton(i["y"], i["R"], i["post"] if has_post else None, i["comb"] if has_post else None,
                                                 i["pre_in"], i["fn"], i["scale"], i["base"], 1e-6, 1e-6, 2.0, 20)
    want_x = rmsnorm(want[4], i["w"], 1e-20, out=torch.empty(1, H, dtype=torch.float16, device="cuda"))
    got = mhc.boundary(i["y"], i["R"], i["post"] if has_post else None, i["comb"] if has_post else None, i["pre_in"], i["fn"],
                       i["scale"], i["base"], i["w"], rms_eps=1e-6, hc_eps=1e-6, post_mult=2.0, sinkhorn=20, norm_eps=1e-20,
                       quantize=True)
    for g, w in zip(got[:4], want[:4]):
        torch.testing.assert_close(g, w, rtol=1e-5, atol=1e-6)
    assert verify.rounding_report(got[4], want_x)["max_steps"] <= 1
    assert got[5] is not None


@requires_cuda
def test_a_slice_that_renames_an_input_axis_reads_each_source_row():
    """``sum_i comb[i, s] R[i]`` with ``R[i]`` a renamed slice of ``R[s]``: every term must read its own stream (it once read the
    destination stream for all of them)."""
    from freetoken.fusion.ir import Graph

    g = Graph({"s": N, "i": N, "h": H})
    R = g.input("R", ("m", "s", "h"), "f32")
    c = g.input("comb", ("m", "i", "s"), "f32")
    g.output("out", g.reduce(g.mul(c, g.slice(R, "s", 0, N, "i")), "i", "sum"))
    R_, comb = torch.randn(2, N, H, device="cuda"), torch.rand(2, N, N, device="cuda")
    got = compile_graph(g)({"R": R_.view(2, -1), "comb": comb.view(2, -1)})["out"].view(2, N, H)
    torch.testing.assert_close(got, torch.einsum("tij,tih->tjh", comb, R_), rtol=1e-5, atol=1e-5)


def test_unflatten_reads_a_window_as_a_matrix():
    from freetoken.fusion.ir import Graph

    g = Graph({"q": 24, "k": 16, "r": 4, "c": 4})
    x = g.input("x", ("m", "q"), "f32")
    m = g.unflatten(g.slice(x, "q", 8, 24, "k"), "k", ("r", "c"))
    g.output("row_sums", g.reduce(m, "c", "sum"))
    g.output("col_sums", g.reduce(m, "r", "sum"))
    v = torch.randn(3, 24)
    out = reference.evaluate(g, {"x": v})
    want = v[:, 8:].reshape(3, 4, 4)
    torch.testing.assert_close(out["row_sums"], want.sum(-1))
    torch.testing.assert_close(out["col_sums"], want.sum(-2))


def test_the_fused_graph_puts_the_gates_in_the_finish_kernel():
    """With split-K the boundary and its gate math are three kernels; the finish kernel holds the [4, 4] gate matrix along its
    columns, so its code is the size of the separate gates kernel's, not one copy per element."""
    from freetoken.fusion.mhc import build_fused_graph

    g = build_fused_graph(hidden=5120, n=N, rms_eps=1e-6, norm_eps=1e-20, has_post=True, x_dtype="f16", residual_dtype="f32",
                          norm_dtype="f16", quantize=True, hc_eps=1e-6, post_mult=2.0, sinkhorn=20)
    c = compile_graph(g, True, split_k=4)
    assert len(c.built) == 3
    finish = c.source[c.source.rindex("def fused_k"):]
    assert finish.count("exp(") <= 4 and len(finish.splitlines()) < 800
    i = _inputs(2)
    feed = {"R": i["R"], "y": i["y"], "post": i["post"].view(2, N), "comb": i["comb"].view(2, -1), "pre_in": i["pre_in"], "fn": i["fn"],
            "w": i["w"], "base": i["base"], **{f"scale{k}": i["scale"][k:k + 1] for k in range(3)}}
    small = build_fused_graph(hidden=H, n=N, rms_eps=1e-6, norm_eps=1e-20, has_post=True, x_dtype="f16", residual_dtype="f32",
                              norm_dtype="f16", quantize=False, hc_eps=1e-6, post_mult=2.0, sinkhorn=20)
    out = reference.evaluate(small, {**feed, "R": i["R"].view(2, -1)})
    _, post, comb, pre, _ = _torch(i, True)
    torch.testing.assert_close(out["pre_out"], pre, rtol=0, atol=1e-6)
    torch.testing.assert_close(out["post_out"], post.view(2, N), rtol=0, atol=1e-6)
    torch.testing.assert_close(out["comb_out"].view(2, N, N), comb, rtol=0, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("splits", [2, 4, 8])
def test_the_fused_graph_matches_the_hand_kernels(splits):
    from freetoken.fusion import verify
    from freetoken.fusion.mhc import build_fused_graph
    from freetoken.kernel.triton.mhc import mhc_fused_post_pre_single_pass_triton
    from freetoken.kernel.triton.norm import rmsnorm

    h = 1024  # deep enough to split (4 x 1024 inputs)
    gen = torch.Generator().manual_seed(splits)
    r = lambda *s: torch.randn(*s, generator=gen)
    i = {k: v.cuda() for k, v in dict(R=r(1, N, h), y=r(1, h).half(), post=torch.rand(1, N, 1, generator=gen) * 2,
                                      comb=torch.softmax(r(1, N, N), -1), pre_in=torch.rand(1, N, generator=gen),
                                      fn=r(2 * N + N * N, N * h) * 0.02, scale=torch.rand(3, generator=gen) + 0.5,
                                      base=r(2 * N + N * N) * 0.1, w=(torch.rand(h, generator=gen) + 0.5).half()).items()}
    g = build_fused_graph(hidden=h, n=N, rms_eps=1e-6, norm_eps=1e-20, has_post=True, x_dtype="f16", residual_dtype="f32",
                          norm_dtype="f16", quantize=True, hc_eps=1e-6, post_mult=2.0, sinkhorn=20)
    feed = {"R": i["R"].view(1, -1), "y": i["y"], "post": i["post"].view(1, N), "comb": i["comb"].view(1, -1), "pre_in": i["pre_in"],
            "fn": i["fn"], "w": i["w"], "base": i["base"], **{f"scale{k}": i["scale"][k:k + 1] for k in range(3)}}
    out = compile_graph(g, True, split_k=splits)(feed)
    res, post, comb, pre, li = mhc_fused_post_pre_single_pass_triton(i["y"], i["R"], i["post"], i["comb"], i["pre_in"], i["fn"], i["scale"],
                                                                    i["base"], 1e-6, 1e-6, 2.0, 20)
    torch.testing.assert_close(out["R_out"].view(res.shape), res, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out["pre_out"], pre, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out["post_out"], post.view(1, N), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out["comb_out"].view(1, N, N), comb, rtol=1e-5, atol=1e-6)
    x = rmsnorm(li, i["w"], 1e-20, out=torch.empty(1, h, dtype=torch.float16, device="cuda"))
    assert verify.rounding_report(out["x"].view(1, h), x)["max_steps"] <= 1


def test_compiling_does_not_depend_on_the_hash_seed():
    """Ties between equal axes used to be broken by set order, which follows string hashing: the same graph compiled to a 430-line
    or a 1,137-line kernel (and a different tuning key) depending on the process."""
    import os
    import subprocess
    import sys

    code = ("from freetoken.fusion.mhc import gates_kernel; print(gates_kernel(4, 1e-6, 2.0, 20).key)")
    keys = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": str(seed), "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}).stdout
            for seed in (1, 4, 6)}
    assert len(keys) == 1
