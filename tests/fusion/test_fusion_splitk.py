"""Split-K contractions: a deep, narrow GEMV as partial sums over slices of K, summed in a row kernel after it."""

import json

import pytest
import torch

from freetoken.fusion import reference, tune
from freetoken.fusion.compile import KernelConfig, Unsupported, compile_graph
from freetoken.fusion.ir import SPLIT_AXIS, Graph

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _gemv(k=8192, n=24, epilogue=True, weight_dtype="f32"):
    """``silu(x @ w.T) * s`` with a row statistic: a prologue, a contraction and an epilogue with a reduction over the outputs."""
    g = Graph({"k": k, "n": n})
    x = g.input("x", ("m", "k"), "f16")
    y = g.contract(x, g.input("w", ("n", "k"), weight_dtype), ("k",))
    if epilogue:
        y = g.silu(y)
        g.output("top", g.reduce(y, "n", "max"))
    g.output("y", g.cast(y, "f16"))
    return g


def test_the_rewrite_keeps_the_sum_and_adds_a_finish_kernel():
    g = _gemv()
    s = g.with_split_k(8)
    feed = {"x": torch.randn(3, 8192).half(), "w": torch.randn(24, 8192) * 0.01}
    a, b = reference.evaluate(g, feed), reference.evaluate(s, feed)
    assert all(torch.equal(a[k], b[k]) for k in a)
    plan = compile_graph(g, split_k=8).plan
    assert [k.contract is not None for k in plan.kernels] == [True, False]
    assert SPLIT_AXIS in plan.kernels[0].contract.axes and plan.kernels[0].stores == [plan.kernels[0].contract]
    assert {plan.buffers[n.id] for n in plan.kernels[1].stores} == {"top", "y"}
    assert compile_graph(g, split_k=8).built[0].k_split == 8


def test_shallow_contractions_are_not_split():
    with pytest.raises(Unsupported):
        compile_graph(_gemv(k=256), split_k=4)
    assert compile_graph(_gemv(epilogue=False), True).split(4).split_k == 4


def test_a_reduction_over_the_outputs_needs_the_finish_kernel():
    """A GEMV epilogue cannot reduce over its own blocked output axis; after a split the finish kernel holds the whole axis."""
    with pytest.raises(Unsupported):
        compile_graph(_gemv())
    assert len(compile_graph(_gemv(), split_k=4).built) == 2


def test_a_recorded_split_entry_selects_the_derivative(tmp_path, monkeypatch):
    path = tmp_path / "tuned.json"
    monkeypatch.setattr(tune, "_PATH", path)
    monkeypatch.setattr(tune, "device_arch", lambda index=None: "gfxtest")
    for cached in (tune._table, tune._rows_tuned, tune._best, tune._select):
        cached.cache_clear()
    base = compile_graph(_gemv(epilogue=False))
    derived = base.split(8)
    tune.record(base, 1, [KernelConfig(4, 256, 4), KernelConfig(4, 32, 1)], 5.0, split_k=8)
    for cached in (tune._table, tune._rows_tuned, tune._best, tune._select):
        cached.cache_clear()
    assert json.loads(path.read_text())[f"gfxtest|{base.key}|1"]["split_k"] == 8
    compiled, configs = tune.best((base,), 1)
    assert compiled is derived and len(configs) == len(derived.built) == 2
    tune.record(base, 1, [KernelConfig(4, 256, 4)], 4.0)  # the plain kernel won a later tuning
    assert "split_k" not in json.loads(path.read_text())[f"gfxtest|{base.key}|1"]
    for cached in (tune._table, tune._rows_tuned, tune._best, tune._select):
        cached.cache_clear()


@requires_cuda
@pytest.mark.parametrize("splits", [2, 4, 8, 16])
@pytest.mark.parametrize("weight_dtype", ["f32", "q8_0"])
@pytest.mark.parametrize("rows", [1, 3])
def test_split_kernels_match_the_unsplit_ones(splits, weight_dtype, rows):
    from freetoken.fusion import verify

    torch.manual_seed(splits * 10 + rows)
    g, gm = _gemv(epilogue=False), _gemv()
    if weight_dtype != "f32":
        g, gm = g.with_packed_weights({"w": weight_dtype}), gm.with_packed_weights({"w": weight_dtype})
    x = torch.randn(rows, 8192, device="cuda").half()
    if weight_dtype == "f32":
        w = torch.randn(24, 8192, device="cuda") * 0.01
    else:
        from fusion.test_fusion_q8_0 import pack_q8_0

        w = pack_q8_0(torch.randn(24, 8192) * 0.01).cuda()
    plain, split, with_max = compile_graph(g), compile_graph(g, split_k=splits), compile_graph(gm, split_k=splits)
    a = plain({"x": x, "w": w})
    want_top = reference.evaluate(gm, {"x": x.cpu(), "w": w.cpu()})["top"].cuda()
    for cfg_k in (64, 512):  # tiles that leave some splits a partial chunk or none at all
        cfgs = [KernelConfig(block_n=4, block_k=cfg_k, num_warps=4), KernelConfig(block_k=32, num_warps=1)]
        b = split({"x": x, "w": w}, cfgs)
        # the partial sums add in another order: one fp16 step at the outputs' scale (a sum that cancels to near zero moves by
        # more of its own small steps)
        scale = float(a["y"].float().abs().max())
        torch.testing.assert_close(b["y"].float(), a["y"].float(), rtol=0, atol=scale * 2 ** -10)
        assert verify.rounding_report(b["y"], a["y"])["differing"] <= 0.05 * a["y"].numel()
        c = with_max({"x": x, "w": w}, cfgs)
        torch.testing.assert_close(c["top"], want_top, rtol=1e-4, atol=1e-5)


@requires_cuda
def test_split_boundaries_match_on_both_models():
    from freetoken.fusion.hc import build_boundary_graph as flash_boundary
    from freetoken.fusion.mhc import build_boundary_graph as deepseek_boundary

    torch.manual_seed(0)
    g = deepseek_boundary(hidden=5120, n=4, rms_eps=1e-6, norm_eps=1e-20, has_post=True, x_dtype="f16", residual_dtype="f32",
                          norm_dtype="f16", quantize=True)
    feed = {"R": torch.randn(1, 4 * 5120, device="cuda"), "fn": torch.randn(24, 4 * 5120, device="cuda") * 0.02,
            "pre_in": torch.rand(1, 4, device="cuda"), "w": (torch.rand(5120, device="cuda") + 0.5).half(),
            "comb": torch.rand(1, 16, device="cuda"), "post": torch.rand(1, 4, device="cuda"), "y": torch.randn(1, 5120, device="cuda").half()}
    a, b = compile_graph(g, True)(feed), compile_graph(g, True, split_k=8)(feed)
    torch.testing.assert_close(b["mix"], a["mix"], rtol=1e-5, atol=1e-6)
    assert torch.equal(a["x"], b["x"]) and torch.equal(a["R_out"], b["R_out"])
    g = flash_boundary(hidden=2560, hc=4, lowrank=320, pad=12, eps=1e-6, dtype="f16", combine=True, inject=True)
    feed = {"R": torch.randn(1, 4 * 2560, device="cuda").half(), "y": torch.randn(1, 2560, device="cuda").half(),
            "s_prev": torch.randn(1, 4, device="cuda").half(), "w_norm": (torch.randn(4, 2560, device="cuda") * 0.1).half(),
            "w_down": (torch.randn(336, 4 * 2560, device="cuda") * 0.02).half(), "w_up": (torch.randn(4 * 2560, 320, device="cuda") * 0.02).half()}
    a, b = compile_graph(g, True)(feed), compile_graph(g, True, split_k=4)(feed)
    from freetoken.fusion import verify

    assert verify.rounding_report(b["x"], a["x"])["max_steps"] <= 2
