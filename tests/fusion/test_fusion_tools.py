"""The torch reference, tiled row kernels and the tuning table."""

from __future__ import annotations

import json

import pytest
import torch

from freetoken.fusion import reference, tune
from freetoken.fusion.compile import KernelConfig, Unsupported, compile_graph, partition
from freetoken.fusion.hc import build_boundary_graph
from freetoken.fusion.ir import Graph
from freetoken.fusion.trace import TensorSpec, trace

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_reference_matches_the_hyper_connection_formulas():
    hidden, hc, lowrank, pad, eps, rows = 32, 4, 8, 4, 1e-6, 3
    g = build_boundary_graph(hidden=hidden, hc=hc, lowrank=lowrank, pad=pad, eps=eps, dtype="f16", combine=True, inject=True)
    torch.manual_seed(0)
    R, y, s = torch.randn(rows, hc * hidden), torch.randn(rows, hidden), torch.randn(rows, hc)
    w_norm, w_down, w_up = 0.1 * torch.randn(hc * hidden), torch.randn(lowrank + hc + pad, hc * hidden), torch.randn(hc * hidden, lowrank)
    out = reference.evaluate(g, {"R": R, "y": y, "s_prev": s, "w_norm": w_norm, "w_down": w_down, "w_up": w_up}, precise=True)

    R2 = (R.double().view(rows, hc, hidden) + y.double()[:, None] * (2 * torch.sigmoid(s.double() / hc))[..., None])
    rn = (R2 * torch.rsqrt(R2.pow(2).mean(-1, keepdim=True) + eps)).flatten(1) * (1 + w_norm.double())
    down = rn @ w_down.double().T
    gate = torch.nn.functional.silu(down[:, :lowrank] / hc) @ w_up.double().T
    x = (torch.sigmoid(gate) * rn).view(rows, hc, hidden).mean(1)
    torch.testing.assert_close(out["R_out"], R2.flatten(1))
    torch.testing.assert_close(out["s_out"], down[:, lowrank:lowrank + hc])
    torch.testing.assert_close(out["x"], x)


def test_reference_q8_blocks():
    g = Graph({"a": 2, "v": 32})
    g.output_q8("xq", g.cast(g.input("x", ("m", "a", "v"), "f16"), "f16"), ("m", "a", "v"))
    x = torch.arange(64, dtype=torch.float32).view(1, 64) - 20
    xq = reference.evaluate(g, {"x": x})["xq"]
    assert xq.shape == (1, 512 // 32 * 36) and not xq[:, 72:].any()  # two blocks, the row padded to 512 values with zeros
    blk = xq.view(-1, 36)[0]
    d = blk[:2].view(torch.float16).float().item()
    assert d == pytest.approx(20 / 127, rel=1e-3) and blk[4:].view(torch.int8)[0].item() == -127
    assert blk[2:4].view(torch.float16).float().item() == sum(range(-20, 12))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_float32_constants_preserve_arithmetic_and_tuning_identity(device):
    epsilon = torch.tensor(1e-6, dtype=torch.float32)
    keys = []
    for value in (1e-6, epsilon.item(), torch.nextafter(epsilon, torch.tensor(float("inf"))).item()):
        g = trace(lambda x: x + value, sizes={"h": 32}, inputs={"x": TensorSpec(("m", "h"), torch.float32)})
        compiled = compile_graph(g)
        keys.append(compiled.key)
        x = torch.arange(32, dtype=torch.float32, device=device)[None] * .01
        got = compiled({"x": x}) if device == "cuda" else reference.evaluate(g, {"x": x})
        torch.testing.assert_close(got["output"], x + value, rtol=0, atol=0)
    assert keys[0] == keys[1] and keys[1] != keys[2]
    g = Graph({"h": 32})
    assert g.const(0.0) is not g.const(-0.0)
    x = g.input("x", ("m", "h"), "f32")
    g.output("positive", g.div(x, 0.0))
    g.output("negative", g.div(x, -0.0))
    g.output("missing", g.add(x, float("nan")))
    g.output("infinite", g.add(x, float("inf")))
    feed = {"x": torch.ones(3, 32, device=device)}
    got = compile_graph(g)(feed) if device == "cuda" else reference.evaluate(g, feed)
    assert got["positive"].isposinf().all() and got["negative"].isneginf().all()
    assert got["missing"].isnan().all() and got["infinite"].isposinf().all()


def test_elementwise_graph_is_a_tiled_row_kernel_and_a_small_reduce_is_unrolled():
    g = Graph({"s": 4, "h": 2560})
    g.output("x", g.reduce(g.mul(g.sigmoid(g.input("gate", ("m", "s", "h"), "f16")), g.input("rn", ("m", "s", "h"), "f16")), "s", "mean"), "f16")
    k, = partition(g).kernels
    assert k.contract is None and k.chunked and k.row_axis == "h"
    src = compile_graph(g).source
    assert "chunk = pid %" in src and "g_s" not in src and src.count("tl.load(p_gate") == 4


def test_tuned_entries_win_over_defaults_and_fall_back_to_the_nearest_rows(monkeypatch, tmp_path):
    g = Graph({"k": 64, "n": 8})
    g.output("y", g.contract(g.input("x", ("m", "k"), "f16"), g.input("w", ("n", "k"), "f16"), ("k",)), "f16")
    a, b = compile_graph(g), compile_graph(g, split_stats=True)
    table = {f"gfx|{a.key}|4": {"configs": [[2, 64, 1]], "us": 5.0}, f"gfx|{a.key}|1": {"configs": [[1, 32, 1]], "us": 4.0}}
    monkeypatch.setattr(tune, "_table", lambda: table)
    tune._best.cache_clear()
    assert tune._best("other", (a,), 4) is None
    compiled, configs = tune._best("gfx", (a, b), 3)  # 4 is nearer than 1
    assert compiled is a and (configs[0].block_n, configs[0].block_k, configs[0].num_warps) == (2, 64, 1)
    assert tune._best("gfx", (a,), 1)[1][0].block_k == 32
    tune._best.cache_clear()


@cuda
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("block_k", [32, 256, 4096])
def test_tiled_swiglu_q8_matches_the_reference(rows, block_k):
    d = 1024 + 32  # not a multiple of the 512-value row padding
    g = Graph({"j": 2 * d, "i": d})
    gu = g.input("gu", ("m", "j"), "f16")
    y = g.cast(g.mul(g.silu(g.slice(gu, "j", 0, d, "i")), g.slice(gu, "j", d, 2 * d, "i")), "f16")
    g.output("y", y)
    g.output_q8("xq", y)
    feed = {"gu": torch.randn(rows, 2 * d, device="cuda", dtype=torch.float16)}
    for block_m in (None, 1, 2):
        out = compile_graph(g)(feed, [KernelConfig(block_k=block_k, num_warps=1, block_m=block_m)])
        reference.check(g, out, feed)
        torch.testing.assert_close(out["y"], reference.evaluate(g, feed)["y"], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_traced_eager_rounding_survives_fusion(dtype, device):
    # Dropping the rounding after add loses the cancellation in the eager formula.
    formula = lambda x: {"y": ((x + 2.0) - 2.0).float() * 32.0}
    g = trace(formula, sizes={"h": 64}, inputs={"x": TensorSpec(("m", "h"), dtype)})
    compiled = compile_graph(g)
    for rows in (1, 4):
        x = torch.linspace(-0.02, 0.02, rows * 64, device=device).reshape(rows, 64).to(dtype)
        expected = formula(x)["y"]
        assert not torch.equal(expected, x.float() * 32.0)
        got = compiled({"x": x}) if device == "cuda" else reference.evaluate(g, {"x": x})
        torch.testing.assert_close(got["y"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_traced_norm_broadcast_and_transpose_match_torch(device):
    def formula(x, w, gate):
        f = x.float()
        y = (w.float() * (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-5)))
        return {"y": (y * gate.float().sigmoid().unsqueeze(-1)).to(x.dtype).transpose(1, 2)}

    dtype = torch.float16
    g = trace(formula, sizes={"s": 3, "h": 64}, inputs={
        "x": TensorSpec(("m", "s", "h"), dtype), "w": TensorSpec(("h",), dtype),
        "gate": TensorSpec(("m", "s"), dtype),
    })
    torch.manual_seed(22)
    compiled = compile_graph(g)
    for rows in (1, 4):
        x = torch.randn(rows, 3, 64, device=device, dtype=dtype)
        w = torch.randn(64, device=device, dtype=dtype)
        gate = torch.randn(rows, 3, device=device, dtype=dtype)
        feed = {"x": x.flatten(1), "w": w, "gate": gate}
        expected = formula(x, w, gate)["y"].reshape(rows, -1)
        torch.testing.assert_close(reference.evaluate(g, feed)["y"], expected, rtol=0, atol=0)
        if device == "cuda":
            configs = [KernelConfig(block_m=1)]
            for block_m in (1, 2, 1):
                configs[0].block_m = block_m
                for padding in (0, 7):
                    view = torch.empty(rows, 3 * 64 + padding, device=device, dtype=dtype)[:, :3 * 64]
                    view.copy_(x.flatten(1))
                    out = compiled(dict(feed, x=view), configs)
                    torch.testing.assert_close(out["y"], expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_traced_dense_linear_and_silu_match_torch(dtype, device):
    def formula(x, weight, bias):
        normalized = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, True) + 1e-5)).type_as(x)
        return {"y": torch.nn.functional.silu(torch.nn.functional.linear(normalized, weight, bias).float()).to(x.dtype)}

    g = trace(formula, sizes={"h": 64, "j": 32}, inputs={
        "x": TensorSpec(("m", "h"), dtype), "weight": TensorSpec(("j", "h"), dtype),
        "bias": TensorSpec(("j",), dtype),
    })
    torch.manual_seed(15)
    feed = {"x": torch.randn(4, 64, device=device, dtype=dtype),
            "weight": torch.randn(32, 64, device=device, dtype=dtype) * 0.02,
            "bias": torch.randn(32, device=device, dtype=dtype) * 0.01}
    expected = formula(**feed)["y"]
    torch.testing.assert_close(reference.evaluate(g, feed)["y"], expected, rtol=2e-3, atol=2e-3)
    for split in (False, True):
        compiled = compile_graph(g, split_stats=split)
        if device == "cuda":
            torch.testing.assert_close(compiled(feed)["y"], expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("formula", [
    lambda x: (x.add_(1.0), x * 2.0)[1],
    lambda x: torch.add(x, 1.0, out=x),
    lambda x: torch.nn.functional.silu(x, inplace=True),
    lambda x: x.mean(0),
    lambda x: x.to(torch.float64),
])
def test_tracing_does_not_drop_effects_or_unsupported_semantics(formula):
    with pytest.raises(Unsupported, match="FX node"):
        trace(formula, sizes={"h": 64}, inputs={"x": TensorSpec(("m", "h"), torch.float16)})


def test_tracing_rejects_positional_broadcast_with_different_axis_meanings():
    with pytest.raises(Unsupported, match="positional broadcast"):
        trace(lambda x, w: x.mean(-1) + w, sizes={"s": 4, "h": 4}, inputs={
            "x": TensorSpec(("m", "s", "h"), torch.float32), "w": TensorSpec(("h",), torch.float32),
        })


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("rows", [1, 4])
def test_traced_chunked_swiglu_matches_torch(rows, device):
    def formula(gu):
        gate, up = gu.chunk(2, dim=-1)
        return {"y": (torch.nn.functional.silu(gate.float()) * up.float()).to(gu.dtype)}

    g = trace(formula, sizes={"j": 2112}, inputs={"gu": TensorSpec(("m", "j"), torch.float16)})
    torch.manual_seed(41)
    gu = torch.randn(rows, 2112, device=device, dtype=torch.float16)
    expected = formula(gu)["y"]
    torch.testing.assert_close(reference.evaluate(g, {"gu": gu})["y"], expected, rtol=0, atol=0)
    compiled = compile_graph(g)
    if device == "cuda":
        torch.testing.assert_close(compiled({"gu": gu})["y"], expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_traced_qwen3_reference_module_keeps_parameters_as_inputs(dtype):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    module = Qwen3RMSNorm(64).to(dtype)
    g = trace(module, sizes={"h": 64}, inputs={"hidden_states": TensorSpec(("m", "h"), dtype)},
              parameters={"weight": TensorSpec(("h",), dtype)})
    torch.manual_seed(19)
    x = torch.randn(4, 64, dtype=dtype)
    for _ in range(2):
        with torch.no_grad():
            module.weight.copy_(torch.randn_like(module.weight))
        got = reference.evaluate(g, {"hidden_states": x, "weight": module.weight})["output"]
        torch.testing.assert_close(got, module(x), rtol=0, atol=0)

    with pytest.raises(Unsupported, match="parameter dimensions"):
        trace(module, sizes={"h": 64}, inputs={"hidden_states": TensorSpec(("m", "h"), dtype)},
              parameters={"weight": TensorSpec(("missing",), dtype)})


@pytest.mark.parametrize("epilogue", [False, True])
@pytest.mark.parametrize("width", [8, 1056])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_scalar_gate_reduction_and_broadcast_epilogue_match_torch(epilogue, width, device):
    from freetoken.fusion.analyze import opportunities

    def formula(x, w, routed, shared):
        gate = (x.float() * w.float()).sum(-1, keepdim=True).sigmoid()
        return (routed.float() + gate * shared.float()).to(x.dtype) if epilogue else gate

    g = trace(formula, sizes={"h": width}, inputs={
        "x": TensorSpec(("m", "h"), torch.float16), "w": TensorSpec(("h",), torch.float16),
        "routed": TensorSpec(("m", "h"), torch.float16), "shared": TensorSpec(("m", "h"), torch.float16)})
    torch.manual_seed(52)
    feed = {"x": torch.randn(4, width, device=device, dtype=torch.float16) * 0.1,
            "w": torch.randn(width, device=device, dtype=torch.float16) * 0.1,
            "routed": torch.randn(4, width, device=device, dtype=torch.float16),
            "shared": torch.randn(4, width, device=device, dtype=torch.float16)}
    kernel = compile_graph(g)
    assert len(kernel.built) == 1
    assert any(o["kind"] == "scalar_row_reduction" for o in opportunities(g))
    expected = formula(**feed)
    torch.testing.assert_close(reference.evaluate(g, feed)["output"], expected, rtol=0, atol=0)
    if device == "cuda":
        live_feed = {n.attr["name"]: feed[n.attr["name"]] for n in g.live() if n.op == "input"}
        torch.testing.assert_close(kernel(live_feed)["output"], expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_clamped_swiglu_preserves_bounds_and_nans(dtype, device):
    def formula(gu):
        gate, up = gu.float().chunk(2, -1)
        return (torch.nn.functional.silu(gate.clamp(max=10.0)) * up.clamp(-10.0, 10.0)).to(gu.dtype)

    g = trace(formula, sizes={"j": 2112}, inputs={"gu": TensorSpec(("m", "j"), dtype)})
    torch.manual_seed(54)
    gu = torch.randn(4, 2112, device=device, dtype=dtype) * 15
    gu[0, 0] = float("nan")
    expected = formula(gu)
    got = compile_graph(g)({"gu": gu}) if device == "cuda" else reference.evaluate(g, {"gu": gu})
    torch.testing.assert_close(got["output"], expected, rtol=2e-3 if device == "cuda" else 0,
                               atol=2e-3 if device == "cuda" else 0, equal_nan=True)


@pytest.mark.parametrize("ratio", [4, 32])
@pytest.mark.parametrize("block_m,block_n", [(None, 1), (1, 8), (2, 32)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_stable_softmax_pool_matches_torch_with_masked_scores(ratio, block_m, block_n, device):
    def formula(kv, score):
        return (kv * score.softmax(1)).sum(1).half()

    g = trace(formula, sizes={"r": ratio, "d": 99}, inputs={
        name: TensorSpec(("m", "r", "d"), torch.float32) for name in ("kv", "score")})
    torch.manual_seed(73)
    kv = torch.randn(3, ratio, 99, device=device)
    score = torch.randn_like(kv) * 30 - 1000
    score[:, -1] = float("-inf")
    score[:, :, 0] = float("-inf")
    score[1, 0, 1] = float("nan")
    expected = formula(kv, score)
    feed = {"kv": kv.flatten(1), "score": score.flatten(1)}
    got = compile_graph(g)(feed, [KernelConfig(block_m=block_m, block_n=block_n)]) if device == "cuda" else reference.evaluate(g, feed)
    torch.testing.assert_close(got["output"], expected, rtol=2e-3, atol=2e-3, equal_nan=True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_softmax_tail_and_all_masked_row_match_torch(device):
    g = trace(lambda x: x.softmax(-1), sizes={"h": 35}, inputs={"x": TensorSpec(("m", "h"), torch.float32)})
    torch.manual_seed(74)
    x = torch.randn(3, 35, device=device) - 1000
    x[1] = float("-inf")
    x[2, 0] = float("nan")
    got = compile_graph(g)({"x": x}) if device == "cuda" else reference.evaluate(g, {"x": x})
    torch.testing.assert_close(got["output"], x.softmax(-1), rtol=2e-5, atol=2e-5, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_layer_norm_affine_and_gate_match_precise_rounding(dtype, device):
    class GatedNorm(torch.nn.LayerNorm):
        def forward(self, x, gate):
            return super().forward(x) * gate.sigmoid()

    module = GatedNorm(96).to(device=device, dtype=dtype)
    g = trace(module, sizes={"h": 96}, inputs={name: TensorSpec(("m", "h"), dtype) for name in ("x", "gate")},
              parameters={name: TensorSpec(("h",), dtype) for name in ("weight", "bias")})
    torch.manual_seed(75)
    x = torch.randn(3, 96, device=device, dtype=dtype) + 100
    gate = torch.randn_like(x)
    with torch.no_grad():
        module.weight.copy_(torch.randn_like(module.weight))
        module.bias.copy_(torch.randn_like(module.bias))
    feed = {"x": x, "gate": gate, "weight": module.weight, "bias": module.bias}
    got = compile_graph(g)(feed) if device == "cuda" else reference.evaluate(g, feed)
    # The native GPU bf16 norm can round the wrong way near a midpoint when
    # inputs have a large offset. Round a float64 norm at the same boundary.
    normalized = torch.nn.functional.layer_norm(x.double(), (96,), module.weight.double(), module.bias.double(), module.eps).to(dtype)
    expected = normalized * gate.sigmoid()
    torch.testing.assert_close(got["output"], expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_maximum_prepass_masks_padding_before_a_contraction(device):
    def formula(x, w):
        centered = (x.float() - x.float().amax(-1, keepdim=True)).to(x.dtype)
        return torch.nn.functional.linear(centered, w)

    g = trace(formula, sizes={"h": 96, "j": 8}, inputs={
        "x": TensorSpec(("m", "h"), torch.float16), "w": TensorSpec(("j", "h"), torch.float16)})
    torch.manual_seed(79)
    feed = {"x": torch.randn(3, 96, device=device, dtype=torch.float16) - 100,
            "w": torch.randn(8, 96, device=device, dtype=torch.float16) * .01}
    kernel = compile_graph(g)
    got = kernel(feed) if device == "cuda" else reference.evaluate(g, feed)
    torch.testing.assert_close(got["output"], formula(**feed), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_large_pool_then_norm_preserves_shared_rounded_boundary(device):
    def formula(kv, score):
        pooled = (kv * score.softmax(1)).sum(1).half()
        x = pooled.float()
        return {"pooled": pooled, "normalized": (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)).half()}

    g = trace(formula, sizes={"r": 32, "d": 96}, inputs={
        name: TensorSpec(("m", "r", "d"), torch.float32) for name in ("kv", "score")})
    torch.manual_seed(83)
    kv = torch.randn(3, 32, 96, device=device)
    score = torch.randn_like(kv) * 5 - 1000
    score[:, -1] = float("-inf")
    feed = {"kv": kv.flatten(1), "score": score.flatten(1)}
    kernel = compile_graph(g)
    assert len(kernel.built) == 2
    boundary, = kernel.plan.kernels[0].stores
    assert boundary.id == g.outputs["pooled"].id and boundary.dtype == "f16"
    expected = formula(kv, score)
    got = kernel(feed, [KernelConfig(block_m=2)] * 2) if device == "cuda" else reference.evaluate(g, feed)
    for name in expected:
        torch.testing.assert_close(got[name], expected[name], rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_three_reduction_axes_keep_intermediate_outputs_and_layout(device):
    def formula(x):
        pooled = x.float().mean(1).half()
        second = pooled.float().square().mean(1).half()
        return {"pooled": pooled, "centered": (second.float() - second.float().mean(-1, keepdim=True)).half()}

    g = trace(formula, sizes={"a": 32, "b": 24, "c": 53}, inputs={
        "x": TensorSpec(("m", "a", "b", "c"), torch.float16)})
    torch.manual_seed(84)
    x = torch.randn(3, 32, 24, 53, device=device, dtype=torch.float16)
    kernel = compile_graph(g)
    assert len(kernel.built) == 3
    feed = {"x": x.flatten(1)}
    got = kernel(feed, [KernelConfig(block_m=2, block_n=16)] * 3) if device == "cuda" else reference.evaluate(g, feed)
    for name, expected in formula(x).items():
        torch.testing.assert_close(got[name], expected.flatten(1), rtol=1e-3, atol=1e-3)


def test_select_follows_the_measured_library_time_per_row_count(monkeypatch):
    g = Graph({"k": 64, "n": 8})
    g.output("y", g.contract(g.input("x", ("m", "k"), "f16"), g.input("w", ("n", "k"), "f16"), ("k",)), "f16")
    a = compile_graph(g)
    table = {f"gfx|{a.key}|1": {"configs": [[1, 32, 1]], "us": 3.0, "library_us": 6.0},
             f"gfx|{a.key}|64": {"configs": [[2, 64, 2]], "us": 9.0, "library_us": 5.0}}
    monkeypatch.setattr(tune, "_table", lambda: table)
    for cached in (tune._rows_tuned, tune._best, tune._select):
        cached.cache_clear()
    default = [KernelConfig(block_k=128)]
    assert tune._select("gfx", (a,), 1, 4)[1][0].block_k == 32        # tuned, generated faster
    assert tune._select("gfx", (a,), 2, 4)[1][0].block_k == 32        # within 2x of a tuned row count
    assert tune._select("gfx", (a,), 100, 4) is None                  # the library measured faster near here
    assert tune._select("gfx", (a,), 4, 4) == "default"              # nearest tuned is 4x away: the default limit decides
    assert tune._select("other", (a,), 4, 4) == "default"
    assert tune._select("other", (a,), 512, 4) is None                # untuned and past the default limit: library
    for cached in (tune._rows_tuned, tune._best, tune._select):
        cached.cache_clear()


def test_backend_catalog_uses_graph_operations_and_unprepared_regions_fall_back():
    from freetoken.fusion.backend import PreparedRegion, discover

    g = Graph({"h": 32})
    x = g.input("x", ("m", "h"), "f16")
    g.output("y", g.silu(x), "f16")
    assert [r.name for r in discover(g)] == ["triton"]
    region = PreparedRegion(g)
    assert region({"x": torch.ones(1, 32, dtype=torch.float16)}) is None
    other = Graph({"h": 32})
    other.output("y", other.silu(other.input("x", ("m", "h"), "bf16")), "bf16")
    assert PreparedRegion(other).identity != region.identity
    packed = Graph({"k": 32, "n": 11})
    a = packed.silu(packed.input("x", ("m", "k"), "f16"))
    packed.output("y", packed.contract(a, packed.input("w", ("n", "k"), "iq4_nl"), ("k",)), "f16")
    assert [r.name for r in discover(packed)] == ["triton", "triton:split", "hip:split", "hip:inline"]
    stateful = Graph({"h": 32})
    stateful.output_scatter("state", stateful.input("x", ("m", "h"), "f16"),
                            stateful.input("index", ("m",), "i64"), accumulate=32)
    with pytest.raises(Unsupported, match="pure graph outputs"):
        PreparedRegion(stateful)


@cuda
def test_backend_offline_roundtrip_is_exact_and_capture_never_prepares(monkeypatch, tmp_path):
    import json
    from freetoken.fusion.backend import PreparedRegion, _cache_path, _device_key

    monkeypatch.setenv("FT_FUSION_BACKEND_CACHE", str(tmp_path / "backends"))
    monkeypatch.setattr(tune, "_PATH", tmp_path / "legacy.json")
    tune._write({})

    g = Graph({"h": 32})
    x, r = g.input("x", ("m", "h"), "f16"), g.input("r", ("m", "h"), "f16")
    xf = g.cast(x, "f32")
    g.output("y", g.add(g.mul(g.sigmoid(xf), xf), g.cast(r, "f32")), "f16")
    feed = {"x": torch.randn(1, 32, device="cuda", dtype=torch.float16),
            "r": torch.randn(1, 32, device="cuda", dtype=torch.float16)}
    region = PreparedRegion(g, backends=("triton",))
    sentinel = torch.empty_like(feed["x"])
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        assert region(feed) is None
        with pytest.raises(Unsupported, match="before graph capture"):
            region.prepare(feed["x"].device)
        sentinel.copy_(feed["x"])
    assert not region.is_prepared(feed["x"].device)

    def fallback(f):
        return {"y": (torch.sigmoid(f["x"].float()) * f["x"].float() + f["r"].float()).half()}

    payload = region.autotune({1: [feed]}, fallback, runs=1, pairs=1)
    assert payload["rows"]["1"]["candidates"]["triton"]["validated"]
    path = _cache_path(region.identity, _device_key(feed["x"].device))
    # Force only the cache-dispatch branch; these synthetic scores are not a benchmark claim.
    entry = payload["rows"]["1"]["candidates"]["triton"]
    compiled_key = entry["key"]
    entry.update(us=1.0, library_us=10.0)
    path.write_text(json.dumps(payload))
    loaded = PreparedRegion(g, backends=("triton",)).prepare(feed["x"].device)
    assert loaded.report["preparation"]["source"] == "cache"
    cold_capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cold_capture):
        assert loaded(feed) is None
        sentinel.copy_(feed["x"])
    torch.testing.assert_close(loaded(feed)["y"], fallback(feed)["y"], rtol=2e-3, atol=2e-3)
    mismatch = {k: v.expand(2, -1).contiguous() for k, v in feed.items()}
    assert loaded(mismatch) is None
    mismatch = feed | {"x": torch.randn(1, 64, device="cuda", dtype=torch.float16)[:, ::2]}
    assert loaded(mismatch) is None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = loaded(feed)["y"]
    feed["x"].mul_(.5)
    graph.replay()
    torch.testing.assert_close(out, fallback(feed)["y"], rtol=2e-3, atol=2e-3)
    entry["key"] = "stale code"
    path.write_text(json.dumps(payload))
    assert PreparedRegion(g, backends=("triton",)).prepare(feed["x"].device)(feed) is None
    entry.update(key=compiled_key, validated=False)
    path.write_text(json.dumps(payload))
    assert PreparedRegion(g, backends=("triton",)).prepare(feed["x"].device)(feed) is None
    payload["identity"] = "old compiler"
    path.write_text(json.dumps(payload))
    stale = PreparedRegion(g, backends=("triton",)).prepare(feed["x"].device)
    assert stale(feed) is None and stale.report["preparation"]["source"] == "legacy"
    path.write_text("{broken")
    legacy = PreparedRegion(g, backends=("triton",)).prepare(feed["x"].device)
    assert legacy(feed) is None
    compiled = compile_graph(g)
    tune.record(compiled, 1, [KernelConfig(*c) for c in entry["configs"]], 1.0)
    tune.record_library([compiled], 1, 10.0)
    legacy.prepare(feed["x"].device)
    assert legacy(mismatch) is None
    torch.testing.assert_close(legacy(feed)["y"], fallback(feed)["y"], rtol=2e-3, atol=2e-3)
    tune._write({})


@cuda
def test_prepared_region_resolves_split_k_from_parent_record(monkeypatch, tmp_path):
    from freetoken.fusion.backend import PreparedRegion

    monkeypatch.setenv("FT_FUSION_BACKEND_CACHE", str(tmp_path / "decisions"))
    monkeypatch.setattr(tune, "_PATH", tmp_path / "tuned.json")
    g = Graph({"k": 2048, "n": 8})
    g.output("y", g.contract(g.input("x", ("m", "k"), "f16"),
                            g.input("w", ("n", "k"), "f16"), ("k",)), "f16")
    parent = compile_graph(g)
    split = parent.split(4)
    configs = tune.minimum_configs(split, 1)
    tune.record(parent, 1, configs, 1.0, split_k=4)
    tune.record_library([parent], 1, 10.0)
    try:
        feed = {"x": torch.randn(1, 2048, device="cuda").half(),
                "w": torch.randn(8, 2048, device="cuda").half() * .02}
        region = PreparedRegion(g, backends=("triton",)).prepare(feed["x"].device, examples=[feed])
        assert region.choice(feed)[0].key == split.key
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = region(feed)
        feed["x"].normal_()
        graph.replay()
        reference.check(g, got, feed)
    finally:
        tune._write({})


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_traced_grouped_plus_one_norm_matches_torch(dtype):
    from freetoken.models.qwen4_exp.hc import grouped_plus_one_rms_norm

    def formula(x, w):
        return grouped_plus_one_rms_norm(x, w, 1e-6, 3)

    feed = {"x": torch.randn(4, 192, device="cuda").to(dtype),
            "w": torch.linspace(-.5, .5, 192, device="cuda").to(dtype)}
    g = trace(formula, sizes={"h": 192}, inputs={"x": TensorSpec(("m", "h"), dtype),
                                                "w": TensorSpec(("h",), dtype)})
    expected = formula(**feed)
    torch.testing.assert_close(compile_graph(g)(feed)["output"], expected, rtol=2e-3, atol=2e-3)

@cuda
@pytest.mark.skipif(torch.version.hip is None, reason="native HIP backend")
def test_backend_cache_builds_only_the_fastest_eligible_recipe(monkeypatch, tmp_path):
    import json
    from freetoken.fusion.backend import PreparedRegion, _cache_path, _device_key, _signature
    from freetoken.layers.quantization.requant import quantize_iq4_nl

    monkeypatch.setenv("FT_FUSION_BACKEND_CACHE", str(tmp_path))
    g = Graph({"k": 32, "n": 11})
    x = g.input("x", ("m", "k"), "f16")
    activation = g.cast(g.silu(g.cast(x, "f32")), "f16")
    g.output("y", g.contract(activation, g.input("w", ("n", "k"), "iq4_nl"), ("k",)), "f16")
    feed = {"x": torch.randn(1, 32, device="cuda", dtype=torch.float16),
            "w": quantize_iq4_nl(torch.randn(11, 32, device="cuda") * .03)}
    region = PreparedRegion(g)
    candidates = {}
    for recipe in region.recipes:
        compiled = recipe.build(g)
        configs = tune.minimum_configs(compiled, 1)
        reference.check(g, compiled(feed, configs), feed, rtol=2e-3, atol=2e-3)
        candidates[recipe.name] = dict(key=compiled.key, validated=True,
            configs=[[c.block_n, c.block_k, c.num_warps, c.block_m] for c in configs],
            us={"triton": 3.0, "triton:split": 4.0, "hip:split": 1.0, "hip:inline": 2.0}[recipe.name], library_us=10.0)
    # Synthetic timings isolate recipe loading from timer noise.
    device = _device_key(feed["x"].device)
    path = _cache_path(region.identity, device)
    path.write_text(json.dumps(dict(identity=region.identity, device=device,
        rows={"1": dict(signature=_signature(feed), candidates=candidates)})))
    loaded = PreparedRegion(g).prepare(feed["x"].device, examples=[feed])
    assert loaded.report["preparation"]["compiled"] == ["hip:split"]
    assert loaded.choice(feed)[0].key == candidates["hip:split"]["key"]
    reference.check(g, loaded(feed), feed, rtol=2e-3, atol=2e-3)


def test_tuning_recorded_before_the_row_schedule_entered_the_key_still_applies_when_explicit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from freetoken.fusion import tune

    table = {"gfxtest|oldkey|1": {"configs": [[4, 1024, 8, 1]], "us": 3.0, "library_us": 9.0},   # names its row tile
             "gfxtest|oldkey|4": {"configs": [[4, 1024, 8]], "us": 3.5, "library_us": 9.0},      # relied on the old default
             "gfxtest|newkey|8": {"configs": [[4, 1024, 4, 2]], "us": 4.0, "library_us": 9.0}}
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps(table))
    monkeypatch.setattr(tune, "_PATH", path)
    for cached in (tune._table, tune._rows_tuned, tune._best, tune._select):
        cached.cache_clear()
    try:
        row_kernel = SimpleNamespace(row_block=1024)
        compiled = SimpleNamespace(key="newkey", legacy_key="oldkey", built=[row_kernel])
        assert sorted(tune.tuned_rows("gfxtest", compiled)) == [1, 8]
        assert tune.entry("gfxtest", compiled, 4) is None
        gemv = SimpleNamespace(key="newkey", legacy_key="oldkey", built=[SimpleNamespace(row_block=None)])
        assert sorted(tune.tuned_rows("gfxtest", gemv)) == [1, 4, 8]  # a contraction has no row tile to be implicit about
        assert sorted(tune.tuned_rows("gfxtest", SimpleNamespace(key="newkey", legacy_key=None, built=[row_kernel]))) == [8]
    finally:
        for cached in (tune._table, tune._rows_tuned, tune._best, tune._select):
            cached.cache_clear()


def test_a_kernel_without_tuning_is_reported_once(tmp_path, monkeypatch, caplog):
    from types import SimpleNamespace

    from freetoken.fusion import tune

    path = tmp_path / "tuned.json"
    path.write_text("{}")
    monkeypatch.setattr(tune, "_PATH", path)
    for cached in (tune._table, tune._rows_tuned, tune._best, tune._select):
        cached.cache_clear()
    tune._untuned_seen.clear()
    del tune.untuned[:]
    try:
        class Kernel:  # hashable, as the cached selectors need
            key, legacy_key, built, output_names = "k1", None, [], ["xq"]

        kernel = Kernel()
        with caplog.at_level("WARNING", logger="freetoken.fusion"):
            assert tune._select("gfxtest", (kernel,), 3, 0) is None
            assert tune._select("gfxtest", (kernel,), 4, 0) is None       # the same outcome: not repeated
            assert tune._select("gfxtest", (kernel,), 2, 4) == "default"  # a different outcome is its own line
        assert [(u[1], u[3]) for u in tune.untuned] == [(("xq",), "the library path runs"), (("xq",), "default tiles run")]
        assert sum("no tuning for gfxtest" in r.message for r in caplog.records) == 2
    finally:
        for cached in (tune._table, tune._rows_tuned, tune._best, tune._select):
            cached.cache_clear()
        tune._untuned_seen.clear()
        del tune.untuned[:]
