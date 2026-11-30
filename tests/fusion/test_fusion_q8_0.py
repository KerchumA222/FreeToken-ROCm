"""Contractions over packed ggml Q8_0 weights: the first quantized-GEMV hook."""

from __future__ import annotations

import pytest
import torch

from freetoken.fusion import reference
from freetoken.fusion.compile import KernelConfig, compile_graph
from freetoken.fusion.ir import Graph
from freetoken.fusion.trace import TensorSpec, trace

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def pack_q8_0(w: torch.Tensor) -> torch.Tensor:
    """``[N, K]`` floats as ggml Q8_0 rows ``[N, K / 32 * 34]`` uint8: per 32 values an fp16 scale ``amax / 127`` and 32 int8."""
    n, k = w.shape
    blocks = w.float().reshape(n, k // 32, 32)
    d = blocks.abs().amax(-1, keepdim=True) / 127
    q = torch.where(d == 0, torch.zeros_like(blocks), torch.round(blocks / d)).clamp(-127, 127).to(torch.int8)
    out = torch.empty(n, k // 32, 34, dtype=torch.uint8, device=w.device)
    out[..., :2] = d.to(torch.float16).view(torch.uint8)
    out[..., 2:] = q.view(torch.uint8)
    return out.reshape(n, -1)


def gemv_graph(n: int, k: int, dtype: str = "f16") -> Graph:
    g = Graph({"n": n, "k": k})
    g.output("y", g.contract(g.input("x", ("m", "k"), dtype), g.input("w", ("n", "k"), "q8_0"), ("k",)), dtype)
    return g


def test_reference_dequantizes_q8_0():
    torch.manual_seed(0)
    w = torch.randn(8, 64)
    packed = pack_q8_0(w)
    x = torch.eye(64)[:3].half()
    got = reference.evaluate(gemv_graph(8, 64), {"x": x, "w": packed}, precise=True)["y"]
    torch.testing.assert_close(got.float(), w[:, :3].T, rtol=1e-2, atol=1e-2)  # dequantized within Q8_0 resolution


def test_packed_specialization_rejects_an_elementwise_weight_use():
    g = Graph({"k": 32})
    x = g.input("x", ("m", "k"), "f16")
    w = g.input("w", ("k",), "f16")
    g.output("y", g.mul(x, w), "f16")
    with pytest.raises(ValueError, match="contraction weight"):
        g.with_packed_weights({"w": "q4_0"})


@cuda
@pytest.mark.skipif(torch.version.hip is None, reason="native HIP backend")
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_native_gelu_projection_preserves_rounding(approximate):
    from freetoken.fusion.hip import compile_hip
    from freetoken.kernel import ggml

    torch.manual_seed(131)
    n, k = 11, 96
    def formula(x, w, residual):
        act = torch.nn.functional.gelu(x.float(), approximate=approximate).half()
        return {"y": torch.nn.functional.linear(act, w) + residual}

    g = trace(formula, sizes={"n": n, "k": k}, inputs={
        "x": TensorSpec(("m", "k"), torch.float16), "w": TensorSpec(("n", "k"), torch.float16),
        "residual": TensorSpec(("m", "n"), torch.float16)}).with_packed_weights({"w": "q8_0"})
    packed = pack_q8_0(torch.randn(n, k, device="cuda") * .05)
    x = torch.randn(3, k, device="cuda", dtype=torch.float16)
    residual = torch.randn(3, n, device="cuda", dtype=torch.float16)
    decoded = ggml.dequantize(packed, 8, k, torch.float32)
    act = torch.nn.functional.gelu(x.float(), approximate=approximate).half()
    expected = torch.nn.functional.linear(act.float(), decoded).half() + residual
    actual = compile_hip(g)({"x": x, "w": packed, "residual": residual})["y"]
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("kind,ggml_type,block_bytes", [("q4_0", 2, 18), ("q4_1", 3, 20), ("q5_0", 6, 22), ("q5_1", 7, 24), ("iq4_nl", 20, 18)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_packed_low_bit_contraction_matches_independent_dequant(kind, ggml_type, block_bytes, dtype, device):
    from freetoken.layers.quantization.ggml_types import dequantize_cpu

    torch.manual_seed(97)
    n, k = 11, 96
    raw = torch.randint(0, 256, (n, k // 32, block_bytes), dtype=torch.uint8)
    scales = torch.linspace(-0.1, 0.15, n * (k // 32)).half().reshape(n, -1, 1)
    raw[..., :2] = scales.view(torch.uint8)
    if kind.endswith("_1"):
        raw[..., 2:4] = (scales - .2).half().view(torch.uint8)
    packed = raw.reshape(n, -1)
    decoded = torch.from_numpy(dequantize_cpu(packed.numpy(), ggml_type, k)).to(device)
    dt = "f16" if dtype == torch.float16 else "bf16"
    dense = trace(lambda x, w: {"y": torch.nn.functional.linear(x, w)}, sizes={"n": n, "k": k}, inputs={
        "x": TensorSpec(("m", "k"), dtype), "w": TensorSpec(("n", "k"), dtype)})
    g = dense.with_packed_weights({"w": kind})
    assert next(v for v in dense.nodes if v.op == "input" and v.attr["name"] == "w").dtype == dt
    x = torch.randn(3, k, device=device, dtype=dtype)
    feed = {"x": x, "w": packed.to(device)}
    expected = torch.nn.functional.linear(x.float(), decoded.float()).to(dtype)
    ref = reference.evaluate(g, feed)["y"]
    torch.testing.assert_close(ref, expected, rtol=2e-3, atol=2e-3)
    if device == "cuda":
        for block_k in (32, 128):
            got = compile_graph(g)(feed, [KernelConfig(4, block_k, 2)])["y"]
            torch.testing.assert_close(got, expected, rtol=2e-3, atol=2e-3)
        def formula(x, w, residual):
            activation = torch.nn.functional.silu(x.float()).to(x.dtype)
            return {"y": torch.nn.functional.linear(activation, w) + residual}

        fused = trace(formula, sizes={"n": n, "k": k}, inputs={
            "x": TensorSpec(("m", "k"), dtype), "w": TensorSpec(("n", "k"), dtype),
            "residual": TensorSpec(("m", "n"), dtype)}).with_packed_weights({"w": kind})
        fused_feed = feed | {"residual": torch.randn(3, n, device=device, dtype=dtype)}
        fused_expected = (torch.nn.functional.linear(torch.nn.functional.silu(x.float()).to(dtype).float(), decoded.float()).to(dtype)
                          + fused_feed["residual"]).to(dtype)
        for split in (False, True):
            generated = compile_graph(fused, split_prologue=split)
            torch.testing.assert_close(generated(fused_feed)["y"], fused_expected, rtol=2e-3, atol=2e-3)
        if torch.version.hip:
            from freetoken.fusion.hip import compile_hip

            native = compile_hip(fused)
            torch.testing.assert_close(native(fused_feed)["y"], fused_expected, rtol=2e-3, atol=2e-3)


@cuda
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("n,k", [(336, 10240), (10240, 320), (64, 2560)])
@pytest.mark.parametrize("config", [KernelConfig(2, 256, 2), KernelConfig(4, 1024, 4)])
def test_q8_0_gemv_matches_the_dequantized_reference_and_ggml(rows, n, k, config):
    from freetoken.kernel import ggml

    torch.manual_seed(n + rows)
    w = torch.randn(n, k, device="cuda") * 0.05
    packed = pack_q8_0(w)
    x = torch.randn(rows, k, device="cuda", dtype=torch.float16)
    g = gemv_graph(n, k)
    got = compile_graph(g)({"x": x, "w": packed}, [config])["y"]
    want = reference.evaluate(g, {"x": x, "w": packed})["y"]
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3)
    if torch.version.hip and n == 64 and config.block_k == 256:
        from freetoken.fusion.hip import compile_hip

        native = compile_hip(g)({"x": x, "w": packed})["y"]
        torch.testing.assert_close(native, want, rtol=2e-3, atol=2e-3)
    # ggml quantizes the activation to q8_1 as well: same weights, coarser activation
    ggml_out = ggml.mul_mat(packed, 8, x)
    torch.testing.assert_close(got.float(), ggml_out.float(), rtol=5e-2, atol=5e-2 * float(want.abs().max()))


@cuda
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("split", [True, False])
def test_hyper_connection_boundary_with_q8_0_weights(rows, split):
    from freetoken.fusion.hc import boundary_kernels, build_boundary_graph, default_configs

    hidden, hc, lowrank, pad, eps = 2560, 4, 320, 12, 1e-6
    torch.manual_seed(rows)
    w_down = torch.randn(lowrank + hc + pad, hc * hidden, device="cuda") * 0.02
    w_down[lowrank + hc:] = 0
    feed = {"R": torch.randn(rows, hc * hidden, device="cuda", dtype=torch.float16),
            "y": torch.randn(rows, hidden, device="cuda", dtype=torch.float16),
            "s_prev": torch.randn(rows, hc, device="cuda", dtype=torch.float16),
            "w_norm": (0.1 * torch.randn(hc * hidden, device="cuda")).half(),
            "w_down": pack_q8_0(w_down), "w_up": pack_q8_0(torch.randn(hc * hidden, lowrank, device="cuda") * 0.05)}
    compiled = boundary_kernels(hidden, hc, lowrank, pad, eps, torch.float16, True, True, split, "q8_0")
    got = compiled(feed, default_configs(compiled))
    g = build_boundary_graph(hidden=hidden, hc=hc, lowrank=lowrank, pad=pad, eps=eps, dtype="f16", combine=True, inject=True,
                             weight_dtype="q8_0")
    reference.check(g, got, feed)
