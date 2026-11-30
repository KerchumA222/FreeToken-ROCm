"""Coverage for new models: more elementwise math, top-k / argmax, scatter into state, and verified in-place outputs."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from freetoken.fusion import reference
from freetoken.fusion.compile import KernelConfig, Unsupported, compile_graph
from freetoken.fusion.trace import TensorSpec, trace

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


def run(g, feed, device):
    return compile_graph(g)(feed) if device == "cuda" else reference.evaluate(g, feed)


@pytest.mark.parametrize("device", devices)
def test_elementwise_math(device):
    def formula(x):
        x = x.float()
        y = F.gelu(x) + F.gelu(x, approximate="tanh") * torch.tanh(x) + torch.sqrt(torch.abs(x)) + torch.log(torch.abs(x) + 1)
        return (y + F.relu(x)).half()

    g = trace(formula, sizes={"h": 1000}, inputs={"x": TensorSpec(("m", "h"), torch.float16)})
    x = torch.randn(3, 1000, device=device, dtype=torch.float16) * 3
    torch.testing.assert_close(run(g, {"x": x}, device)["output"], formula(x), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("k", [1, 8])
def test_router_topk_of_a_softmax(device, k):
    def route(logits):
        weights, experts = torch.topk(torch.softmax(logits.float(), -1), k, -1)
        return {"weights": weights / weights.sum(-1, keepdim=True), "experts": experts}

    g = trace(route, sizes={"e": 256}, inputs={"logits": TensorSpec(("m", "e"), torch.float16)})
    torch.manual_seed(k)
    logits = torch.randn(5, 256, device=device, dtype=torch.float16) * 4
    got, want = run(g, {"logits": logits}, device), route(logits)
    torch.testing.assert_close(got["experts"], want["experts"].reshape(5, -1), rtol=0, atol=0)
    torch.testing.assert_close(got["weights"], want["weights"].reshape(5, -1), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", devices)
def test_greedy_argmax_and_max(device):
    def pick(logits):
        best, token = logits.float().max(-1)
        return {"token": logits.argmax(-1), "token2": token, "best": best}

    g = trace(pick, sizes={"v": 4096}, inputs={"logits": TensorSpec(("m", "v"), torch.float16)})
    logits = torch.randn(4, 4096, device=device, dtype=torch.float16)
    got = run(g, {"logits": logits}, device)
    assert torch.equal(got["token"].reshape(-1), logits.argmax(-1)) and torch.equal(got["token2"].reshape(-1), logits.argmax(-1))
    torch.testing.assert_close(got["best"].reshape(-1), logits.float().amax(-1))


@pytest.mark.parametrize("device", devices)
def test_norm_then_scatter_into_a_cache_by_slot(device):
    def store(k, w, slots, cache):
        kf = k.float()
        kn = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + 1e-6)).half() * w
        return {"cache": cache.index_copy(0, slots, kn)}

    g = trace(store, sizes={"d": 128, "s": 64}, inputs={
        "k": TensorSpec(("m", "d"), torch.float16), "w": TensorSpec(("d",), torch.float16),
        "slots": TensorSpec(("m",), torch.int64), "cache": TensorSpec(("s", "d"), torch.float16)})
    k = torch.randn(4, 128, device=device, dtype=torch.float16)
    w = torch.rand(128, device=device, dtype=torch.float16) + 0.5
    cache = torch.randn(64, 128, device=device, dtype=torch.float16)
    slots = torch.tensor([7, -1, 3, 60], device=device)  # a negative slot (a padded token) is skipped
    keep = slots >= 0
    want = store(k[keep], w, slots[keep], cache.clone())["cache"]
    if device == "cuda":
        buf = cache.clone()
        out = compile_graph(g)({"k": k, "w": w, "slots": slots, "cache": buf})["cache"]
        assert out.data_ptr() == buf.data_ptr()
        torch.testing.assert_close(buf, want, rtol=2e-3, atol=2e-3)
    else:
        torch.testing.assert_close(reference.evaluate(g, {"k": k, "w": w, "slots": slots, "cache": cache})["cache"], want)


def _norm_graph():
    def norm(x, w):
        xf = x.float()
        return {"y": ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)) * w.float()).half()}

    return trace(norm, sizes={"h": 4, "d": 64}, inputs={"x": TensorSpec(("m", "h", "d"), torch.float16),
                                                         "w": TensorSpec(("d",), torch.float16)})


def test_in_place_declarations_are_verified():
    compile_graph(_norm_graph(), inplace={"y": "x"})  # each program reads only the head it writes

    def center(x):  # every head program reads all four heads: writing x in place would race
        return {"y": (x.float() - x.float().mean(1, keepdim=True)).half()}

    g = trace(center, sizes={"h": 4, "d": 64}, inputs={"x": TensorSpec(("m", "h", "d"), torch.float16)})
    compile_graph(g)
    with pytest.raises(Unsupported):
        compile_graph(g, inplace={"y": "x"})


@cuda
def test_undeclared_overlap_is_rejected_and_declared_in_place_is_exact():
    g = _norm_graph()
    x = torch.randn(3, 4 * 64, device="cuda", dtype=torch.float16)
    w = torch.rand(64, device="cuda", dtype=torch.float16) + 0.5
    want = compile_graph(g)({"x": x, "w": w})["y"].clone()
    with pytest.raises(ValueError):
        compile_graph(g)({"x": x, "w": w, "y": x})
    buf = x.clone()
    compile_graph(g, inplace={"y": "x"})({"x": buf, "w": w, "y": buf})
    torch.testing.assert_close(buf, want, rtol=0, atol=0)


def test_overlap_is_exact_for_column_windows_of_one_buffer():
    from freetoken.fusion.compile import CompiledGraph

    qkv = torch.zeros(4, 3072)
    q, k = qkv[:, :2048], qkv[:, 2048:]
    assert not CompiledGraph._overlap(q, k) and CompiledGraph._overlap(q, qkv[:, 1000:2100])
    assert CompiledGraph._overlap(q, q) and not CompiledGraph._overlap(q, torch.zeros(4, 2048))


def _route_sum(h, weight, rows, out):
    """A MoE-style weighted accumulation: every route's row lands on its token's output row."""
    return {"out": out.index_add(0, rows, h.float() * weight.float().unsqueeze(-1))}


def _route_graph():
    return trace(_route_sum, sizes={"d": 96, "t": 5}, inputs={
        "h": TensorSpec(("m", "d"), torch.float16), "weight": TensorSpec(("m",), torch.float16),
        "rows": TensorSpec(("m",), torch.int64), "out": TensorSpec(("t", "d"), torch.float16)})


def _route_case(device, routes=40):
    torch.manual_seed(11)
    h = torch.randn(routes, 96, device=device, dtype=torch.float16)
    weight = torch.rand(routes, device=device, dtype=torch.float16)
    rows = torch.randint(0, 5, (routes,), device=device)
    rows[3] = -1  # a padded route adds nothing
    return h, weight, rows, torch.randn(5, 96, device=device, dtype=torch.float16)


def test_index_add_traces_to_an_accumulating_scatter_that_sums_shared_rows():
    g = _route_graph()
    node = g.outputs["out"]
    assert node.op == "scatter" and node.attr["accumulate"] == 32
    h, weight, rows, out = _route_case("cpu")
    got = reference.evaluate(g, {"h": h, "weight": weight, "rows": rows, "out": out})["out"]
    keep = rows >= 0
    want = out.float().index_add(0, rows[keep], h[keep].float() * weight[keep].float()[:, None])
    # the fp32 contributions are kept exactly and the sum is rounded to fp16 once: the correctly rounded result
    assert g.outputs["out"].args[0].dtype == "f32"
    assert torch.equal(got, want.to(torch.float16)) or (got.float() - want).abs().max() <= 2.0 ** -9  # fp32 index_add may itself round
    from freetoken.fusion import verify

    exact64 = out.double().index_add(0, rows[keep], h[keep].double() * weight[keep].double()[:, None])
    assert verify.rounding_report(got, exact64.to(torch.float16))["differing"] <= 2
    assert not torch.allclose(got.float(), out.float(), atol=0.1)  # and it did accumulate
    exact = reference.evaluate(g, {"h": h, "weight": weight, "rows": rows, "out": out}, precise=True)["out"]
    torch.testing.assert_close(exact.float(), want, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_accumulating_scatter_is_exact_and_independent_of_row_order():
    g = _route_graph()
    compiled = compile_graph(g)
    h, weight, rows, out = _route_case("cuda")
    want = reference.evaluate(g, {"h": h, "weight": weight, "rows": rows, "out": out})["out"]
    buf = out.clone()
    got = compiled({"h": h, "weight": weight, "rows": rows, "out": buf})["out"]
    assert got.data_ptr() == buf.data_ptr() and torch.equal(buf, want)  # the kernel's arithmetic is the reference's, bit for bit
    for seed in range(4):  # any order of the routes, and any row tiling, gives the same bits
        perm = torch.randperm(h.shape[0], generator=torch.Generator().manual_seed(seed)).cuda()
        again = out.clone()
        compiled({"h": h[perm], "weight": weight[perm], "rows": rows[perm], "out": again}, [KernelConfig(num_warps=1 + seed % 2 * 3, block_m=1 << seed % 3)])
        assert torch.equal(again, want)
    twice = buf.clone()
    compiled({"h": h, "weight": weight, "rows": rows, "out": twice})  # the scratch accumulator was left clear
    assert torch.equal(twice, reference.evaluate(g, {"h": h, "weight": weight, "rows": rows, "out": buf})["out"])
