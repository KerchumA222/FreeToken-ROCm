"""Generated hyper-connection boundary kernels against the six launches they replace."""

from __future__ import annotations

import pytest
import torch

from freetoken.fusion.compile import KernelConfig, partition
from freetoken.fusion.hc import build_boundary_graph, default_configs

HIDDEN, HC, LOWRANK, PAD, EPS = 2560, 4, 320, 12, 1e-6
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_boundary_partitions_into_two_kernels():
    g = build_boundary_graph(hidden=HIDDEN, hc=HC, lowrank=LOWRANK, pad=PAD, eps=EPS, dtype="bf16", combine=True, inject=True)
    plan = partition(g)
    assert len(plan.kernels) == 2
    down, up = plan.kernels
    names = {plan.buffers[n.id] for n in down.stores}
    # the combine result and the inject logits are outputs; the SiLU activation and the norm statistic cross to the up kernel
    assert {"R_out", "s_out"} <= names and len(names) == 4
    assert [plan.buffers[n.id] for n in up.stores] == ["x"]
    assert up.remat, "the normalized streams are recomputed in the gate mix, not stored"


def test_split_stats_moves_the_statistics_to_a_row_kernel():
    g = build_boundary_graph(hidden=HIDDEN, hc=HC, lowrank=LOWRANK, pad=PAD, eps=EPS, dtype="bf16", combine=True, inject=True)
    plan = partition(g, split_stats=True)
    rows, down, up = plan.kernels
    assert rows.contract is None and down.contract is not None and up.contract is not None
    assert {plan.buffers[n.id] for n in rows.stores} >= {"R_out"} and len(rows.stores) == 2  # R' and rn
    assert not down.prologue and not down.remat, "the down GEMV loads rn; recomputing it in every program costs more"
    assert not up.remat, "rn is in memory already, so the gate mix loads it"


def _weights(dtype, gen, inject=True):
    n_down = LOWRANK + (HC + PAD if inject else 0)
    w_down = torch.randn(n_down, HC * HIDDEN, device="cuda", dtype=dtype, generator=gen) * 0.02
    if inject:
        w_down[LOWRANK + HC:] = 0
    w_up = torch.randn(HC * HIDDEN, LOWRANK, device="cuda", dtype=dtype, generator=gen) * 0.05
    w_norm = torch.randn(HC * HIDDEN, device="cuda", dtype=dtype, generator=gen) * 0.1
    return w_down, w_up, w_norm


def _unfused(R, y, s_prev, w_down, w_up, w_norm, combine, inject):
    from freetoken.kernel.triton.hc import grouped_gemma_rmsnorm, hc_combine, hc_gate_mix, hc_silu
    from freetoken.kernel.triton.small_gemv import dense_linear

    if combine:
        R = hc_combine(R, y, s_prev, HC)
    rn = grouped_gemma_rmsnorm(R, w_norm, EPS, HC)
    down = dense_linear(rn, w_down)
    lora = down[:, :LOWRANK]
    gate = dense_linear(hc_silu(lora, HC), w_up)
    return R, hc_gate_mix(rn, gate, HC), (down[:, LOWRANK:LOWRANK + HC] if inject else None)


def _reference64(R, y, s_prev, w_down, w_up, w_norm, combine):
    R, w_down, w_up, w_norm = (t.double() for t in (R, w_down, w_up, w_norm))
    if combine:
        R = (R.unflatten(-1, (HC, HIDDEN)) + y.double().unsqueeze(-2) * (2 * torch.sigmoid(s_prev.double() / HC)).unsqueeze(-1)).flatten(-2)
    Rs = R.unflatten(-1, (HC, HIDDEN))
    rn = (Rs * torch.rsqrt(Rs.pow(2).mean(-1, keepdim=True) + EPS)).flatten(-2) * (1 + w_norm)
    down = rn @ w_down.T
    gate = torch.nn.functional.silu(down[:, :LOWRANK] / HC) @ w_up.T
    x = (torch.sigmoid(gate) * rn).unflatten(-1, (HC, HIDDEN)).mean(-2)
    return x


@cuda
@pytest.mark.parametrize("rows", [1, 4, 5])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("combine,inject", [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize("split", [True, False])
def test_boundary_matches_unfused(rows, dtype, combine, inject, split):
    from freetoken.fusion.hc import boundary_kernels

    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + combine * 2 + inject)
    R = torch.randn(rows, HC * HIDDEN, device="cuda", dtype=dtype, generator=gen)
    y = torch.randn(rows, HIDDEN, device="cuda", dtype=dtype, generator=gen)
    s_prev = torch.randn(rows, HC, device="cuda", dtype=dtype, generator=gen)
    w_down, w_up, w_norm = _weights(dtype, gen, inject)

    compiled = boundary_kernels(HIDDEN, HC, LOWRANK, PAD if inject else 0, EPS, dtype, combine, inject, split)
    feed = {"R": R, "w_norm": w_norm, "w_down": w_down, "w_up": w_up}
    if combine:
        feed |= {"y": y, "s_prev": s_prev}
    other = [KernelConfig(4, 512, 2), KernelConfig(16, 128, 2)]
    for configs in (default_configs(compiled), ([KernelConfig(num_warps=8)] if split else []) + other):
        out = compiled(feed, configs)
        R_ref, x_ref, s_ref = _unfused(R, y, s_prev, w_down, w_up, w_norm, combine, inject)
        if combine:
            torch.testing.assert_close(out["R_out"], R_ref, rtol=0, atol=0)
        if inject:
            torch.testing.assert_close(out["s_out"], s_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out["x"], x_ref, rtol=2e-2, atol=2e-2)
        # no further from the float64 answer than the unfused chain is
        x64 = _reference64(R, y, s_prev, w_down, w_up, w_norm, combine)
        fused_err = (out["x"].double() - x64).abs().max().item()
        unfused_err = (x_ref.double() - x64).abs().max().item()
        assert fused_err <= 1.5 * unfused_err + 1e-3, (fused_err, unfused_err)


def test_a_down_gemv_that_loads_rn_runs_one_flat_k_loop():
    from freetoken.fusion.compile import compile_graph

    g = build_boundary_graph(hidden=HIDDEN, hc=HC, lowrank=LOWRANK, pad=PAD, eps=EPS, dtype="bf16", combine=True, inject=True)
    src = compile_graph(g, split_stats=True).source
    down = src[src.index("def fused_k1"):src.index("def fused_k2")]
    assert down.count("for k0 in range") == 1 and f"range(0, {HC * HIDDEN}, BLOCK_K)" in down, down


@cuda
@pytest.mark.parametrize("rows", [16, 300, 1024])
def test_prefill_glue_differs_from_the_hand_kernels_only_by_rounding(rows):
    """The glue the model runs past decode sizes (combine + norm, gate mix) against hc_combine_norm and hc_gate_mix."""
    from freetoken.fusion import verify
    from freetoken.fusion.hc import combine_norm_kernel, gate_mix_kernel
    from freetoken.kernel.triton.hc import hc_combine_norm, hc_gate_mix

    torch.manual_seed(rows)
    dt = torch.float16
    big = torch.randn(rows + 1, HC * HIDDEN + 8, device="cuda", dtype=dt)
    R = big[1:, : HC * HIDDEN]  # a strided view, as a slice of a wider buffer would be
    y = torch.randn(rows, HIDDEN, device="cuda", dtype=dt)
    s = torch.randn(rows, HC + 4, device="cuda", dtype=dt)[:, :HC]
    w = 0.1 * torch.randn(HC * HIDDEN, device="cuda", dtype=dt)
    got = combine_norm_kernel(HIDDEN, HC, EPS, dt, dt)({"R": R, "y": y, "s_prev": s, "w_norm": w})
    want_R, want_rn = hc_combine_norm(R, y, s, w, EPS, HC)
    assert torch.equal(got["R_out"].view_as(want_R), want_R)
    assert verify.rounding_only(got["rn"].view_as(want_rn), want_rn)
    gate = torch.randn(rows, HC * HIDDEN, device="cuda", dtype=dt) * 3
    x = gate_mix_kernel(HIDDEN, HC, dt)({"gate": gate, "rn": want_rn})["x"]
    assert verify.rounding_only(x, hc_gate_mix(want_rn, gate, HC))


def test_a_gemv_epilogue_can_write_q8_blocks_in_whole_block_tiles():
    from freetoken.fusion.hc import boundary_kernels

    compiled = boundary_kernels(HIDDEN, HC, LOWRANK, PAD, EPS, torch.float16, True, True, True, None, True)
    assert compiled.output_names[-1] == "xq" and [b.n_multiple for b in compiled.built] == [1, 1, 32]
    plain = boundary_kernels(HIDDEN, HC, LOWRANK, PAD, EPS, torch.float16, True, True, True)
    assert plain.key != compiled.key and all(b.n_multiple == 1 for b in plain.built)


@cuda
@pytest.mark.parametrize("rows", [1, 3])
def test_boundary_q8_output_is_the_library_quantizer_of_its_block_input(rows):
    from freetoken.fusion import reference
    from freetoken.fusion.hc import boundary_kernels, default_configs
    from freetoken.kernel import ggml

    torch.manual_seed(rows)
    dt = torch.float16
    rand = lambda *s, scale=1.0: (torch.randn(*s, device="cuda") * scale).to(dt)
    w_down = rand(LOWRANK + HC + PAD, HC * HIDDEN, scale=0.02)
    w_down[LOWRANK + HC:] = 0
    feed = {"R": rand(rows, HC * HIDDEN), "y": rand(rows, HIDDEN), "s_prev": rand(rows, HC), "w_norm": rand(HC * HIDDEN, scale=0.1),
            "w_down": w_down, "w_up": rand(HC * HIDDEN, LOWRANK, scale=0.05)}
    compiled = boundary_kernels(HIDDEN, HC, LOWRANK, PAD, EPS, dt, True, True, True, None, True)
    configs = default_configs(compiled)
    with pytest.raises(AssertionError):
        compiled(feed, configs)  # the hand tile of 4 outputs does not hold whole blocks
    configs[-1] = KernelConfig(block_n=32, block_k=64, num_warps=4)
    out = compiled(feed, configs)
    reference.check(compiled.plan.graph, out, feed)
    worst, frac = reference.q8_code_delta(out["xq"], ggml.quantize_q8_1(out["x"]))
    assert worst <= 1 and frac < 1e-3


def test_a_moe_tail_boundary_is_the_plain_boundary_of_the_summed_pieces():
    """On the reference evaluator, bit for bit: the tail's rounding points are those of the two kernels it replaces."""
    from freetoken.fusion import reference

    torch.manual_seed(5)
    kw = dict(hidden=64, hc=4, lowrank=16, pad=12, eps=EPS, dtype="f16", combine=True, inject=True)
    feed = {"R": torch.randn(3, 256).half(), "s_prev": torch.randn(3, 4).half(), "w_norm": (torch.randn(256) * 0.1).half(),
            "w_down": (torch.randn(32, 256) * 0.02).half(), "w_up": (torch.randn(256, 16) * 0.05).half()}
    pieces = {"routes": torch.randn(3, 5 * 64).half(), "weights": torch.rand(3, 5), "gate": torch.rand(3), "shared": torch.randn(3, 64).half()}
    r = pieces["routes"].view(3, 5, 64).float() * pieces["weights"][:, :, None]
    routed = sum(r[:, j] for j in range(1, 5)) + r[:, 0] if False else r[:, 0] + r[:, 1] + r[:, 2] + r[:, 3] + r[:, 4]
    y = (routed.half().float() + pieces["gate"][:, None] * pieces["shared"].float()).half()
    got = reference.evaluate(build_boundary_graph(**kw, tail=5), feed | pieces)
    want = reference.evaluate(build_boundary_graph(**kw), feed | {"y": y})
    assert set(got) == set(want) == {"R_out", "s_out", "x"} and all(torch.equal(got[k], want[k]) for k in got)


@cuda
@pytest.mark.parametrize("rows", [1, 4])
def test_moe_tail_boundary_matches_the_hand_kernels_within_rounding(rows):
    from freetoken.fusion import verify
    from freetoken.fusion.hc import boundary_kernels, default_configs
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add

    torch.manual_seed(rows)
    dt = torch.float16
    rand = lambda *s, scale=1.0: (torch.randn(*s, device="cuda") * scale).to(dt)
    w_down = rand(LOWRANK + HC + PAD, HC * HIDDEN, scale=0.02)
    w_down[LOWRANK + HC:] = 0
    feed = {"R": rand(rows, HC * HIDDEN), "s_prev": rand(rows, HC), "w_norm": rand(HC * HIDDEN, scale=0.1), "w_down": w_down,
            "w_up": rand(HC * HIDDEN, LOWRANK, scale=0.05)}
    routes, weights = rand(rows, 10, HIDDEN), torch.rand(rows, 10, device="cuda") / 5
    shared, gate = rand(rows, HIDDEN), torch.rand(rows, device="cuda")
    y = shared_gate_mul_add(ggml.moe_weighted_sum(routes, weights), shared, gate)
    for split in (True, False):
        tail = boundary_kernels(HIDDEN, HC, LOWRANK, PAD, EPS, dt, True, True, split, None, False, 10)
        plain = boundary_kernels(HIDDEN, HC, LOWRANK, PAD, EPS, dt, True, True, split)
        got = tail(feed | {"routes": routes.view(rows, -1), "weights": weights, "shared": shared, "gate": gate}, default_configs(tail))
        want = plain(feed | {"y": y}, default_configs(plain))
        # R + y * inject can cancel, so a one-step difference in y is several steps of a small result: bound it by the operands
        report = verify.rounding_report(got["R_out"], want["R_out"])
        assert report["differing"] <= 5e-3 * report["elements"]
        assert verify.operand_steps(got["R_out"], want["R_out"], feed["R"], y.repeat(1, HC) * 2) < 1.5
        torch.testing.assert_close(got["x"].float(), want["x"].float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(got["s_out"].float(), want["s_out"].float(), rtol=1e-2, atol=1e-2)


@cuda
@pytest.mark.parametrize("rows", [1, 3, 4])
@pytest.mark.parametrize("combine,tail", [(False, 0), (True, 0), (True, 8)])
def test_quantized_glue_matches_the_library(rows, combine, tail):
    """The three glue kernels around ggml's two GEMVs (Qwen4 geometry) against the library kernels and quantize_q8_1."""
    from freetoken.fusion.hc import quantized_glue_kernels
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.hc import grouped_gemma_rmsnorm, hc_combine_norm, hc_gate_mix, hc_silu
    from freetoken.models.qwen4_exp.hc import MoeTail

    H, lowrank, n_down, dt = 2048, 256, 272, torch.float16
    gen = torch.Generator(device="cuda").manual_seed(0)
    rnd = lambda *shape: torch.randn(*shape, device="cuda", dtype=dt, generator=gen)  # noqa: E731
    pre, mid, post = quantized_glue_kernels(H, HC, lowrank, n_down, EPS, dt, dt, combine, tail, "f32")
    w, R, D = rnd(HC * H) * 0.1, rnd(rows, HC * H), rnd(rows, n_down)
    feed = {"R": R, "w_norm": w}
    if combine:
        s_prev = D[:, lowrank:lowrank + HC]  # row-strided, as the down GEMV leaves it
        if tail:
            routes, shared = rnd(rows, tail, H), rnd(rows, H)
            weights = torch.softmax(torch.randn(rows, tail, device="cuda", generator=gen), -1)
            gate = torch.sigmoid(torch.randn(rows, device="cuda", generator=gen))
            feed |= {"routes": routes.view(rows, -1), "weights": weights, "shared": shared, "gate": gate, "s_prev": s_prev}
            y = MoeTail(routes, weights, shared, gate).materialize()
        else:
            y = rnd(rows, H)
            feed |= {"y": y, "s_prev": s_prev}
        R_ref, rn_ref = hc_combine_norm(R, y, s_prev, w, EPS, HC)
    else:
        rn_ref = grouped_gemma_rmsnorm(R, w, EPS, HC)
    out = pre(feed, [KernelConfig(num_warps=4)])
    if combine:
        torch.testing.assert_close(out["R_out"], R_ref, atol=1e-3, rtol=0)
    torch.testing.assert_close(out["rn"], rn_ref, atol=1e-3, rtol=0)
    assert (out["rnq"] != ggml.quantize_q8_1(out["rn"])).float().mean() < 1e-3
    laq = mid({"D": D[:, :lowrank]}, [KernelConfig(block_k=32, num_warps=1)])["laq"]
    assert torch.equal(laq, ggml.quantize_q8_1(hc_silu(D[:, :lowrank], HC)))
    G = rnd(rows, HC * H)
    got = post({"G": G, "rn": out["rn"]}, [KernelConfig(block_k=32, num_warps=2)])
    torch.testing.assert_close(got["x"], hc_gate_mix(out["rn"], G, HC), atol=1e-4, rtol=0)
    assert torch.equal(got["xq"], ggml.quantize_q8_1(got["x"]))
