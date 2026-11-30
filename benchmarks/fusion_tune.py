"""Tune the generated kernels on this GPU and score them against the hand-written kernels they stand in for.

    python benchmarks/fusion_tune.py [--cases hc gdn_tail ...] [--rows 1 4] [--no-save]

Each case is one piece of model glue written as a fusion graph. For every row count it checks the generated kernels against the torch
reference, tunes their tiles (saved to fusion/tuned.json unless --no-save) and times the hand-written path in the same captured-graph
harness. ``hc`` and ``gdn_tail`` are the graphs the Flash-Next model runs; the others exist as hand-fused kernels today.

``qsa_attend`` is different: a hand-written kernel (sparse attention) that stays as it is. Only its launch settings (tile width,
splits, warps, pipeline stages) are searched, from its built-in profile, and stored the same way (``freetoken.fusion.library``).
"""

from __future__ import annotations

import argparse

import torch

from freetoken.fusion import reference, tune, verify
from freetoken.fusion.compile import compile_graph
from freetoken.fusion.trace import TensorSpec, trace

DT = torch.float16
HIDDEN, HC, LOWRANK, PAD, EPS = 2560, 4, 320, 12, 1e-6


def rand(*shape, dtype=DT, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


def case_hc(rows, combine=True, inject=True):
    from freetoken.fusion.hc import boundary_kernels
    from freetoken.kernel.triton.hc import grouped_gemma_rmsnorm, hc_combine, hc_gate_mix, hc_silu
    from freetoken.kernel.triton.small_gemv import dense_linear

    pad = PAD if inject else 0
    variants = {"row kernel first": boundary_kernels(HIDDEN, HC, LOWRANK, pad, EPS, DT, combine, inject, True),
                "statistics in the GEMV": boundary_kernels(HIDDEN, HC, LOWRANK, pad, EPS, DT, combine, inject, False)}
    R, y, s = rand(rows, HC * HIDDEN), rand(rows, HIDDEN), rand(rows, HC)
    feeds = []
    for _ in range(16):  # sixteen boundaries' weights, so they stream from DRAM as in a decode step
        w_down = rand(LOWRANK + (HC + PAD if inject else 0), HC * HIDDEN, scale=0.02)
        w_down[LOWRANK + HC:] = 0
        feeds.append({"R": R, "w_norm": rand(HC * HIDDEN, scale=0.1), "w_down": w_down,
                      "w_up": rand(HC * HIDDEN, LOWRANK, scale=0.05)} | ({"y": y, "s_prev": s} if combine else {}))

    def hand(f):
        R2 = hc_combine(f["R"], f["y"], f["s_prev"], HC) if combine else f["R"]
        rn = grouped_gemma_rmsnorm(R2, f["w_norm"], EPS, HC)
        gate = dense_linear(hc_silu(dense_linear(rn, f["w_down"])[:, :LOWRANK], HC), f["w_up"])
        return hc_gate_mix(rn, gate, HC)

    return variants, feeds, hand


def case_gdn_tail(rows, kh=16, ratio=3, v=128):
    from freetoken.fusion.gdn import tail_kernel
    from freetoken.kernel import ggml
    from freetoken.kernel.fla import rms_norm_gated

    feed = {"core": rand(rows, kh * ratio * v), "z": rand(rows, kh * ratio * v), "w": rand(v, scale=0.1) + 1}

    def hand(f):
        y = rms_norm_gated(x=f["core"].reshape(-1, v), weight=f["w"], bias=None, z=f["z"].reshape(-1, v), eps=EPS,
                           is_rms_norm=True, norm_before_gate=True, activation="sigmoid").reshape(rows, -1)
        return ggml.quantize_q8_1(y.view(rows, kh, ratio, v).transpose(1, 2).reshape(rows, -1))

    return {"row kernel": tail_kernel(kh, ratio, v, EPS, DT, "sigmoid", True)}, [feed] * 8, hand


def case_rmsnorm_q8(rows, h=4096):
    """DeepSeek's norm that also emits q8_1 blocks (kernel/triton/norm_q8.py): fp32 stream in, fp16 and blocks out."""
    from freetoken.kernel.triton.norm_q8 import rmsnorm_q8_1

    def formula(x, w):
        return {"y": (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * w.float()).half()}

    g = trace(formula, sizes={"h": h}, inputs={"x": TensorSpec(("m", "h"), torch.float32), "w": TensorSpec(("h",), DT)})
    g.output_q8("xq", g.outputs["y"])
    feed = {"x": rand(rows, h, dtype=torch.float32, scale=2.0), "w": rand(h, scale=0.1) + 1}
    torch.testing.assert_close(reference.evaluate(g, feed)["y"], formula(**feed)["y"], rtol=0, atol=0)
    return {"row kernel": compile_graph(g)}, [feed] * 8, lambda f: rmsnorm_q8_1(f["x"], f["w"], EPS, DT), g


def case_grouped_norm(rows):
    """Flash-Next's grouped plus-one RMSNorm on its own (grouped_gemma_rmsnorm): one statistic per stream."""
    from freetoken.kernel.triton.hc import grouped_gemma_rmsnorm

    def formula(R, w):
        Rf = R.float()
        t = Rf * torch.rsqrt(Rf.square().mean(-1, keepdim=True) + EPS)
        return {"y": (t + t * w.float()).to(R.dtype)}

    g = trace(formula, sizes={"s": HC, "h": HIDDEN}, inputs={"R": TensorSpec(("m", "s", "h"), DT), "w": TensorSpec(("s", "h"), DT)})
    feed = {"R": rand(rows, HC * HIDDEN), "w": rand(HC * HIDDEN, scale=0.1)}
    return {"row kernel": compile_graph(g)}, [feed] * 8, lambda f: grouped_gemma_rmsnorm(f["R"], f["w"], EPS, HC), g


def against_hand(compiled, configs, hand, feed) -> str:
    """How the generated outputs differ from the hand path's on one input: steps apart for floats, codes for q8_1 blocks."""
    got = list(compiled(feed, configs).values())
    want = hand(feed)
    want = list(want) if isinstance(want, (tuple, list)) else [want]
    parts = []
    for w in want:
        g = next((g for g in got if g.dtype == w.dtype and g.numel() == w.numel()), None)
        if g is None:
            continue
        got = [t for t in got if t is not g]  # by identity: tensors compare elementwise
        if w.dtype == torch.uint8:
            worst, frac = reference.q8_code_delta(g.view(w.shape), w)
            parts.append(f"q8 {frac * w.numel():.0f}/{w.numel()} codes, max {worst}")
        elif w.dtype in (torch.float16, torch.bfloat16):
            r = verify.rounding_report(g.reshape(w.shape), w)
            parts.append(f"{r['differing']}/{r['elements']} differ, max {r['max_steps']} step(s)")
    return "; ".join(parts) or "not comparable"


def case_combine_norm(rows):
    """Flash-Next combine + grouped norm, hand-fused as hc_combine_norm."""
    from freetoken.kernel.triton.hc import hc_combine_norm

    def formula(R, y, s_prev, w_norm):
        inj = 2.0 * torch.sigmoid(s_prev.float() / HC)
        combined = (R.float() + y.float().unsqueeze(1) * inj.unsqueeze(-1)).half()
        t = combined.float() * torch.rsqrt(combined.float().square().mean(-1, keepdim=True) + EPS)
        return {"R_out": combined, "rn": (t + t * w_norm.float()).half()}

    g = trace(formula, sizes={"s": HC, "h": HIDDEN}, inputs={
        "R": TensorSpec(("m", "s", "h"), DT), "y": TensorSpec(("m", "h"), DT),
        "s_prev": TensorSpec(("m", "s"), DT), "w_norm": TensorSpec(("s", "h"), DT),
    })
    feed = {"R": rand(rows, HC * HIDDEN), "y": rand(rows, HIDDEN), "s_prev": rand(rows, HC), "w_norm": rand(HC * HIDDEN, scale=0.1)}
    hand = lambda f: hc_combine_norm(f["R"], f["y"], f["s_prev"], f["w_norm"], EPS, HC)
    return {"row kernel": compile_graph(g)}, [feed] * 8, hand, g


def case_gate_mix(rows):
    """Flash-Next gate mix (hc_gate_mix): a mean over the four streams, elementwise otherwise."""
    from freetoken.kernel.triton.hc import hc_gate_mix

    feed = {"gate": rand(rows, HC * HIDDEN), "rn": rand(rows, HC * HIDDEN)}


def case_swiglu_q8(rows, d=1024):
    """SwiGLU over uninterleaved halves, then the quantize for the down projection (silu_and_mul + quantize_q8_1)."""
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.activation import silu_and_mul

    def formula(gu):
        gate, up = gu.chunk(2, dim=-1)
        return {"y": (torch.nn.functional.silu(gate.float()) * up.float()).half()}

    g = trace(formula, sizes={"j": 2 * d}, inputs={"gu": TensorSpec(("m", "j"), DT)})
    y = g.outputs.pop("y")
    g.output_q8("xq", y)
    feed = {"gu": rand(rows, 2 * d)}
    return {"tiled": compile_graph(g)}, [feed] * 8, lambda f: ggml.quantize_q8_1(silu_and_mul(f["gu"])), g


def case_flash_act_q8(rows, width=640):
    """Flash-Next's shared-expert SwiGLU plus the down projection's quantize, at the model's width (glue.act_mul_q8_kernel)."""
    from freetoken.fusion import glue
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.activation import silu_and_mul

    kernel = glue.act_mul_q8_kernel("silu", width, DT)
    feed = {"gu": rand(rows, 2 * width, scale=3.0)}
    return {"tiled": kernel}, [feed] * 8, lambda f: ggml.quantize_q8_1(silu_and_mul(f["gu"])), kernel.plan.graph




def library_qsa_attend(rows, hq=24, kvh=2, d=256, page=64, topk=2051, context=32768):
    """Flash-Next's sparse attention kernel (hand-written) at the shape a decode step runs it: 24 query heads over 2 KV heads of
    256, 2,051 selected keys a row (a 2,048-token budget in blocks of 4), TurboQuant 4-bit pages. Selections are sorted runs of
    4 tokens, as the block expansion produces. Only its launch settings are searched."""
    from freetoken.kernel.triton.qsa import attend
    from freetoken.kernel.triton.turboquant import gaussian_centroids

    pages = context // page
    k = torch.randint(0, 256, (pages, page, kvh, d // 2), dtype=torch.uint8, device="cuda")
    v = torch.randint(0, 256, (pages, page, kvh, d // 2), dtype=torch.uint8, device="cuda")
    meta = dict(k_norms=torch.empty(pages * page, kvh, device="cuda").uniform_(0.2, 1.0).to(DT),
                v_scales=torch.empty(pages * page, kvh, device="cuda").uniform_(0.001, 0.02).to(DT),
                v_zeros=rand(pages * page, kvh, scale=0.1), centroids=gaussian_centroids(d)[0].cuda(),
                rotation=torch.linalg.qr(torch.randn(d, d, device="cuda"))[0])
    table = torch.arange(pages, dtype=torch.int32, device="cuda")[None, :]
    q = rand(rows, hq, d, scale=0.6)
    blocks = torch.stack([torch.randperm(context // 4, device="cuda")[: (topk + 3) // 4].sort().values for _ in range(rows)])
    indices = (blocks[:, :, None] * 4 + torch.arange(4, device="cuda")).reshape(rows, -1)[:, :topk].int().contiguous()
    request, out = torch.zeros(rows, dtype=torch.int32, device="cuda"), torch.empty_like(q)

    def run(params):
        return attend.qsa_sparse_paged_attention(q, k, v, indices, table, request, out, **meta,
                                                 tuning=tuple(params[name] for name in attend.ATTEND_PARAMS))

    # One warp is left out: it is 10x slower here (the tile no longer fits in registers), and on gfx1030 a sweep through those
    # settings ended in a GPU memory fault, which would take the whole search down with it.
    space = {"stages": [1, 2, 3], "splits": [1, 2, 4, 8, 16, 32, 64, 128], "warps": [2, 4, 8], "block_n": [16, 32, 64]}
    return attend.attend_tunable(), attend.attend_shape(q, k, indices, True), run, space, attend.attend_default(rows, hq, kvh)


LIBRARY = {"qsa_attend": library_qsa_attend}  # hand-written kernels whose launch settings are searched (fusion.library)
LIBRARY = {"qsa_attend": library_qsa_attend}  # hand-written kernels whose launch settings are searched (fusion.library)


def tune_library(name, rows, save, board) -> None:
    from freetoken.fusion import library

    tunable, shape, run, space, start = LIBRARY[name](rows)
    tunable, shape, run, space, start = LIBRARY[name](rows)
    print(f"{name} rows={rows} shape={'x'.join(str(s) for s in shape)}")
    want = run(start).clone()
    worst = {}

    def check(params):  # another tile or split count sums in another order: allow rounding, reject anything else
        got = run(params)
        report = verify.rounding_report(got, want)
        key = tuple(sorted(params.items()))
        worst[key] = report
        return bool((got.float() - want.float()).abs().max() <= 2e-3 * want.float().abs().max())

    params, us, start_us = library.search(tunable, shape, rows, run, space, start, save=save, check=check)
    report = worst.get(tuple(sorted(params.items())), {"differing": 0, "elements": 1, "max_steps": 0})
    diff = (f"{report['differing']} of {report['elements']} values differ from the built-in settings' result, "
            f"at most {report['max_steps']} step(s)")
    board.append((name, rows, start_us, us, " ".join(f"{k}={v}" for k, v in params.items()), 1, diff))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    board = []
    print("\ncase            rows  hand us  generated us  ratio  kernels  variant; against the hand path")
