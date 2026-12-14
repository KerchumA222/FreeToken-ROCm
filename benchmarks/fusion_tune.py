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
NORM_DT = torch.float16
HIDDEN, HC, LOWRANK, PAD, EPS = 2560, 4, 320, 12, 1e-6
# per-model sizes (--geometry): a generated kernel's tuning is keyed by its exact shape, so each model is tuned at its own
GEOMETRIES = {"flash-next": dict(hidden=2560, lowrank=320, routes=10, gdn=(16, 3, 128), shared=640, hq=24),
              "qwen4": dict(hidden=2048, lowrank=256, routes=8, gdn=(16, 2, 128), shared=512, hq=16)}
G = dict(GEOMETRIES["flash-next"])


def rand(*shape, dtype=None, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype or DT)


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


def case_hc_tail(rows, inject=True, routes=None):
    """A boundary after a MoE block, with the block's output still in pieces: the routing-weighted sum of the routed experts and the
    gated shared expert are summed in the boundary's own kernel (hand: ggml.moe_weighted_sum, shared_gate_mul_add, then the boundary)."""
    from freetoken.fusion.hc import boundary_kernels
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.hc import grouped_gemma_rmsnorm, hc_combine, hc_gate_mix, hc_silu
    from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add
    from freetoken.kernel.triton.small_gemv import dense_linear

    routes = routes or G["routes"]
    pad = PAD if inject else 0
    args = (HIDDEN, HC, LOWRANK, pad, EPS, DT, True, inject)
    variants = {"row kernel first": boundary_kernels(*args, True, None, False, routes),
                "statistics in the GEMV": boundary_kernels(*args, False, None, False, routes)}
    R, s = rand(rows, HC * HIDDEN), rand(rows, HC)
    pieces = {"routes": rand(rows, routes * HIDDEN), "weights": torch.rand(rows, routes, device="cuda") / routes * 2,
              "shared": rand(rows, HIDDEN), "gate": torch.rand(rows, device="cuda")}
    feeds = []
    for _ in range(16):
        w_down = rand(LOWRANK + (HC + PAD if inject else 0), HC * HIDDEN, scale=0.02)
        w_down[LOWRANK + HC:] = 0
        feeds.append({"R": R, "s_prev": s, "w_norm": rand(HC * HIDDEN, scale=0.1), "w_down": w_down,
                      "w_up": rand(HC * HIDDEN, LOWRANK, scale=0.05)} | pieces)

    def hand(f):
        y = shared_gate_mul_add(ggml.moe_weighted_sum(f["routes"].view(rows, routes, HIDDEN), f["weights"]), f["shared"], f["gate"])
        R2 = hc_combine(f["R"], y, f["s_prev"], HC)
        rn = grouped_gemma_rmsnorm(R2, f["w_norm"], EPS, HC)
        gate = dense_linear(hc_silu(dense_linear(rn, f["w_down"])[:, :LOWRANK], HC), f["w_up"])
        return hc_gate_mix(rn, gate, HC)

    return variants, feeds, hand


def case_gdn_tail(rows):
    kh, ratio, v = G["gdn"]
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
        return {"y": (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * w.float()).to(w.dtype)}

    g = trace(formula, sizes={"h": h}, inputs={"x": TensorSpec(("m", "h"), torch.float32), "w": TensorSpec(("h",), DT)})
    g.output_q8("xq", g.outputs["y"])
    feed = {"x": rand(rows, h, dtype=torch.float32, scale=2.0), "w": rand(h, scale=0.1) + 1}
    torch.testing.assert_close(reference.evaluate(g, feed)["y"], formula(**feed)["y"], rtol=0, atol=0)
    return {"row kernel": compile_graph(g)}, [feed] * 8, lambda f: rmsnorm_q8_1(f["x"], f["w"], EPS, DT), g


def case_dsv41_norm_q8(rows, width=5120, eps=1e-20):
    """DeepSeek V4.1's sublayer norm as the model builds it (``glue.norm_outputs_kernel``, ``FT_DSV41_GENERATED_NORM=1``): the
    fp32 mHC mix in, the fp16 norm and its q8_1 blocks out. The hand path is the RMSNorm kernel, then the shared quantize the next
    Q5_K GEMVs read."""
    from freetoken.fusion import glue
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.norm import rmsnorm

    kernel = glue.norm_outputs_kernel(width, eps, torch.float32, torch.float16, rows == 1)
    feeds = [{"x": rand(rows, width, dtype=torch.float32, scale=2.0), "w": rand(width, dtype=torch.float16, scale=0.1) + 1}
             for _ in range(8)]

    def hand(f):
        y = rmsnorm(f["x"], f["w"], eps, out=torch.empty(f["x"].shape, dtype=torch.float16, device="cuda"))
        return (y, ggml.quantize_q8_1(y)) if rows == 1 else (y,)

    return {"row kernel": kernel}, feeds, hand, kernel.plan.graph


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
    """Flash-Next combine + grouped norm, hand-fused as hc_combine_norm; the kernel the model runs past decode sizes."""
    from freetoken.fusion.hc import combine_norm_kernel
    from freetoken.kernel.triton.hc import hc_combine_norm

    kernel = combine_norm_kernel(HIDDEN, HC, EPS, DT, DT)
    feed = {"R": rand(rows, HC * HIDDEN), "y": rand(rows, HIDDEN), "s_prev": rand(rows, HC), "w_norm": rand(HC * HIDDEN, scale=0.1)}
    hand = lambda f: hc_combine_norm(f["R"], f["y"], f["s_prev"], f["w_norm"], EPS, HC)
    return {"row kernel": kernel}, [feed] * 8, hand


def case_gate_mix(rows):
    """Flash-Next gate mix (hc_gate_mix): a mean over the four streams, elementwise otherwise."""
    from freetoken.fusion.hc import gate_mix_kernel
    from freetoken.kernel.triton.hc import hc_gate_mix

    feed = {"gate": rand(rows, HC * HIDDEN), "rn": rand(rows, HC * HIDDEN)}
    return {"tiled": gate_mix_kernel(HIDDEN, HC, DT)}, [feed] * 8, lambda f: hc_gate_mix(f["rn"], f["gate"], HC)


def case_swiglu_q8(rows, d=1024):
    """SwiGLU over uninterleaved halves, then the quantize for the down projection (silu_and_mul + quantize_q8_1)."""
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.activation import silu_and_mul

    def formula(gu):
        gate, up = gu.chunk(2, dim=-1)
        return {"y": (torch.nn.functional.silu(gate.float()) * up.float()).to(gu.dtype)}

    g = trace(formula, sizes={"j": 2 * d}, inputs={"gu": TensorSpec(("m", "j"), DT)})
    y = g.outputs.pop("y")
    g.output_q8("xq", y)
    feed = {"gu": rand(rows, 2 * d)}
    return {"tiled": compile_graph(g)}, [feed] * 8, lambda f: ggml.quantize_q8_1(silu_and_mul(f["gu"])), g


def case_flash_act_q8(rows, width=None):
    """Flash-Next's shared-expert SwiGLU plus the down projection's quantize, at the model's width (glue.act_mul_q8_kernel)."""
    from freetoken.fusion import glue
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.activation import silu_and_mul

    width = width or G["shared"]
    kernel = glue.act_mul_q8_kernel("silu", width, DT)
    feed = {"gu": rand(rows, 2 * width, scale=3.0)}
    return {"tiled": kernel}, [feed] * 8, lambda f: ggml.quantize_q8_1(silu_and_mul(f["gu"])), kernel.plan.graph


def case_qk_norm_rope(rows, hq=16, hk=8):
    """Qwen3 per-head q/k RMSNorm and NeoX rotary, traced from the Transformers reference (tests/fusion/test_fusion_rope.py);
    the hand path is FreeToken's RMSNorm.forward_inplace twice and RotaryEmbedding.forward."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from fusion.test_fusion_rope import D, EPS, case, graph_for

    from freetoken.layers import RMSNorm
    from freetoken.layers.rotary import RotaryEmbedding

    module, feed, _ = case(rows, hq, hk, DT, "cuda")
    g = graph_for(module, hq, hk, DT)
    q_norm, k_norm = RMSNorm(D, EPS), RMSNorm(D, EPS)
    q_norm.weight, k_norm.weight = feed["q_norm_weight"], feed["k_norm_weight"]
    rope = RotaryEmbedding(D, D, feed["cos_sin"], is_neox=True)
    q, k = feed["q"].clone(), feed["k"].clone()

    def hand(f):  # in place, as the model runs it; repeated calls only change the values
        q_norm.forward_inplace(q.view(rows, hq, D))
        k_norm.forward_inplace(k.view(rows, hk, D))
        return rope.forward(f["positions"], q, k)

    return {"row kernel": compile_graph(g)}, [feed] * 8, hand, g


def case_hc_q8_0(rows, combine=True, inject=True, tail=False):
    """The hyper-connection boundary over Q8_0 weights, as the MTP draft head ships them; the hand path is what that head runs:
    combine, norm, ggml mul_mat (quantize + mul_mat_vec_q) for down, SiLU, ggml mul_mat for up, gate mix. The head has all three
    boundary kinds (``hc_q8_0``, ``hc_q8_0_mix`` without the combine, ``hc_q8_0_head`` without combine or injection)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from fusion.test_fusion_q8_0 import pack_q8_0

    from freetoken.fusion.hc import boundary_kernels
    from freetoken.kernel import ggml
    from freetoken.kernel.triton.hc import grouped_gemma_rmsnorm, hc_combine, hc_gate_mix, hc_silu

    from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add

    pad = PAD if inject else 0
    routes = G["routes"] if tail else 0
    variants = {"row kernel first": boundary_kernels(HIDDEN, HC, LOWRANK, pad, EPS, DT, combine, inject, True, "q8_0", False, routes),
                "statistics in the GEMV": boundary_kernels(HIDDEN, HC, LOWRANK, pad, EPS, DT, combine, inject, False, "q8_0", False,
                                                           routes)}
    R, y, s = rand(rows, HC * HIDDEN), rand(rows, HIDDEN), rand(rows, HC)
    pieces = ({"routes": rand(rows, routes * HIDDEN), "weights": torch.rand(rows, routes, device="cuda") / routes * 2,
               "shared": rand(rows, HIDDEN), "gate": torch.rand(rows, device="cuda"), "s_prev": s} if tail else
              {"y": y, "s_prev": s} if combine else {})
    feeds = []
    for _ in range(16):
        w_down = torch.randn(LOWRANK + (HC + PAD if inject else 0), HC * HIDDEN, device="cuda") * 0.02
        w_down[LOWRANK + HC:] = 0
        feeds.append({"R": R, "w_norm": rand(HC * HIDDEN, scale=0.1), "w_down": pack_q8_0(w_down),
                      "w_up": pack_q8_0(torch.randn(HC * HIDDEN, LOWRANK, device="cuda") * 0.05)} | pieces)

    def hand(f):
        if tail:
            f = f | {"y": shared_gate_mul_add(ggml.moe_weighted_sum(f["routes"].view(rows, routes, HIDDEN), f["weights"]), f["shared"],
                                              f["gate"])}
        R2 = hc_combine(f["R"], f["y"], f["s_prev"], HC) if combine else f["R"]
        rn = grouped_gemma_rmsnorm(R2, f["w_norm"], EPS, HC)
        down = ggml.mul_mat(f["w_down"], 8, rn)
        gate = ggml.mul_mat(f["w_up"], 8, hc_silu(down[:, :LOWRANK].contiguous(), HC))
        return hc_gate_mix(rn, gate, HC)

    return variants, feeds, hand


def _tests_path():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))


def case_mtp_prologue(rows):
    """Qwen3.8 MTP head before eh_proj: hnorm, enorm, expand, cat and eh_proj's quantize (library: 4 launches + quantize)."""
    _tests_path()
    from fusion.test_fusion_glue import _mtp_case

    from freetoken.fusion import glue
    from freetoken.kernel import ggml
    from freetoken.models.qwen4_exp.hc import GroupedPlusOneRMSNorm

    kernel = glue.mtp_prologue_kernel(4, HIDDEN, 1e-6, 1e-6, DT, NORM_DT)
    feed, _ = _mtp_case(rows, "cuda", hidden=HIDDEN, weight_dtype=NORM_DT)
    hnorm, enorm = GroupedPlusOneRMSNorm(4 * HIDDEN, 1e-6, 4), GroupedPlusOneRMSNorm(HIDDEN, 1e-6, 1)
    hnorm.weight, enorm.weight = feed["w_h"], feed["w_e"]

    def hand(f):
        h = hnorm.forward(f["R"]).view(rows, 4, HIDDEN)
        e = enorm.forward(f["e"]).unsqueeze(1).expand(-1, 4, -1)
        return ggml.quantize_q8_1(torch.cat([e, h], dim=-1).view(rows * 4, -1))

    return {"row kernel": kernel}, [feed] * 8, hand, kernel.plan.graph


def case_flash_qk_prep(rows, hq=None):
    """Qwen3.8 attention before QSA: q out of its [q | gate] pairs, k, plus-one norms and partial rotary (library: 2 copies,
    2 norms and the rope kernel). 24 query heads, 2 key heads and int32 positions, as the Flash-Next model calls it: any other
    shape is a different kernel and its tuning would never be looked up."""
    _tests_path()
    from fusion.test_fusion_glue import _flash_qk

    hq = hq or G["hq"]
    from freetoken.fusion import glue
    from freetoken.layers.norm import GemmaPlusOneRMSNorm
    from freetoken.layers.rotary import RotaryEmbedding

    qg, k, wq, wk, cache, pos = _flash_qk(rows, "cuda", hq=hq, weight_dtype=NORM_DT)
    pos = pos.int()
    kernel = glue.qk_norm_rope_kernel(hq, 2, 256, 64, cache.shape[0], 1e-6, DT, NORM_DT, True, True, pos.dtype)
    feed = {"q": qg.flatten(1), "k": k.flatten(1), "cos_sin": cache, "positions": pos, "q_norm_weight": wq, "k_norm_weight": wk}
    qn, kn = GemmaPlusOneRMSNorm(256, 1e-6), GemmaPlusOneRMSNorm(256, 1e-6)
    qn.weight, kn.weight = wq, wk
    rope = RotaryEmbedding(256, 64, cache, is_neox=True)

    def hand(f):
        q = qg[..., :256].contiguous()
        k2 = k.contiguous()
        qn.forward_inplace(q)
        kn.forward_inplace(k2)
        return rope.forward(pos, q.view(rows, -1), k2.view(rows, -1))

    return {"row kernel": kernel}, [feed] * 8, hand, kernel.plan.graph


CASES = {"hc": case_hc,  # a layer boundary; then the mix after PLE, the top-level mixer after the last combine, the MTP head's mixer
         "hc_mix": lambda rows: case_hc(rows, False, True), "hc_top": lambda rows: case_hc(rows, True, False),
         "hc_head": lambda rows: case_hc(rows, False, False), "hc_tail": case_hc_tail,
         "hc_tail_top": lambda rows: case_hc_tail(rows, False), "gdn_tail": case_gdn_tail, "rmsnorm_q8": case_rmsnorm_q8, "combine_norm": case_combine_norm,
         "gate_mix": case_gate_mix, "swiglu_q8": case_swiglu_q8, "grouped_norm": case_grouped_norm,
         "qk_norm_rope": case_qk_norm_rope, "hc_q8_0": case_hc_q8_0,
         "hc_q8_0_mix": lambda rows: case_hc_q8_0(rows, False, True), "hc_q8_0_head": lambda rows: case_hc_q8_0(rows, False, False),
         "hc_q8_0_top": lambda rows: case_hc_q8_0(rows, True, False), "hc_q8_0_tail": lambda rows: case_hc_q8_0(rows, True, True, True),
         "hc_q8_0_tail_top": lambda rows: case_hc_q8_0(rows, True, False, True), "mtp_prologue": case_mtp_prologue,
         "flash_qk_prep": case_flash_qk_prep, "dsv41_norm_q8": case_dsv41_norm_q8, "flash_act_q8": case_flash_act_q8, "qk_norm_rope_32x8": lambda rows: case_qk_norm_rope(rows, 32, 8)}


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


def library_dsv41_attend(rows, h=64, d=512, window=128, cmp=512, layers=8, model_format=False):
    """DeepSeek V4.1's decode sparse attention at the model's shape: 64 heads over a 512-wide TurboQuant latent, 128 window rows
    and 512 compressed rows a query. One launch per layer on its own pools, so the rows are cold as in a decode step. The
    rotations around it are held at their built-in settings (``dsv41_rotate`` tunes those). ``model_format``: the model's own
    rows instead (fp8 window, fp4 compressed; ``--kv-cache-dtype model``)."""
    from freetoken.kernel.triton.dsv41 import sparse_attn as sa
    from freetoken.kernel.triton.dsv4.pack import pack_rows, pack_turboquant_rows
    from freetoken.kernel.triton.turboquant import gaussian_centroids, hadamard_rotation
    from freetoken.kvcache.dsv4.row_format import FP4_E4M3_B16, FP8_E8M0_B32, TURBOQUANT_4BIT_NC

    assert rows == 1, "the split decode kernel serves one query row"
    fmts = (FP8_E8M0_B32, FP4_E4M3_B16) if model_format else (TURBOQUANT_4BIT_NC, TURBOQUANT_4BIT_NC)
    rotation = hadamard_rotation(d, torch.device("cuda"))
    centers, mids = gaussian_centroids(d)
    centers, mids = centers.cuda().contiguous(), mids.cuda().contiguous()
    pools, idx = [], []
    for _ in range(layers):
        pair = []
        for n, fmt in zip((2048, 20000), fmts):
            pool = torch.zeros(n, fmt.row_bytes(d), dtype=torch.uint8, device="cuda")
            for lo in range(0, n, 4096):
                hi = min(n, lo + 4096)
                ids = torch.arange(lo, hi, device="cuda", dtype=torch.int32)
                if model_format:
                    pack_rows(rand(hi - lo, d, dtype=torch.float16), fmt, pool, ids)
                else:
                    pack_turboquant_rows(rand(hi - lo, d, dtype=torch.float16), pool, ids, rotation, mids)
            pair.append(pool)
        pools.append(pair)
        idx.append(torch.cat([torch.randint(0, 2048, (1, 1, window), device="cuda", dtype=torch.int32),
                              torch.randint(0, 20000, (1, 1, cmp), device="cuda", dtype=torch.int32)], dim=-1))
    q = rand(layers, 1, 1, h, d, dtype=torch.float16)
    sink = torch.randn(h, device="cuda") * 0.5
    counts = torch.full((1, 1), cmp, dtype=torch.int32, device="cuda")

    def run(params):
        with _rotations_at_default(sa):
            return torch.stack([sa.sparse_attn_packed(q[i], pools[i][0], fmts[0], pools[i][1], fmts[1], sink, idx[i], window, d ** -0.5,
                                                      cmp_counts=counts, turboquant_rotation=None if model_format else rotation,
                                                      turboquant_centroids=None if model_format else centers, tuning=params)
                                for i in range(layers)])

    start = sa.attend_default(sa.split_count(1, 1, h, window + cmp, q.device))
    space = {"stages": [1, 2, 3], "splits": [2, 4, 8, 16, 32], "warps": [2, 4, 8], "block_t": [16, 32], "block_h": [16, 32]}
    return sa.attend_tunable(), sa.attend_shape(q[0], window + cmp, window, *fmts), run, space, start, layers


class _rotations_at_default:
    """While tuning the attention kernel, its two rotations use their built-in settings whatever the table says."""

    def __init__(self, module):
        self.module = module

    def __enter__(self):
        self.saved, self.module._TUNED = self.module._TUNED, False

    def __exit__(self, *exc):
        self.module._TUNED = self.saved


def library_dsv41_rotate(rows, d=512, transpose=True, layers=8):
    """The TurboQuant rotation before (``transpose``) and after DeepSeek's decode attention: ``rows`` head vectors of 512 times
    a 512 x 512 fp32 rotation, written back in fp16."""
    from freetoken.kernel.triton.dsv41 import sparse_attn as sa
    from freetoken.kernel.triton.turboquant import hadamard_rotation

    rotation = hadamard_rotation(d, torch.device("cuda"))
    x = rand(layers, rows, d, dtype=torch.float16)

    def run(params):
        return torch.stack([sa.rotate_rows(x[i], rotation, transpose=transpose, tuning=params) for i in range(layers)])

    space = {"stages": [None, 1, 2, 3], "block_k": [16, 32, 64, 128], "block_n": [16, 32, 64], "warps": [1, 2, 4, 8]}
    return sa.rotate_tunable(), sa.rotate_shape(x[0], transpose), run, space, dict(sa.ROTATE_DEFAULT), layers


def library_small_gemv(rows, n=4096, k=2560, dtype="float16", copies=8):
    """A dense ``x @ w.T`` at decode rows: the small-row Triton GEMV's tiles, or the torch library (``backend``), per shape. Eight
    weight copies so they stream from memory."""
    from freetoken.kernel.triton import small_gemv as sg

    dt = getattr(torch, dtype)
    ws = [torch.randn(n, k, device="cuda").mul_(0.02).to(dt) for _ in range(copies)]
    x = torch.randn(rows, k, device="cuda").to(dt)

    def run(params):
        return torch.stack([sg.dense_linear(x, w, tuning=params) for w in ws])

    space = {"backend": ["small", "library"], "block_k": [256, 512, 1024, 2048], "block_n": [1, 2, 4, 8], "warps": [1, 2, 4, 8]}
    return sg.gemv_tunable(), sg.gemv_shape(ws[0]), run, space, sg.gemv_default(rows, n, k), copies


# A miss recorded by a run (FT_FUSION_MISSES) names a kernel and its shape; these rebuild the case from the shape.
FROM_SHAPE = {
    "small_gemv": lambda rows, s: library_small_gemv(rows, int(s[0]), int(s[1]), s[2]),
    "qsa_attend": lambda rows, s: library_qsa_attend(rows, hq=int(s[0]), kvh=int(s[1]), d=int(s[2]), topk=int(s[3])),
    "dsv41_attend": lambda rows, s: library_dsv41_attend(rows, h=int(s[0]), d=int(s[1]), window=int(s[3]), cmp=int(s[2]) - int(s[3])),
}


# hand-written kernels whose launch settings are searched (fusion.library); DeepSeek's take their own row counts (--rows 1 and 64)
LIBRARY = {"qsa_attend": library_qsa_attend, "small_gemv": library_small_gemv, "dsv41_attend": library_dsv41_attend, "dsv41_rotate": library_dsv41_rotate,
           "dsv41_unrotate": lambda rows: library_dsv41_rotate(rows, transpose=False)}
# DeepSeek's attention is keyed by its candidate width in powers of two (it grows with the context): one case per bucket, 128 window
# rows plus compressed ones
LIBRARY.update({f"dsv41_attend_{w}": (lambda rows, w=w: library_dsv41_attend(rows, cmp=w - 128)) for w in (128, 256, 512, 1024)})
LIBRARY.update({f"dsv41_attend_model_{w}": (lambda rows, w=w: library_dsv41_attend(rows, cmp=w - 128, model_format=True))
               for w in (128, 256, 512, 1024)})


def tune_library(name, rows, save, board, build=None) -> None:
    from freetoken.fusion import library

    tunable, shape, run, space, start, *rest = (build or LIBRARY[name])(rows)
    calls = rest[0] if rest else 1  # launches per run(): the times below are per launch
    print(f"{name} rows={rows} shape={'x'.join(str(s) for s in shape)}")
    want = run(start).clone()
    worst = {}

    def check(params):  # another tile or split count sums in another order: allow rounding, reject anything else
        got = run(params)
        report = verify.rounding_report(got, want)
        key = tuple(sorted(params.items()))
        worst[key] = report
        return bool((got.float() - want.float()).abs().max() <= 2e-3 * want.float().abs().max())

    params, us, start_us = library.search(tunable, shape, rows, run, space, start, save=save, check=check, calls=calls)
    report = worst.get(tuple(sorted(params.items())), {"differing": 0, "elements": 1, "max_steps": 0})
    diff = (f"{report['differing']} of {report['elements']} values differ from the built-in settings' result, "
            f"at most {report['max_steps']} step(s)")
    board.append((name, rows, start_us, us, " ".join(f"{k}={v}" for k, v in params.items()), 1, diff))


def main() -> None:
    global DT, NORM_DT, HIDDEN, LOWRANK, PAD
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES) + ["qsa_attend"])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--misses", help="tune what a run recorded with FT_FUSION_MISSES=path (hand-written kernels by shape) instead")
    ap.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    ap.add_argument("--norm-weight-dtype", choices=("activation", "float32"), default="activation")
    ap.add_argument("--geometry", choices=tuple(GEOMETRIES), default="flash-next", help="the model whose sizes the cases take")
    args = ap.parse_args()
    G.update(GEOMETRIES[args.geometry])
    HIDDEN, LOWRANK = G["hidden"], G["lowrank"]
    PAD = (-(LOWRANK + HC)) % 16
    DT = getattr(torch, args.dtype)
    NORM_DT = DT if args.norm_weight_dtype == "activation" else torch.float32
    if NORM_DT != DT and any(name not in ("mtp_prologue", "flash_qk_prep") for name in args.cases):
        raise ValueError("--norm-weight-dtype currently applies to MTP and Flash-QK cases")
    torch.manual_seed(0)
    if DT != torch.float16 and any(name in ("mtp_prologue", "flash_qk_prep") for name in args.cases):
        raise ValueError("MTP and Flash-QK fixtures currently require float16; select other cases for bf16")
    print(torch.cuda.get_device_name(0), tune.device_arch(), DT, "norm weights", NORM_DT)
    board = []
    if args.misses:
        import json

        seen = set()
        for line in open(args.misses):
            miss = json.loads(line)
            key = (miss["kernel"], tuple(miss["shape"]), miss["rows"])
            if miss["arch"] != tune.device_arch() or key in seen:
                continue
            seen.add(key)
            if miss["kernel"] not in FROM_SHAPE:
                print(f"no case builds {miss['kernel']} from its shape; skipped {key}")
                continue
            tune_library(miss["kernel"], miss["rows"], not args.no_save, board,
                         build=lambda rows, m=miss: FROM_SHAPE[m["kernel"]](rows, m["shape"]))
        args.cases = []
    for name in args.cases:
        for rows in args.rows:
            if name in LIBRARY:
                tune_library(name, rows, not args.no_save, board)
                continue
            variants, feeds, hand, *rest = CASES[name](rows)
            print(f"{name} rows={rows}")
            for compiled in variants.values():  # correctness first: the torch reference of the same graph
                reference.check(rest[0] if rest else compiled.plan.graph, compiled(feeds[0]), feeds[0])
            best, configs, us = tune.tune(variants, feeds, rows, save=not args.no_save)
            hand_us = tune.time_us(lambda: [hand(f) for f in feeds]) / len(feeds)
            if not args.no_save:  # lets tune.select keep the library path at row counts where it wins
                tune.record_library(list(variants.values()), rows, hand_us)
            diff = against_hand(variants[best], configs, hand, feeds[0])
            board.append((name, rows, hand_us, us, best, len(variants[best].built), diff))
    print("\ncase            rows  hand us  generated us  ratio  kernels  variant; against the hand path"
          "\n(for a hand-written kernel: built-in settings us, tuned us, the settings)")
    for name, rows, hand_us, us, best, n, diff in board:
        print(f"{name:15s} {rows:4d}  {hand_us:7.2f}  {us:12.2f}  {hand_us / us:5.2f}x  {n:7d}  {best}; {diff}")


if __name__ == "__main__":
    main()
