"""DeepSeek V4.1's mHC sublayer boundary + norm: the hand kernels against the generated graphs (``freetoken/fusion/mhc.py``).

    python benchmarks/fusion_dsv41_mhc.py [--rows 1] [--layers 8] [--no-tune]

Hand: stage 1, stage 2+3 (``kernel/triton/mhc.py``), RMSNorm, ``quantize_q8_1``: four launches. Generated: a row kernel (streams,
statistic, layer input, norm, q8 blocks), the gate GEMV, and the gate math: three. Both are timed as captured graphs over ``--layers``
distinct layers' weights, so the 2 MiB gate weights stream from memory as in a decode step. The generated kernels are tuned here
(each graph separately with ``tune.tune``, which also tries the boundary's gate GEMV split-K) unless ``--no-tune``; ``--save``
records the result so the model's selection (``tune.best``) uses it.
"""

from __future__ import annotations

import argparse

import torch

from freetoken.fusion import mhc, tune, verify
from freetoken.kernel import ggml
from freetoken.kernel.triton.mhc import mhc_fused_post_pre_single_pass_triton
from freetoken.kernel.triton.norm import rmsnorm

N, H, MIX = 4, 5120, 24
RMS_EPS, HC_EPS, POST_MULT, SINKHORN, NORM_EPS = 1e-6, 1e-6, 2.0, 20, 1e-20


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--save", action="store_true", help="record the tuning in fusion/tuned.json (tune.best then uses it)")
    ap.add_argument("--auto-select", action="store_true", help="evaluate automatic backend discovery against hand kernels")
    ap.add_argument("--prepare-only", action="store_true", help="reload automatic decisions without retuning")
    args = ap.parse_args()
    if args.prepare_only and not args.auto_select:
        ap.error("--prepare-only requires --auto-select")
    t, dev = args.rows, "cuda"
    torch.manual_seed(0)
    layers = []
    for _ in range(args.layers):
        layers.append(dict(R=torch.randn(t, N, H, device=dev), y=torch.randn(t, H, device=dev).half(),
                           post=torch.rand(t, N, 1, device=dev) * 2, comb=torch.softmax(torch.randn(t, N, N, device=dev), -1),
                           pre_in=torch.rand(t, N, device=dev), fn=torch.randn(MIX, N * H, device=dev) * 0.02,
                           scale=torch.rand(3, device=dev) + 0.5, base=torch.randn(MIX, device=dev) * 0.1,
                           w=(torch.rand(H, device=dev) + 0.5).half()))

    def hand(i):
        res, post, comb, pre, li = mhc_fused_post_pre_single_pass_triton(i["y"], i["R"], i["post"], i["comb"], i["pre_in"], i["fn"],
                                                                         i["scale"], i["base"], RMS_EPS, HC_EPS, POST_MULT, SINKHORN)
        x = rmsnorm(li, i["w"], NORM_EPS, out=torch.empty(t, H, dtype=torch.float16, device=dev))
        return res, post, comb, pre, x, ggml.quantize_q8_1(x)

    bk = mhc.boundary_kernel(H, N, RMS_EPS, NORM_EPS, True, torch.float16, torch.float32, torch.float16, True)
    gk = mhc.gates_kernel(N, HC_EPS, POST_MULT, SINKHORN)
    bfeeds = [{"R": i["R"].view(t, N * H), "fn": i["fn"], "pre_in": i["pre_in"], "w": i["w"], "comb": i["comb"].view(t, N * N),
               "post": i["post"].view(t, N), "y": i["y"]} for i in layers]
    configs, kernels = None, (bk, gk)
    if not (args.no_tune or args.auto_select):  # separate boundary and gates comparison
        variants = {"boundary": bk}
        name, bcfg, bus = tune.tune(variants, bfeeds, t, save=args.save, log=None)
        bk = variants[name]
        mixes = [bk(f, bcfg)["mix"].clone() for f in bfeeds]
        gfeeds = [mhc.gate_feed(m, i["scale"], i["base"], N) for m, i in zip(mixes, layers)]
        gname, gcfg, gus = tune.tune({"gates": gk}, gfeeds, t, save=args.save, log=None)
        configs, kernels = (bcfg, gcfg), (bk, gk)
        print(f"tuned: {name} {bus:.1f} us {[(c.block_n, c.block_k, c.num_warps, c.block_m) for c in bcfg]}, "
              f"gates {gus:.1f} us {[(c.block_n, c.block_k, c.num_warps, c.block_m) for c in gcfg]}")

    def generated(i):
        return mhc.boundary(i["y"], i["R"], i["post"], i["comb"], i["pre_in"], i["fn"], i["scale"], i["base"], i["w"], rms_eps=RMS_EPS,
                            hc_eps=HC_EPS, post_mult=POST_MULT, sinkhorn=SINKHORN, norm_eps=NORM_EPS, quantize=True, configs=configs,
                            kernels=kernels)

    want, got = hand(layers[0]), generated(layers[0])
    names = ("residual", "post", "comb", "pre", "norm")
    for name, g, w in zip(names, got, want):
        if w.dtype == torch.float16:
            r = verify.rounding_report(g.reshape(w.shape), w)
            print(f"  {name}: {r['differing']} of {r['elements']} differ, at most {r['max_steps']} step(s)")
        else:
            print(f"  {name}: max difference {float((g.reshape(w.shape).float() - w.float()).abs().max()):.2e}")
    hand_us = tune.time_us(lambda: [hand(i) for i in layers]) / len(layers)
    gen_us = tune.time_us(lambda: [generated(i) for i in layers]) / len(layers)
    print(f"{torch.cuda.get_device_name(0)} rows={t}: hand {hand_us:.1f} us, generated {gen_us:.1f} us ({hand_us / gen_us:.2f}x) per boundary")
    # the boundary and its gates as one graph: split-K's finish kernel runs the gate math (mhc.build_fused_graph)
    from freetoken.fusion.compile import compile_graph

    fused = mhc.build_fused_graph(hidden=H, n=N, rms_eps=RMS_EPS, norm_eps=NORM_EPS, has_post=True, x_dtype="f16", residual_dtype="f32",
                                  norm_dtype="f16", quantize=True, hc_eps=HC_EPS, post_mult=POST_MULT, sinkhorn=SINKHORN)
    ffeeds = [dict(f, base=i["base"], **{f"scale{k}": i["scale"][k:k + 1] for k in range(3)}) for f, i in zip(bfeeds, layers)]
    if args.auto_select:
        from freetoken.fusion import PreparedRegion, reference

        by_weight = {feed["fn"].data_ptr(): i for feed, i in zip(ffeeds, layers)}

        def fallback(feed):
            values = hand(by_weight[feed["fn"].data_ptr()])
            return {name: value.reshape(t, -1) for name, value in
                    zip(("R_out", "post_out", "comb_out", "pre_out", "x", "xq"), values)}

        region = PreparedRegion(fused, backends=("triton",), margin=0.0)
        if args.prepare_only:
            region.prepare(ffeeds[0]["R"].device, examples=ffeeds)
        else:
            region.autotune({t: ffeeds}, fallback, log=lambda s: print(s, flush=True))
        selected = region.choice(ffeeds[0])
        print(region.report)
        if selected is not None:
            for feed in ffeeds:
                reference.check(fused, region(feed), feed, atol=2e-3, rtol=2e-3)
            print(f"selected {selected[0].key}, split-K={selected[0].split_k}")
        return
    for splits in (2, 4, 8, 16):
        c = compile_graph(fused, True, split_k=splits)
        cfgs, us = (tune.tune_variant(c, ffeeds, log=None) if not args.no_tune else (None, tune.time_us(lambda: [c(f) for f in ffeeds]) / len(ffeeds)))
        got = c(ffeeds[0], cfgs)
        err = max(float((got[k].reshape(w.shape) - w).abs().max()) for k, w in (("pre_out", want[3]), ("comb_out", want[2].reshape(t, -1)),
                                                                                    ("post_out", want[1].reshape(t, N))))
        print(f"  one graph, split-K {splits}: {us:.1f} us ({hand_us / us:.2f}x), {len(c.built)} kernels, gates within {err:.1e} of the hand path")


if __name__ == "__main__":
    main()
