"""Generated hyper-connection boundary kernels against the six unfused launches, timed by HIP-graph replay.

    python benchmarks/bench_fusion_hc.py --rows 1 4 [--sweep]

Each arm is captured into its own graph and replayed back to back; arms alternate per trial so clock drift hits both.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from fusion.test_fusion_hc import EPS, HC, HIDDEN, LOWRANK, PAD, _unfused, _weights  # noqa: E402

from freetoken.fusion.compile import KernelConfig  # noqa: E402
from freetoken.fusion.hc import DOWN_CONFIG, ROW_CONFIG, UP_CONFIG, UP_CONFIG_1ROW, boundary_kernels  # noqa: E402


def capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph


def time_us(graph, repeats):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        graph.replay()
    start.record()
    for _ in range(repeats):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / repeats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--repeats", type=int, default=300)
    ap.add_argument("--trials", type=int, default=9)
    ap.add_argument("--sweep", action="store_true", help="time a grid of tile configs for each generated kernel")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    gen = torch.Generator(device="cuda").manual_seed(0)
    # several boundaries' weights, so the weights stream from DRAM as they do across 94 boundaries a step
    copies = 24
    weights = [_weights(dtype, gen) for _ in range(copies)]
    split = boundary_kernels(HIDDEN, HC, LOWRANK, PAD, EPS, dtype, True, True, True)
    single = boundary_kernels(HIDDEN, HC, LOWRANK, PAD, EPS, dtype, True, True, False)
    print(torch.cuda.get_device_name(0), args.dtype)
    for rows in args.rows:
        R = torch.randn(rows, HC * HIDDEN, device="cuda", dtype=dtype, generator=gen)
        y = torch.randn(rows, HIDDEN, device="cuda", dtype=dtype, generator=gen)
        s_prev = torch.randn(rows, HC, device="cuda", dtype=dtype, generator=gen)

        def unfused():
            for wd, wu, wn in weights:
                _unfused(R, y, s_prev, wd, wu, wn, True, True)

        def fused(compiled, configs):
            def run():
                for wd, wu, wn in weights:
                    compiled({"R": R, "y": y, "s_prev": s_prev, "w_norm": wn, "w_down": wd, "w_up": wu}, configs)
            return run

        arms = {"unfused": capture(unfused),
                "fused 3 kernels": capture(fused(split, [ROW_CONFIG, DOWN_CONFIG, UP_CONFIG])),
                "fused 2 kernels": capture(fused(single, [DOWN_CONFIG, UP_CONFIG_1ROW]))}
        if args.sweep:
            rows_ = [KernelConfig(num_warps=w) for w in (1, 2, 4, 8)]
            downs = [KernelConfig(bn, bk, w) for bn, bk, w in itertools.product((1, 2, 4), (512, 1024, 2048), (2, 4, 8))]
            ups = [KernelConfig(bn, bk, w) for bn, bk, w in itertools.product((4, 8, 16), (32, 64, 128), (1, 2))]
            for r in rows_:
                arms[f"row {r.num_warps}"] = capture(fused(split, [r, DOWN_CONFIG, UP_CONFIG]))
            for d in downs:
                arms[f"down {d.block_n}/{d.block_k}/{d.num_warps}"] = capture(fused(split, [ROW_CONFIG, d, UP_CONFIG]))
            for u in ups:
                arms[f"up {u.block_n}/{u.block_k}/{u.num_warps}"] = capture(fused(split, [ROW_CONFIG, DOWN_CONFIG, u]))
        times = {k: [] for k in arms}
        for _ in range(args.trials):
            for k, gr in arms.items():
                times[k].append(time_us(gr, args.repeats) / copies)
        med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
        base = med["unfused"]
        for k, v in sorted(med.items(), key=lambda kv: kv[1])[: 12 if args.sweep else None]:
            print(f"rows={rows} {k:24s} {v:7.2f} us/boundary  {base / v:5.3f}x vs unfused")
        print(f"rows={rows} unfused {base:7.2f} us/boundary")


if __name__ == "__main__":
    main()
