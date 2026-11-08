"""DSV41 decode sparse attention at the model's shapes (64 heads, 512-wide TurboQuant latent), timed under CUDA-graph replay.

    python benchmarks/bench_dsv41_sparse_attn.py [--cmp 512] [--layers 40] [--check]

Each replay runs ``--layers`` calls on distinct pools so the KV rows are cold, as in a decode step. ``--check`` compares against a torch
reference on the dequantized pools.
"""

from __future__ import annotations

import argparse
import time

import torch

from freetoken.kernel.triton.dsv4.pack import pack_turboquant_rows, unpack_rows
from freetoken.kernel.triton.dsv41.sparse_attn import sparse_attn_packed
from freetoken.kernel.triton.turboquant import gaussian_centroids, hadamard_rotation
from freetoken.kvcache.dsv4.v41_row_format import TURBOQUANT_4BIT_NC


def build(args, device):
    d = args.d
    rotation = hadamard_rotation(d, device)
    centers, mids = gaussian_centroids(d)
    centroids, mids = centers.to(device).contiguous(), mids.to(device).contiguous()
    g = torch.Generator(device=device).manual_seed(0)
    layers = []
    for _ in range(args.layers):
        win = torch.zeros(args.win_slots, d // 2 + 2, dtype=torch.uint8, device=device)
        cmp = torch.zeros(args.cmp_rows, d // 2 + 2, dtype=torch.uint8, device=device)
        for pool, n in ((win, args.win_slots), (cmp, args.cmp_rows)):
            for lo in range(0, n, 4096):
                hi = min(n, lo + 4096)
                x = torch.randn(hi - lo, d, device=device, generator=g).half()
                pack_turboquant_rows(x, pool, torch.arange(lo, hi, device=device, dtype=torch.int32), rotation, mids)
        layers.append((win, cmp))
    idx = []
    for _ in range(args.layers):
        w = torch.randint(0, args.win_slots, (1, 1, args.window), device=device, generator=g, dtype=torch.int32)
        c = torch.randint(0, args.cmp_rows, (1, 1, args.cmp), device=device, generator=g, dtype=torch.int32)
        idx.append(torch.cat([w, c], dim=-1))
    q = torch.randn(args.layers, 1, 1, args.h, d, device=device, generator=g).half()
    sink = torch.randn(args.h, device=device, generator=g) * 0.5
    counts = torch.full((1, 1), args.cmp, dtype=torch.int32, device=device)
    return rotation, centroids, layers, idx, q, sink, counts


def run(args, fn, state, layers):
    rotation, centroids, pools, idx, q, sink, counts = state
    outs = []
    for i in range(layers):
        outs.append(fn(q[i], pools[i][0], pools[i][1], sink, idx[i], args.window, args.d**-0.5, counts, rotation, centroids))
    return outs


def default_fn(q, win, cmp, sink, idx, n_window, scale, counts, rotation, centroids):
    return sparse_attn_packed(q, win, TURBOQUANT_4BIT_NC, cmp, TURBOQUANT_4BIT_NC, sink, idx, n_window, scale, cmp_counts=counts,
                              turboquant_rotation=rotation, turboquant_centroids=centroids)


def reference(args, state, i):
    rotation, centroids, pools, idx, q, sink, counts = state
    win = unpack_rows(pools[i][0], TURBOQUANT_4BIT_NC, args.d, out_dtype=torch.float32, rotation=rotation, centroids=centroids)
    cmp = unpack_rows(pools[i][1], TURBOQUANT_4BIT_NC, args.d, out_dtype=torch.float32, rotation=rotation, centroids=centroids)
    ids = idx[i][0, 0].long()
    rows = torch.cat([win[ids[: args.window]], cmp[ids[args.window :]]])
    logits = (q[i][0, 0].float() @ rows.T) * args.d**-0.5
    mx = torch.maximum(logits.max(dim=-1).values, sink)
    p = torch.exp(logits - mx[:, None])
    return (p @ rows) / (p.sum(-1) + torch.exp(sink - mx))[:, None]


def main(fn=default_fn):
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=64)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--cmp", type=int, default=512)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--win-slots", type=int, default=2048)
    ap.add_argument("--cmp-rows", type=int, default=20000)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda")
    state = build(args, device)
    out = run(args, fn, state, args.layers)
    torch.cuda.synchronize()
    if args.check:
        worst = 0.0
        for i in (0, args.layers // 2, args.layers - 1):
            want = reference(args, state, i)
            got = out[i][0, 0].float()
            worst = max(worst, float((got - want).abs().max()))
        print(f"max abs error vs reference: {worst:.4f}")
    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            run(args, fn, state, args.layers)
            torch.cuda.synchronize()
        for e in sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)[:8]:
            print(f"{e.key[:70]:70s} calls={e.count:4d} total={e.self_device_time_total / 1e3:7.2f} ms avg={e.self_device_time_total / e.count:7.1f} us")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(args, fn, state, args.layers)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(args, fn, state, args.layers)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.iters):
        graph.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / args.iters * 1e3
    print(f"{args.layers} layers x (h={args.h}, d={args.d}, window={args.window}, cmp={args.cmp}): {ms:.2f} ms per step, {ms / args.layers * 1e3:.0f} us per layer")


if __name__ == "__main__":
    main()
