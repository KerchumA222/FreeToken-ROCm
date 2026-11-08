"""The DeepSeek V4.1 FFN prologue (mHC boundary, norm, router GEMV, expert selection) as separate launches and as one barrier kernel.

    python benchmarks/barrier_fusion_segment.py [--programs N] [--iters 100]
"""

from __future__ import annotations

import argparse

import torch

from freetoken.kernel.triton import barrier_fusion
from freetoken.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32
from freetoken.kernel.triton.dsv4.router import router_select
from freetoken.kernel.triton.mhc import mhc_fused_post_pre_single_pass_triton
from freetoken.kernel.triton.norm import rmsnorm

T, N, H, E, TOPK = 1, 4, 5120, 384, 6
MIX = (2 + N) * N


def make_inputs(seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dtype)

    return dict(
        y=rnd(T, H, dtype=torch.float16), residual=rnd(T, N, H), post=rnd(T, N, 1).sigmoid() * 2, comb=rnd(T, N, N).softmax(-1),
        pre=rnd(T, N).sigmoid(), fn=rnd(MIX, N * H, scale=0.02), scale=rnd(3, scale=0.1).abs() + 0.05, base=rnd(MIX, scale=0.1),
        norm_w=(rnd(H) * 0.1 + 1).half(), gate_w=rnd(E, H, dtype=torch.bfloat16, scale=0.05), bias=rnd(E, scale=0.1),
    )


def segment(d, chain_fn=None):
    """Everything between the attention output and the expert ids, written as the model writes it."""
    residual, post, comb, pre_next, li = mhc_fused_post_pre_single_pass_triton(
        d["y"], d["residual"], d["post"], d["comb"], d["pre"], d["fn"], d["scale"], d["base"], 1e-6, 1e-6, 2.0, 20,
    )
    x = rmsnorm(li, d["norm_w"], 1e-6, out=torch.empty(li.shape, dtype=torch.float16, device=li.device))
    scores = bf16_linear_fp32(x, d["gate_w"])
    weights, ids = router_select(scores.view(-1, E), d["bias"], TOPK, score_func="sqrtsoftplus", normalize=True, route_scale=2.5)
    return residual, post, comb, pre_next, x, weights, ids


def run(d, fuse: bool, programs=None):
    with barrier_fusion.record() as chain:
        out = segment(d)
    chain.launch(fuse=fuse, programs=programs)
    return out, chain


def graph_us(fn, layers: int, iters: int) -> float:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(layers):
            fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (iters * layers)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--programs", type=int, default=None)
    p.add_argument("--iters", type=int, default=100)
    args = p.parse_args()
    d = make_inputs()
    want, _ = run(d, fuse=False)
    got, chain = run(d, fuse=True, programs=args.programs)
    torch.cuda.synchronize()
    names = ["residual", "post", "comb", "pre", "x", "weights", "ids"]
    print("fused:", chain.fused, " timeouts:", barrier_fusion.timeouts())
    for n, a, b in zip(names, want, got):
        print(f"  {n:9} {'identical' if torch.equal(a, b) else f'max abs diff {(a.float() - b.float()).abs().max().item():.3e}'}")
    bad = 0
    for _ in range(500):
        out, _ = run(d, fuse=True, programs=args.programs)
        bad += sum(int(not torch.equal(a, b)) for a, b in zip(got, out))
    torch.cuda.synchronize()
    print(f"500 more fused launches: {bad} outputs differing from the first fused run, timeouts {barrier_fusion.timeouts()}")
    tu = graph_us(lambda: run(d, fuse=False), 40, args.iters)
    tf = graph_us(lambda: run(d, fuse=True, programs=args.programs), 40, args.iters)
    print(f"per layer in a captured graph: separate launches {tu:.1f} us, one barrier kernel {tf:.1f} us, saved {tu - tf:.1f} us "
          f"= {(tu - tf) * 40 / 1000:.2f} ms per step over 40 layers")


if __name__ == "__main__":
    main()
