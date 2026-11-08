"""Prototype: a chain of dependent stages as one persistent Triton kernel with atomic grid barriers, against one kernel per stage.

Each stage is rmsnorm-like: it needs a reduction over the WHOLE previous vector (partial sums per program, a barrier, then every program
scales its own chunk), so no row-local fusion exists; the only choices are a kernel boundary or a grid barrier between the two phases.
Measured inside a captured graph, where a kernel boundary costs a dispatch gap and a barrier costs a few atomics.

    python benchmarks/barrier_fusion_proto.py [--stages 3] [--n 5120] [--iters 300]
"""

from __future__ import annotations

import argparse

import torch
import triton
import triton.language as tl

BLOCK = 128


@triton.jit
def _partial_kernel(src_ptr, part_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src_ptr + offs, mask=offs < N, other=0.0)
    tl.store(part_ptr + pid, tl.sum(v * v, axis=0))


@triton.jit
def _scale_kernel(src_ptr, dst_ptr, part_ptr, N, nprog, BLOCK: tl.constexpr, PARTS: tl.constexpr):
    pid = tl.program_id(0)
    parts = tl.load(part_ptr + tl.arange(0, PARTS), mask=tl.arange(0, PARTS) < nprog, other=0.0)
    inv = tl.math.rsqrt(tl.sum(parts, axis=0) / N + 1e-6)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src_ptr + offs, mask=offs < N, other=0.0)
    tl.store(dst_ptr + offs, v * inv, mask=offs < N)


@triton.jit
def _grid_barrier(counter_ptr, target):
    """Everyone has stored their results before anyone reads the others'. ``counter`` only ever counts up within a launch."""
    tl.debug_barrier()
    tl.atomic_add(counter_ptr, 1, sem="release", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acquire", scope="gpu") < target:
        pass
    tl.debug_barrier()


@triton.jit
def _chain_kernel(x_ptr, buf_ptr, part_ptr, ctr_ptr, N, nprog, STAGES: tl.constexpr, BLOCK: tl.constexpr, PARTS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    for s in tl.static_range(STAGES):
        src = x_ptr if s == 0 else buf_ptr + ((s - 1) % 2) * N  # stage 0 reads the input in place, later stages ping-pong
        dst = buf_ptr + (s % 2) * N
        v = tl.load(src + offs, mask=mask, other=0.0, cache_modifier=".cg")
        tl.store(part_ptr + pid, tl.sum(v * v, axis=0))
        _grid_barrier(ctr_ptr, nprog * (2 * s + 1))
        parts = tl.load(part_ptr + tl.arange(0, PARTS), mask=tl.arange(0, PARTS) < nprog, other=0.0, cache_modifier=".cg")
        inv = tl.math.rsqrt(tl.sum(parts, axis=0) / N + 1e-6)
        tl.store(dst + offs, v * inv, mask=mask)
        _grid_barrier(ctr_ptr, nprog * (2 * s + 2))
    # the last program through resets the counter for the next launch; everyone else has left every wait loop by then
    done = tl.atomic_add(ctr_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if done == nprog - 1:
        tl.store(ctr_ptr, 0)
        tl.store(ctr_ptr + 1, 0)


def unfused(x, bufs, part, stages):
    n = x.numel()
    nprog = triton.cdiv(n, BLOCK)
    cur = x
    for s in range(stages):
        dst = bufs[s % 2]
        _partial_kernel[(nprog,)](cur, part, n, BLOCK=BLOCK)
        _scale_kernel[(nprog,)](cur, dst, part, n, nprog, BLOCK=BLOCK, PARTS=triton.next_power_of_2(nprog))
        cur = dst
    return cur


def fused(x, buf, part, ctr, stages):
    n = x.numel()
    nprog = triton.cdiv(n, BLOCK)
    _chain_kernel[(nprog,)](x, buf, part, ctr, n, nprog, STAGES=stages, BLOCK=BLOCK, PARTS=triton.next_power_of_2(nprog), num_warps=4)
    return buf[((stages - 1) % 2) * n : ((stages - 1) % 2) * n + n]


def reference(x, stages):
    v = x.double()
    for _ in range(stages):
        v = v * torch.rsqrt((v * v).sum() / v.numel() + 1e-6)
    return v.float()


def graph_time(fn, iters):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(20):  # twenty chains per replay, as layers follow one another
            fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (iters * 20)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stages", type=int, default=3)
    p.add_argument("--n", type=int, default=5120)
    p.add_argument("--iters", type=int, default=200)
    args = p.parse_args()
    torch.manual_seed(0)
    x = torch.randn(args.n, device="cuda") * 3
    nprog = triton.cdiv(args.n, BLOCK)
    part = torch.zeros(triton.next_power_of_2(nprog), device="cuda")
    bufs = [torch.empty(args.n, device="cuda") for _ in range(2)]
    buf = torch.empty(2 * args.n, device="cuda")
    ctr = torch.zeros(2, dtype=torch.int32, device="cuda")
    want = reference(x, args.stages)
    for name, got in (("unfused", unfused(x, bufs, part, args.stages)), ("fused", fused(x, buf, part, ctr, args.stages))):
        torch.cuda.synchronize()
        print(f"{name:8} max abs error {(got - want).abs().max().item():.2e}")
    # many launches in a row: a missed barrier or a stale read would show up as a wrong answer or a hang
    bad = 0
    for _ in range(2000):
        got = fused(x, buf, part, ctr, args.stages)
        bad += int(not torch.allclose(got, want, atol=1e-4))
    torch.cuda.synchronize()
    print(f"2000 fused launches, {bad} wrong results; counters after: {ctr.tolist()}")
    boundaries = 2 * args.stages
    tu = graph_time(lambda: unfused(x, bufs, part, args.stages), args.iters)
    tf = graph_time(lambda: fused(x, buf, part, ctr, args.stages), args.iters)
    print(f"{args.stages} stages, {nprog} programs, {boundaries} kernel boundaries -> {boundaries - 1} barriers + 1 launch")
    print(f"unfused {tu:.1f} us/chain ({tu / boundaries:.1f} us per kernel)   fused {tf:.1f} us/chain   saved {tu - tf:.1f} us = {(tu - tf) / (boundaries - 1):.2f} us per removed boundary")


if __name__ == "__main__":
    main()
