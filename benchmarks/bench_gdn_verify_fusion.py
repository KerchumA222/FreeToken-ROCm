"""HIP-graph A/B for the bounded GDN verify conv snapshot prototype."""

from __future__ import annotations

import argparse
import statistics

import torch

from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_decode


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=10240)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--replays", type=int, default=100)
    parser.add_argument("--trials", type=int, default=7)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("a ROCm GPU is required")
    if args.rows < 2 or args.rows > 4:
        raise SystemExit("the prototype is bounded to 2-4 verify rows")

    device = torch.device("cuda")
    batch, width, state_len = 1, 4, 3
    torch.manual_seed(20261030)
    x = torch.randn(batch, args.rows, args.dim, device=device, dtype=torch.bfloat16).transpose(1, 2)
    weight = torch.randn(args.dim, width, device=device, dtype=torch.bfloat16)
    indices = torch.tensor([1], device=device, dtype=torch.int32)
    initial = torch.randn(2, args.dim, state_len, device=device, dtype=torch.bfloat16)

    def baseline(state: torch.Tensor, snapshots: torch.Tensor):
        prior = state.index_select(0, indices.long())
        out = causal_conv1d_decode(x, state, weight, indices)
        for step in range(args.rows - 1):
            snapshots[:, step] = torch.cat(
                [prior, x[..., : step + 1]], dim=-1
            )[..., -state_len:]
        return out

    def fused(state: torch.Tensor, snapshots: torch.Tensor):
        return causal_conv1d_decode(
            x, state, weight, indices, spec_snapshots=snapshots
        )

    # Numerical check includes the conv output, final live state, and every rollback state.
    base_state, fused_state = initial.clone(), initial.clone()
    base_snapshots = torch.empty(
        (batch, args.rows - 1, args.dim, state_len), device=device, dtype=initial.dtype
    )
    fused_snapshots = torch.empty_like(base_snapshots)
    base_out = baseline(base_state, base_snapshots)
    fused_out = fused(fused_state, fused_snapshots)
    torch.testing.assert_close(fused_out, base_out, rtol=0, atol=0)
    torch.testing.assert_close(fused_state, base_state, rtol=0, atol=0)
    torch.testing.assert_close(fused_snapshots, base_snapshots, rtol=0, atol=0)

    def capture(fn):
        state = initial.clone()
        snapshots = torch.empty_like(base_snapshots)
        for _ in range(3):
            fn(state, snapshots)
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn(state, snapshots)
        stream.synchronize()
        torch.cuda.synchronize()
        return graph

    def time_graph(graph, trials: int = args.trials):
        samples = []
        for _ in range(trials):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.replays):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / args.replays)
        return samples

    base_graph = capture(baseline)
    fused_graph = capture(fused)
    # Interleave A/B samples to reduce clock drift between the arms.
    baseline_samples, fused_samples = [], []
    for _ in range(args.trials):
        baseline_samples.extend(time_graph(base_graph, trials=1))
        fused_samples.extend(time_graph(fused_graph, trials=1))

    decode_x = x[..., :1]
    decode_state = initial.clone()
    decode_out = causal_conv1d_decode(decode_x, decode_state, weight, indices)
    del decode_out
    torch.cuda.synchronize()
    decode_graph = capture(
        lambda state, snapshots: causal_conv1d_decode(decode_x, state, weight, indices)
    )
    decode_samples = time_graph(decode_graph)

    base_median = statistics.median(baseline_samples)
    fused_median = statistics.median(fused_samples)
    decode_median = statistics.median(decode_samples)
    print("device", torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).gcnArchName)
    print("verify_shape", (batch, args.dim, args.rows), "width", width)
    print("decode_one_row_us", [round(x, 3) for x in decode_samples], "median", round(decode_median, 3))
    print("verify_baseline_us", [round(x, 3) for x in baseline_samples], "median", round(base_median, 3))
    print("verify_fused_us", [round(x, 3) for x in fused_samples], "median", round(fused_median, 3))
    print("verify_speedup", round(base_median / fused_median, 4))
    print("eliminated", "prior index_select +", args.rows - 1, "cat/copy snapshots + temporary cats")
    print("correctness", "bit-exact output, final conv state, and all rollback snapshots")


if __name__ == "__main__":
    main()
