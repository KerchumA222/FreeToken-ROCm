"""Measure Qwen4 hyper-connection combine + RMSNorm fusion on ROCm.

Run on an AMD GPU with ``uv run python benchmarks/bench_hc_combine_norm.py``.
The timings replay captured graphs to match decode launch behavior.
"""

from __future__ import annotations

import argparse

import torch

from freetoken.kernel.triton.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
)


def capture(fn, device: torch.device) -> tuple[torch.cuda.CUDAGraph, list[object]]:
    fn()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    outputs: list[object] = []
    torch.cuda.synchronize(device)
    with torch.cuda.graph(graph):
        outputs.append(fn())
    torch.cuda.synchronize(device)
    return graph, outputs


def median_graph_us(graph: torch.cuda.CUDAGraph, repeats: int, trials: int) -> float:
    times = []
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        start.record()
        for _ in range(repeats):
            graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1000 / repeats)
    return sorted(times)[len(times) // 2]


def q8_payload(q: torch.Tensor) -> torch.Tensor:
    raw = q.view(torch.uint8).reshape(q.shape[0], -1, 36)
    return raw[..., 4:].contiguous().view(torch.int8)


def run_case(
    rows: int,
    hidden: int,
    hc_count: int,
    repeats: int,
    trials: int,
    block_sizes: list[int],
    warps: list[int],
    reductions: list[str],
) -> None:
    device = torch.device("cuda")
    dtype = torch.float16
    hc_dim = hidden
    dim = hc_dim * hc_count
    residual = torch.randn((rows, dim), device=device, dtype=dtype)
    block = torch.randn((rows, hc_dim), device=device, dtype=dtype)
    injection = torch.randn((rows, hc_count), device=device, dtype=dtype)
    weight = torch.randn((hc_dim,), device=device, dtype=dtype)
    eps = 1e-6

    def separate():
        combined = hc_combine(residual, block, injection, hc_count)
        normalized, q8 = grouped_gemma_rmsnorm(
            combined, weight, eps, hc_count, q8=True
        )
        return combined, normalized, q8

    baseline_graph, baseline_out = capture(separate, device)
    base_us = median_graph_us(baseline_graph, repeats, trials)
    expected_combined, expected_norm, expected_q8 = (
        value.clone() for value in baseline_out[0]
    )
    torch.cuda.synchronize(device)
    for block_size in block_sizes:
        for num_warps in warps:
            for reduction in reductions:
                fused = lambda: hc_combine_norm(
                    residual, block, injection, weight, eps, hc_count, q8=True,
                    launch_pdl=False, block_size=block_size, num_warps=num_warps,
                    flat_reduce=reduction == "flat",
                )
                fused_graph, fused_out = capture(fused, device)
                fused_graph.replay()
                torch.cuda.synchronize(device)
                combined, normalized, q8 = fused_out[0]
                torch.testing.assert_close(combined, expected_combined, rtol=0, atol=0)
                torch.testing.assert_close(normalized, expected_norm, rtol=1e-3, atol=1e-3)
                q8_byte_diffs = int(
                    torch.count_nonzero(q8.view(torch.uint8) != expected_q8.view(torch.uint8))
                )
                max_q_diff = int(
                    (q8_payload(q8).to(torch.int16)
                     - q8_payload(expected_q8).to(torch.int16)).abs().max()
                )
                fused_us = median_graph_us(fused_graph, repeats, trials)
                print(
                    f"rows={rows} hidden={hidden} hc={hc_count} block={block_size} "
                    f"warps={num_warps} reduce={reduction} q8_byte_diffs={q8_byte_diffs} "
                    f"max_q_delta={max_q_diff} separate_us={base_us:.3f} "
                    f"fused_us={fused_us:.3f} speedup={base_us / fused_us:.3f}x"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=2560)
    parser.add_argument("--hc-count", type=int, default=4)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 32, 512])
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument(
        "--block-sizes", type=int, nargs="+", default=[256, 512, 1024, 2048]
    )
    parser.add_argument("--warps", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument(
        "--reductions", choices=["tiled", "flat"], nargs="+", default=["tiled", "flat"]
    )
    args = parser.parse_args()
    print(torch.cuda.get_device_name(0))
    for rows in args.rows:
        run_case(
            rows, args.hidden, args.hc_count, args.repeats, args.trials,
            args.block_sizes, args.warps, args.reductions,
        )


if __name__ == "__main__":
    main()
