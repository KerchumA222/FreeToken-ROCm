"""Sweep the Flash-Next small-M GEMV launch parameters on a CUDA/HIP device."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import statistics

import torch


def _load_small_gemv(source: pathlib.Path):
    spec = importlib.util.spec_from_file_location("freetoken_small_gemv_bench", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load small-GEMV kernel from {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _capture_graph(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    graph.replay()
    torch.cuda.synchronize()
    del output
    return graph


def _time_pair(fn_a, fn_b, repeats: int, rounds: int) -> tuple[list[float], list[float]]:
    graphs = (_capture_graph(fn_a), _capture_graph(fn_b))
    samples = ([], [])
    for _ in range(rounds):
        for arm in ((0, 1) if len(samples[0]) % 2 == 0 else (1, 0)):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                graphs[arm].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) * 1000.0 / repeats)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--block-m", type=int, nargs="+", default=[1])
    parser.add_argument("--only-shape", type=int, nargs=2, metavar=("N", "K"))
    parser.add_argument("--rows", type=int, default=1)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires a CUDA or HIP GPU")
    if args.rows not in (1, 2, 3, 4):
        raise ValueError("rows must be between 1 and 4")

    module = _load_small_gemv(args.source.resolve())
    device = torch.device("cuda")
    shapes = ((336, 10240, (2, 2048, 4)),
              (512, 2560, (2, 1024, 2)),
              (640, 2560, (4, 1024, 2)),
              (256, 2560, (1, 2048, 2)))
    if args.only_shape:
        shapes = tuple(shape for shape in shapes if shape[:2] == tuple(args.only_shape))
        if not shapes:
            raise ValueError(f"unsupported Flash-Next GEMV shape: {args.only_shape}")
    configs = {
        10240: ((1, 1024, 2), (1, 2048, 4), (2, 1024, 8),
                (2, 2048, 2), (2, 4096, 4), (4, 1024, 4),
                (4, 2048, 8), (4, 4096, 8), (8, 2048, 8)),
        2560: ((1, 512, 1), (1, 1024, 2), (1, 2048, 4),
               (2, 256, 1), (2, 512, 2), (2, 1024, 2),
               (2, 2048, 4), (4, 256, 2), (4, 512, 2),
               (4, 1024, 4), (4, 2048, 4), (8, 512, 4),
               (8, 1024, 4), (8, 2048, 8)),
    }
    torch.manual_seed(20261005)
    results = []
    for n, k, previous in shapes:
        x = torch.randn((args.rows, k), device=device, dtype=torch.float16)
        w = torch.randn((n, k), device=device, dtype=torch.float16)
        reference = torch.nn.functional.linear(x, w)
        dispatch = module.flash_next_gemv_config(args.rows, n, k, device.index)
        dispatch_block_m = (
            1 if args.rows == 1 and x.is_cuda and module._is_gfx1030(device.index) else 4
        )
        dispatch_output = module.small_gemv(
            x, w, block_n=dispatch[0], block_k=dispatch[1], num_warps=dispatch[2]
        )
        torch.testing.assert_close(dispatch_output, reference, rtol=2e-3, atol=2e-2)
        shape_results = []
        for config in dict.fromkeys((previous, dispatch, *configs[k])):
            block_n, block_k, num_warps = config
            legacy = lambda: module.small_gemv(
                x, w, block_n=block_n, block_k=block_k, num_warps=num_warps,
                block_m=4,
            )
            legacy_output = legacy()
            torch.testing.assert_close(legacy_output, reference, rtol=2e-3, atol=2e-2)
            for block_m in args.block_m:
                candidate = lambda block_m=block_m: module.small_gemv(
                x, w, block_n=block_n, block_k=block_k, num_warps=num_warps,
                    block_m=block_m,
                )
                actual = candidate()
                torch.testing.assert_close(actual, reference, rtol=2e-3, atol=2e-2)
                legacy_samples, samples = _time_pair(
                    legacy, candidate, args.repeats, args.rounds
                )
                shape_results.append({
                    "config": config,
                    "block_m": block_m,
                    "median_us": statistics.median(samples),
                    "samples_us": samples,
                    "legacy_median_us": statistics.median(legacy_samples),
                    "legacy_samples_us": legacy_samples,
                })
        best = min(shape_results, key=lambda result: result["median_us"])
        best_n, best_k, best_warps = best["config"]
        previous_fn = lambda: module.small_gemv(
            x, w, block_n=previous[0], block_k=previous[1], num_warps=previous[2],
            block_m=4,
        )
        dispatch_fn = lambda: module.small_gemv(
            x, w, block_n=dispatch[0], block_k=dispatch[1], num_warps=dispatch[2]
        )
        best_fn = lambda: module.small_gemv(
            x, w, block_n=best_n, block_k=best_k, num_warps=best_warps,
            block_m=best["block_m"],
        )
        previous_paired, dispatch_paired = _time_pair(
            previous_fn, dispatch_fn, args.repeats, args.rounds
        )
        _, best_paired = _time_pair(
            previous_fn, best_fn, args.repeats, args.rounds
        )
        previous_paired_us = statistics.median(previous_paired)
        dispatch_paired_us = statistics.median(dispatch_paired)
        best_paired_us = statistics.median(best_paired)
        top_candidates = sorted(shape_results, key=lambda result: result["median_us"])[:3]
        results.append({
            "shape": {"rows": args.rows, "n": n, "k": k},
            "previous_config": previous,
            "previous_block_m": 4,
            "dispatch_config": dispatch,
            "dispatch_block_m": dispatch_block_m,
            "paired_previous_us": previous_paired_us,
            "paired_dispatch_us": dispatch_paired_us,
            "paired_dispatch_speedup": previous_paired_us / dispatch_paired_us,
            "best_config": best["config"],
            "best_block_m": best["block_m"],
            "best_us": best["median_us"],
            "paired_best_us": best_paired_us,
            "paired_best_speedup": previous_paired_us / best_paired_us,
            "top_candidates": [
                {
                    "config": result["config"],
                    "block_m": result["block_m"],
                    "candidate_us": result["median_us"],
                    "same_config_block_m4_us": result["legacy_median_us"],
                    "speedup_vs_same_config": result["legacy_median_us"] / result["median_us"],
                }
                for result in top_candidates
            ],
        })

    print(json.dumps({
        "gpu": torch.cuda.get_device_name(device),
        "arch": getattr(torch.cuda.get_device_properties(device), "gcnArchName", "unknown"),
        "backend": "hip" if torch.version.hip else "cuda",
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
