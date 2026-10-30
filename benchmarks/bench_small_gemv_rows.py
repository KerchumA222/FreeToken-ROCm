"""``small_gemv`` against rocBLAS at 1-8 rows, the row counts a speculative verify presents.

Shapes are Flash-Next's small dense linears: the hyper-connection down/up projections, the
pruned model's 256-expert router, and the QSA indexer. Timings replay captured graphs.
"""

from __future__ import annotations

import argparse
import statistics

import torch

from freetoken.kernel.triton.small_gemv import flash_next_gemv_config, small_gemv

SHAPES = [("hc_down", 320, 10240), ("hc_up", 10240, 320), ("router", 256, 2560), ("indexer", 512, 2560)]


def median_us(fn, repeats: int = 200, trials: int = 5) -> float:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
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
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8])
    parser.add_argument("--configs", type=int, nargs=3, action="append", metavar=("BLOCK_N", "BLOCK_K", "WARPS"))
    args = parser.parse_args()
    configs = args.configs or [[1, 1024, 2], [1, 2048, 2], [2, 1024, 2], [2, 512, 2], [4, 256, 2]]
    torch.manual_seed(0)
    print(f"gpu={torch.cuda.get_device_name(0)}   us: rocBLAS | default config | best sweep (config)")
    for name, n, k in SHAPES:
        w = torch.randn((n, k), device="cuda", dtype=torch.float16)
        for rows in args.rows:
            x = torch.randn((rows, k), device="cuda", dtype=torch.float16)
            roc = median_us(lambda: torch.nn.functional.linear(x, w))
            bn, bk, nw = flash_next_gemv_config(rows, n, k, 0)
            default = median_us(lambda: small_gemv(x, w, block_n=bn, block_k=bk, num_warps=nw))
            best = min(
                (median_us(lambda: small_gemv(x, w, block_n=c[0], block_k=c[1], num_warps=c[2])), tuple(c))
                for c in configs
            )
            print(f"{name:<8} {n:>6}x{k:<6} rows={rows}  {roc:>7.1f} | {default:>7.1f} ({bn},{bk},{nw}) | "
                  f"{best[0]:>7.1f} {best[1]}")


if __name__ == "__main__":
    main()
