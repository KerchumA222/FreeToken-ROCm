"""Compare warmed QSA prefill implementations on identical paged inputs."""

import argparse
import json
import statistics
import time

import torch

from freetoken.distributed import set_tp_info
from freetoken.kernel.triton.qsa import qsa_gemm_attention, qsa_sparse_paged_attention
from freetoken.kernel.triton.qsa.attend_tiled import _TILE_ROWS
from freetoken.kvcache.mha_pool import MHAKVCache


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--contexts", nargs="+", type=int, default=[4096, 10624])
    parser.add_argument("--width", type=int, default=2051)
    parser.add_argument("--selected", nargs="+", type=int, default=[512, 2051])
    parser.add_argument("--q-heads", type=int, default=24)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=256)
    parser.add_argument("--trials", type=int, default=7)
    args = parser.parse_args()
    if min(*args.rows, *args.contexts, *args.selected, args.width, args.trials) < 1:
        parser.error("row, context, selection and trial counts must be positive")
    if max(args.selected) > args.width or max(args.rows) + max(args.selected) > min(args.contexts):
        parser.error("selected keys must fit the padded width and precede the earliest query")
    device = torch.device("cuda")
    set_tp_info(rank=0, size=1)
    torch.manual_seed(321)
    for context in args.contexts:
        page_size = 64
        pages = (context + page_size - 1) // page_size
        pool = MHAKVCache(num_kv_heads=args.kv_heads, num_layers=1, head_dim=args.head_dim, num_pages=pages,
                          page_size=page_size, dtype=torch.float16, device=device, kv_cache_dtype="turboquant_4bit_nc")
        shape = (context, args.kv_heads * args.head_dim)
        k, v = (torch.randn(shape, dtype=torch.float16, device=device) for _ in range(2))
        pool.store_kv(k, v, torch.arange(context, dtype=torch.int32, device=device), 0)
        table = torch.arange(pages, dtype=torch.int32, device=device)[None]
        quant = dict(k_norms=pool.k_norm_cache(0), v_scales=pool.v_scale_cache(0), v_zeros=pool.v_zero_cache(0),
                     centroids=pool.turboquant_centroids, rotation=pool.turboquant_rotation)
        for rows in args.rows:
            q = torch.randn(rows, args.q_heads, args.head_dim, dtype=torch.float16, device=device)
            req = torch.zeros(rows, dtype=torch.int32, device=device)
            for selected in args.selected:
                # Exercise both high and low page reuse across adjacent queries.
                for locality in ("sliding", "scattered"):
                    indices = torch.full((rows, args.width), -1, dtype=torch.int32, device=device)
                    if locality == "sliding":
                        indices[:, :selected] = (torch.arange(context - rows + 1, context + 1, device=device)[:, None]
                                                  - torch.arange(1, selected + 1, device=device))
                    else:
                        scores = torch.rand(rows, context - rows, device=device)
                        indices[:, :selected] = scores.topk(selected, dim=1).indices
                        del scores
                    inputs = (q, pool.k_cache(0), pool.v_cache(0), indices, table, req)
                    page_ids = (indices[:, :selected] // page_size).cpu()
                    union_pages = [int(tile.unique().numel()) for tile in page_ids.split(_TILE_ROWS)]
                    calls = {"sparse": lambda: qsa_sparse_paged_attention(*inputs, **quant),
                             "gemm": lambda: qsa_gemm_attention(*inputs, [0, rows], **quant)}
                    sparse, gemm = (call() for call in calls.values())
                    torch.testing.assert_close(sparse, gemm, atol=2e-3, rtol=2e-3)
                    times = {name: [] for name in calls}
                    for _ in range(3):
                        for call in calls.values():
                            call()
                    for trial in range(args.trials):
                        for name in (list(calls) if trial % 2 == 0 else list(reversed(calls))):
                            torch.cuda.synchronize()
                            start = time.perf_counter()
                            calls[name]()
                            torch.cuda.synchronize()
                            times[name].append((time.perf_counter() - start) * 1e3)
                    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), rows=rows, context=context,
                                          selected=selected, width=args.width, locality=locality, union_pages=union_pages, ms=times,
                                          median_ms={name: statistics.median(values) for name, values in times.items()})),
                          flush=True)


if __name__ == "__main__":
    main()
