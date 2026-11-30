"""Where split-K pays: one GEMV ``y = x @ w.T`` (fp16), tuned plain against tuned split-K (2, 4, 8, 16), over eight cold weight copies.

    python benchmarks/fusion_splitk.py

A split-K contraction (``Graph.with_split_k``, ``CompiledGraph.split``) gives each program a slice of K and sums the partials in a
row kernel after it. It pays where the plain GEMV has too few output tiles to fill the GPU and K is long; elsewhere the extra launch
costs more than it saves. ``tune.tune`` makes this choice per graph, GPU and row count; this sweep shows the boundary.
"""
import torch
from freetoken.fusion import tune
from freetoken.fusion.compile import compile_graph
from freetoken.fusion.ir import Graph
print(torch.cuda.get_device_name(0), flush=True)
for n, k in ((8, 8192), (24, 20480), (64, 16384), (128, 8192), (256, 16384), (1024, 4096), (4096, 4096)):
    for rows in (1, 4):
        g = Graph({"k": k, "n": n})
        g.output("y", g.cast(g.contract(g.input("x", ("m", "k"), "f16"), g.input("w", ("n", "k"), "f16"), ("k",)), "f16"))
        feeds = [{"x": torch.randn(rows, k, device="cuda").half(), "w": (torch.randn(n, k, device="cuda") * 0.01).half()} for _ in range(8)]
        plain = compile_graph(g)
        _, base = tune.tune_variant(plain, feeds)
        best = (base, None)
        for s in (2, 4, 8, 16):
            _, us = tune.tune_variant(plain.split(s), feeds)
            if us < best[0]: best = (us, s)
        mb = n * k * 2 / 1e6
        print(f"N={n:5d} K={k:6d} rows={rows}: plain {base:7.1f} us ({mb / base * 1e3:5.0f} GB/s)  best split {best[1]}: {best[0]:7.1f} us "
              f"({mb / best[0] * 1e3:5.0f} GB/s)  {base / best[0]:.2f}x", flush=True)
