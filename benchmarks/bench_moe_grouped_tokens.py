"""Routed-expert time of one MoE layer for T tokens, on the path the GGUF MoE layer takes (layers/quantization/moe/gguf.py).

Real expert rows from a GGUF (the first ``--experts`` experts of each listed layer), routes that overlap like a verify's
(each row keeps ``--keep`` of the previous row's experts; ``--requests`` independent requests of T / requests rows each).
Up to ``ggml.mmvq_max_tokens`` the vector kernels run (the fused GLU for gate/up), above it MMQ, or for a type without
one (IQ1_M) a dequantize + GEMM per expert. Run once per arm (environment) and compare:

    FT_MMVQ_MOE_MAX_TOKENS=0 python bench_moe_grouped_tokens.py GGUF --arm caps   --out r.jsonl --save caps.pt
    python bench_moe_grouped_tokens.py GGUF --arm grouped --out r.jsonl --save grouped.pt --check caps.pt
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch


def _layer(index, layer: int, experts: int):
    from freetoken.layers.quantization.ggml_types import pad_rows

    def load(names: list[str]):
        infos = [index[f"blk.{layer}.{n}.weight"] for n in names]
        k, n, _ = infos[0].ne
        ggml_type = infos[0].ggml_type
        rb = infos[0].nbytes // (infos[0].ne[1] * infos[0].ne[2])
        parts = [torch.from_numpy(np.array(i.data()[: experts * n * rb]).reshape(experts, n, rb)) for i in infos]
        w = torch.cat(parts, dim=1)
        storage = torch.zeros(experts * w.shape[1] + pad_rows(ggml_type, k), rb, dtype=torch.uint8, device="cuda")
        storage[: experts * w.shape[1]].copy_(w.reshape(-1, rb))
        return storage[: experts * w.shape[1]].view(experts, w.shape[1], rb), ggml_type, k

    gate_up, gu_type, k = load(["ffn_gate_exps", "ffn_up_exps"])
    down, dn_type, _ = load(["ffn_down_exps"])
    return gate_up, gu_type, down, dn_type, k


def _routes(t: int, requests: int, experts: int, topk: int, keep: int, rng) -> torch.Tensor:
    rows = []
    per = -(-t // requests)
    for r in range(requests):
        prev = None
        for _ in range(min(per, t - r * per)):
            if prev is None:
                row = list(rng.permutation(experts)[:topk])
            else:
                kept = list(rng.permutation(prev)[:keep])
                fresh = [e for e in rng.permutation(experts) if e not in prev][: topk - keep]
                row = kept + fresh
            rows.append(row)
            prev = row
    return torch.tensor(rows, dtype=torch.int32, device="cuda")


def _moe(gate_up, gu_type, down, dn_type, x, ids):
    """The routed experts as GgufMoEMethod.apply runs them (swiglu, no NVFP4 scales, no inactive routes)."""
    from freetoken.kernel import ggml

    small = x.shape[0] <= min(ggml.mmvq_max_tokens(gu_type), ggml.mmvq_max_tokens(dn_type))
    if small:
        inter = ggml.mul_mat_id_glu(gate_up, gu_type, x, ids, "swiglu", xq=ggml.q8_of(x))
    else:
        h = ggml.mul_mat_id(gate_up, gu_type, x, ids)
        i = h.shape[-1] // 2
        inter = torch.nn.functional.silu(h[..., :i]) * h[..., i:]
    return ggml.mul_mat_id(down, dn_type, inter, ids), small


def main() -> None:
    from freetoken.kernel import ggml
    from freetoken.layers.quantization.ggml_types import type_name
    from freetoken.models.gguf.reader import gguf_tensor_index

    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--layers", default="0,28")
    ap.add_argument("--experts", type=int, default=48)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--requests", type=int, default=1)
    ap.add_argument("--tokens", default="1,2,3,4,5,6,7,8,10,12,14,16")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--arm", default="")
    ap.add_argument("--out")
    ap.add_argument("--save")
    ap.add_argument("--check")
    args = ap.parse_args()

    index = gguf_tensor_index(args.gguf)
    tokens = [int(t) for t in args.tokens.split(",")]
    saved, results = {}, []
    reference = torch.load(args.check) if args.check else {}
    for layer in (int(v) for v in args.layers.split(",")):
        gate_up, gu_type, down, dn_type, k = _layer(index, layer, args.experts)
        caps = (ggml.mmvq_max_tokens(gu_type), ggml.mmvq_max_tokens(dn_type))
        print(f"layer {layer}: gate/up {type_name(gu_type)}, down {type_name(dn_type)}, K {k}, vector kernels up to {caps} tokens", flush=True)
        for t in tokens:
            rng = np.random.default_rng(1000 * layer + t)
            ids = _routes(t, args.requests, args.experts, args.topk, args.keep, rng)
            x = torch.from_numpy(rng.standard_normal((t, k), dtype=np.float32)).to("cuda", torch.bfloat16)
            for _ in range(3):
                y, small = _moe(gate_up, gu_type, down, dn_type, x, ids)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(args.iters):
                _moe(gate_up, gu_type, down, dn_type, x, ids)
            torch.cuda.synchronize()
            us = (time.perf_counter() - start) / args.iters * 1e6
            key = f"{layer}:{t}"
            saved[key] = y.float().cpu()
            err = None
            if key in reference:
                ref = reference[key]
                err = float((saved[key] - ref).norm() / ref.norm().clamp_min(1e-12))
            unique = int(ids.unique().numel())
            row = {"arm": args.arm, "layer": layer, "gate_up": type_name(gu_type), "down": type_name(dn_type), "tokens": t,
                   "requests": args.requests, "keep": args.keep, "unique_experts": unique, "vector": small, "us": round(us, 1),
                   "rel_err_vs_check": err}
            results.append(row)
            print(json.dumps(row), flush=True)
        del gate_up, down
        torch.cuda.empty_cache()
    if args.save:
        torch.save(saved, args.save)
    if args.out:
        with open(args.out, "a") as f:
            for row in results:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
