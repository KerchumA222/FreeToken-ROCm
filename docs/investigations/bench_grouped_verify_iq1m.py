#!/usr/bin/env python3
"""Bounded eager prototype: group routes by expert, unpack IQ1_M once per expert.

This deliberately uses Python/Torch for grouping and remapping so its timings include
those costs. It is an investigation harness, not a serving implementation.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from freetoken.kernel.gguf import ggml_dequantize, ggml_moe_a8_vec
from freetoken.layers.activation import silu_and_mul

TYPE_IQ1_M = 29
HIDDEN = 2560
TOP_K = 10
EXPERTS = 256


def read_patterns(paths: list[Path]) -> list[dict]:
    patterns = []
    for path in paths:
        for line in path.open():
            record = json.loads(line)
            if record.get("kind") == "call" and len(record.get("ids", [])) in (10, 20, 40):
                patterns.append({"source": path.name, "forward": record["forward"],
                                 "layer": record["layer"], "ids": record["ids"],
                                 "hit": record["hit"]})
    return patterns


def packed_bank(experts: int, intermediate: int, seed: int, device: str) -> torch.Tensor:
    row = 2 * intermediate
    row_bytes = HIDDEN // 256 * 56
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bank = torch.randint(0, 256, (experts, row, row_bytes), dtype=torch.uint8,
                         generator=gen).to(device)
    # IQ1_M's packed 3-bit scale fields are not half scales. Fix their high bits to
    # a finite value while leaving grid/sign codes randomized.
    blocks = bank.view(experts, row, HIDDEN // 256, 56)
    blocks[..., 48:56] = 0x11
    return bank


def route_weights(tokens: int, top_k: int, device: str) -> torch.Tensor:
    w = torch.arange(1, top_k + 1, device=device, dtype=torch.float32).expand(tokens, -1)
    return w / w.sum(dim=1, keepdim=True)


def baseline(x, bank, ids, weights, intermediate):
    tokens, top_k = ids.shape
    raw = ggml_moe_a8_vec(x, bank, ids, top_k, TYPE_IQ1_M, 2 * intermediate, tokens)
    route = silu_and_mul(raw).view(tokens, top_k, intermediate)
    return (route * weights.to(route.dtype).unsqueeze(-1)).sum(dim=1)


def grouped_unpack_once(x, bank, ids, weights, intermediate):
    """Build a group plan, dequant each distinct expert once, then remap route outputs."""
    tokens, top_k = ids.shape
    flat_ids = ids.detach().cpu().reshape(-1).tolist()
    groups: dict[int, list[tuple[int, int]]] = {}
    for flat_pos, expert in enumerate(flat_ids):
        groups.setdefault(int(expert), []).append((flat_pos // top_k, flat_pos))

    unique_ids = torch.tensor(list(groups), dtype=torch.long, device=bank.device)
    selected = bank.index_select(0, unique_ids).contiguous()
    row_bytes = HIDDEN // 256 * 56
    dense = ggml_dequantize(
        selected.view(-1, row_bytes), TYPE_IQ1_M,
        len(groups) * 2 * intermediate, HIDDEN, torch.float16,
    ).view(len(groups), 2 * intermediate, HIDDEN)

    route_out = torch.empty((tokens * top_k, 2 * intermediate),
                            dtype=x.dtype, device=x.device)
    # Groups have variable route counts. Each GEMM shares one unpacked expert
    # across its matching activation rows; index_copy restores original route order.
    for group_idx, route_positions in enumerate(groups.values()):
        token_ids = torch.tensor([token for token, _ in route_positions],
                                 dtype=torch.long, device=x.device)
        flat_positions = torch.tensor([pos for _, pos in route_positions],
                                      dtype=torch.long, device=x.device)
        partial = torch.mm(x.index_select(0, token_ids).float(),
                           dense[group_idx].float().transpose(0, 1))
        route_out.index_copy_(0, flat_positions, partial.to(x.dtype))
    route = silu_and_mul(route_out).view(tokens, top_k, intermediate)
    return (route * weights.to(route.dtype).unsqueeze(-1)).sum(dim=1)


def summarize_times(fn, warmup: int, repeats: int) -> list[float]:
    samples = []
    for i in range(warmup + repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = fn()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1e6
        if i >= warmup:
            samples.append(elapsed)
        del value
    return samples


def make_ids(pattern: dict, tokens: int, mode: str, device: str) -> tuple[torch.Tensor, bool]:
    flat = pattern["ids"][:tokens * TOP_K]
    if len(flat) < tokens * TOP_K:
        raise ValueError("captured pattern has too few routes")
    if mode == "unique":
        flat = list(range(tokens * TOP_K))
    elif mode == "duplicate":
        flat = [flat[i % TOP_K] for i in range(tokens * TOP_K)]
    ids = torch.tensor(flat, dtype=torch.int32, device=device).view(tokens, TOP_K)
    has_miss = any(not bool(v) for v in pattern["hit"][:tokens * TOP_K])
    return ids, has_miss


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/HIP device required")
    device = "cuda"
    props = torch.cuda.get_device_properties(0)
    patterns = read_patterns(args.trace)
    if not patterns:
        raise RuntimeError("no supported captured route records found")
    # Favor a real four-row pattern with substantial overlap and retain its hit mask.
    p4 = next((p for p in patterns if len(p["ids"]) == 40 and len(set(p["ids"])) <= 25), None)
    if p4 is None:
        p4 = next((p for p in patterns if len(p["ids"]) == 40), None)
    if p4 is None:
        raise RuntimeError("capture contains no four-row route pattern")

    results = {"device": props.name, "arch": getattr(props, "gcnArchName", ""),
               "torch": torch.__version__, "shape": {"hidden": HIDDEN, "intermediate": args.intermediate,
               "top_k": TOP_K}, "pattern": {k: p4[k] for k in ("source", "forward", "layer", "ids", "hit")},
               "cases": []}
    bank = packed_bank(EXPERTS, args.intermediate, 91, device)
    for tokens in (1, 2, 4):
        for mode in (("captured", "unique", "duplicate") if tokens == 4 else ("captured",)):
            ids, has_miss = make_ids(p4, tokens, mode, device)
            x = torch.randn((tokens, HIDDEN), device=device, dtype=torch.float16)
            if args.edge and mode == "captured":
                x[0].zero_()
            weights = route_weights(tokens, TOP_K, device)
            base_out = baseline(x, bank, ids, weights, args.intermediate)
            cand_out = grouped_unpack_once(x, bank, ids, weights, args.intermediate)
            torch.testing.assert_close(cand_out, base_out, rtol=0.035, atol=0.08)
            base_us = summarize_times(lambda: baseline(x, bank, ids, weights, args.intermediate),
                                      args.warmup, args.repeats)
            cand_us = summarize_times(lambda: grouped_unpack_once(x, bank, ids, weights, args.intermediate),
                                      args.warmup, args.repeats)
            results["cases"].append({"tokens": tokens, "pattern": mode, "cache_miss_in_trace": has_miss,
                                     "unique_experts": int(torch.unique(ids).numel()),
                                     "baseline_us": base_us, "grouped_us": cand_us,
                                     "baseline_median_us": statistics.median(base_us),
                                     "grouped_median_us": statistics.median(cand_us),
                                     "speedup_pct": (statistics.median(base_us) / statistics.median(cand_us) - 1) * 100,
                                     "max_abs_error": float((base_out.float() - cand_out.float()).abs().max())})
    # Partial output tile: odd intermediate width, and zero/maximum-like input edges.
    if args.intermediate == 640:
        ids, _ = make_ids(p4, 2, "captured", device)
        x = torch.randn((2, HIDDEN), device=device, dtype=torch.float16)
        weights = route_weights(2, TOP_K, device)
        x.zero_()
        out = grouped_unpack_once(x, bank, ids, weights, args.intermediate)
        assert torch.isfinite(out).all() and torch.count_nonzero(out) == 0
        base = baseline(x, bank, ids, weights, args.intermediate)
        torch.testing.assert_close(out, base, rtol=0, atol=0)
    # Arbitrary repeated route IDs and partial output tile shape.
    if args.partial:
        intermediate = args.partial
        pbank = packed_bank(EXPERTS, intermediate, 92, device)
        ids = torch.tensor([[3] * TOP_K, [3, 3, 4, 4, 5, 5, 6, 6, 7, 7]], dtype=torch.int32, device=device)
        x = torch.randn((2, HIDDEN), device=device, dtype=torch.float16)
        weights = route_weights(2, TOP_K, device)
        ref = baseline(x, pbank, ids, weights, intermediate)
        got = grouped_unpack_once(x, pbank, ids, weights, intermediate)
        torch.testing.assert_close(got, ref, rtol=0.035, atol=0.08)
        results["partial_tile"] = {"intermediate": intermediate, "max_abs_error": float((ref.float()-got.float()).abs().max())}
    print(json.dumps(results, indent=2))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--intermediate", type=int, default=640)
    ap.add_argument("--partial", type=int, default=641)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--edge", action="store_true")
    args = ap.parse_args()
    result = run(args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
