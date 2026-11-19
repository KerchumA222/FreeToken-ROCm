#!/usr/bin/env python3
"""RX6800 benchmark for the bounded device-side grouped IQ3_XXS prototype."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from freetoken.kernel.gguf import _module

HIDDEN = 2560
TOP_K = 10
EXPERTS = 256


def patterns(paths):
    out = []
    for path in paths:
        for line in path.open():
            r = json.loads(line)
            if r.get("kind") == "call" and len(r.get("ids", [])) == 40:
                out.append(r)
    if not out:
        raise RuntimeError("no captured 40-route records")
    return out


def packed_bank(intermediate, seed, device):
    row_bytes = HIDDEN // 256 * 98
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bank = torch.randint(0, 256, (EXPERTS, 2 * intermediate, row_bytes),
                         dtype=torch.uint8, generator=gen)
    bank.view(EXPERTS, 2 * intermediate, HIDDEN // 256, 98)[..., :2] = torch.tensor(
        [0x00, 0x20], dtype=torch.uint8).view(1, 1, 1, 2)
    return bank.to(device)


def inputs(ids, intermediate, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((ids.numel() // TOP_K, HIDDEN), generator=gen,
                    device=device, dtype=torch.float16)
    weights = torch.rand((ids.numel() // TOP_K, TOP_K), generator=gen,
                         device=device, dtype=torch.float32)
    weights /= weights.sum(-1, keepdim=True)
    return x, weights


def weighted(route, weights):
    return (route.view(weights.shape[0], TOP_K, -1).float() * weights[..., None]).sum(1)


def median_us(fn, warmup, repeats):
    vals = []
    for i in range(warmup + repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        value = fn()
        torch.cuda.synchronize()
        if i >= warmup:
            vals.append((time.perf_counter() - t0) * 1e6)
        del value
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--intermediate", type=int, default=640)
    ap.add_argument("--partial", type=int, default=641)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=9)
    args = ap.parse_args()
    device = "cuda"
    props = torch.cuda.get_device_properties(0)
    mod = _module()
    captured = patterns(args.trace)[0]["ids"]
    bank = packed_bank(args.intermediate, 1337, device)
    results = {"device": props.name, "arch": props.gcnArchName,
               "torch": torch.__version__, "hidden": HIDDEN,
               "intermediate": args.intermediate, "top_k": TOP_K, "cases": []}
    for rows in (1, 2, 4):
        modes = ("captured", "unique", "duplicate") if rows == 4 else ("captured",)
        for mode in modes:
            flat = captured[:rows * TOP_K]
            if mode == "unique":
                flat = list(range(rows * TOP_K))
            elif mode == "duplicate":
                flat = [captured[i % TOP_K] for i in range(rows * TOP_K)]
            ids = torch.tensor(flat, dtype=torch.int32, device=device)
            x, weights = inputs(ids, args.intermediate, 40 + rows, device)
            for seed in range(3):
                if seed:
                    x, weights = inputs(ids, args.intermediate, 40 + rows + seed * 100, device)
                base = mod.ggml_moe_a8_vec_swiglu_iq3_xxs(
                    x, bank, ids, TOP_K, 2 * args.intermediate, rows, None)
                grouped = mod.ggml_moe_a8_vec_swiglu_iq3_xxs_grouped(
                    x, bank, ids, TOP_K, 2 * args.intermediate, rows)
                if not torch.isfinite(grouped).all() or not torch.isfinite(base).all():
                    print("nonfinite", rows, mode, seed,
                          "base", int((~torch.isfinite(base)).sum()),
                          "grouped", int((~torch.isfinite(grouped)).sum()),
                          "ids", ids.tolist())
                torch.testing.assert_close(grouped, base, rtol=0.025, atol=0.04)
                err = float((grouped.float() - base.float()).abs().max())
                torch.testing.assert_close(weighted(grouped, weights), weighted(base, weights),
                                           rtol=0.025, atol=0.04)
            q8 = mod.ggml_quantize_q8_1(x)
            plan = mod.ggml_moe_iq3_group_plan(ids)
            baseline_compute = median_us(lambda: mod.ggml_moe_a8_vec_swiglu_iq3_xxs(
                x, bank, ids, TOP_K, 2 * args.intermediate, rows, q8),
                args.warmup, args.repeats)
            grouped_compute = median_us(lambda: mod.ggml_moe_iq3_group_compute(
                bank, q8, plan, TOP_K, 2 * args.intermediate, rows),
                args.warmup, args.repeats)
            baseline = median_us(lambda: weighted(mod.ggml_moe_a8_vec_swiglu_iq3_xxs(
                x, bank, ids, TOP_K, 2 * args.intermediate, rows, None), weights),
                args.warmup, args.repeats)
            candidate = median_us(lambda: weighted(mod.ggml_moe_a8_vec_swiglu_iq3_xxs_grouped(
                x, bank, ids, TOP_K, 2 * args.intermediate, rows), weights),
                args.warmup, args.repeats)
            results["cases"].append({"rows": rows, "routes": rows * TOP_K,
                "pattern": mode, "unique_experts": int(torch.unique(ids).numel()),
                "max_abs_error": err, "baseline_samples_us": baseline,
                "baseline_compute_only_samples_us": baseline_compute,
                "grouped_compute_only_samples_us": grouped_compute,
                "candidate_plan_compute_remap_samples_us": candidate,
                "baseline_median_us": statistics.median(baseline),
                "candidate_median_us": statistics.median(candidate)})
    # Partial output tile and repeated IDs that force a second chunk for one expert.
    pbank = packed_bank(args.partial, 1338, device)
    ids = torch.tensor([3] * TOP_K + [3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
                       dtype=torch.int32, device=device)
    x, weights = inputs(ids, args.partial, 77, device)
    base = mod.ggml_moe_a8_vec_swiglu_iq3_xxs(x, pbank, ids, TOP_K,
                                               2 * args.partial, 2, None)
    grouped = mod.ggml_moe_a8_vec_swiglu_iq3_xxs_grouped(
        x, pbank, ids, TOP_K, 2 * args.partial, 2)
    torch.testing.assert_close(grouped, base, rtol=0.025, atol=0.04)
    results["partial_tile"] = {"intermediate": args.partial,
                               "max_abs_error": float((grouped.float() - base.float()).abs().max())}
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
