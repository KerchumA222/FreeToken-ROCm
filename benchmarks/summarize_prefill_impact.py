#!/usr/bin/env python3
"""Summarise ``bench_prefill_impact.py`` case rows and ``FT_CACHE_PROBE`` attribution.

Two independent inputs, on purpose: the case JSONL carries client-side latency and token
accounting from an uninstrumented serving run, the probe JSONL carries the server-side
cache events from a probed run. Passing both pairs the same labels so the mechanism
(destroyed residency, refetched bytes) and the effect (ms/token) can be read side by side
without either one contaminating the other.

    python benchmarks/summarize_prefill_impact.py \
        --cases base=/tmp/ft-pack-bench/prefill-impact-base.jsonl \
        --probe base=/tmp/ft-pack-bench/probe-base.jsonl \
        [--cases cand=... --probe cand=...] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def case_summary(rows: list[dict]) -> dict:
    out = {}
    for row in rows:
        if row.get("kind") != "case":
            continue
        out[row["case"]] = row
    return out


def assign_cases(chunks: list[dict], cases: dict) -> None:
    """Tag each chunk with the client case whose request window contains it.

    A prompt that needs more than one prefill chunk produces one ``prefill`` event per
    chunk, so the chunk index says nothing about the case; wall clock does. Chunks with no
    enclosing case (engine warmup / VRAM-fit prefills before the first request) stay
    untagged and are reported separately.
    """
    windows = [(row["wall0"], row["wall1"], name) for name, row in cases.items()
               if row.get("wall0") is not None]
    windows.sort()
    for chunk in chunks:
        t = chunk["prefill"].get("t")
        chunk["case"] = None
        if t is None:
            continue
        for wall0, wall1, name in windows:
            if wall0 <= t <= wall1:
                chunk["case"] = name
                break


def probe_summary(rows: list[dict]) -> dict:
    """Group events per chunk; the decode that follows a chunk is chunk+1's steps."""
    geometry = next((r for r in rows if r.get("kind") == "geometry"), None)
    events = [r for r in rows if r.get("kind") in ("prefill", "prefill_end", "step")]
    chunks: list[dict] = []
    current = None
    for row in events:
        kind = row["kind"]
        if kind == "prefill":
            current = {"prefill": row, "end": None, "steps": []}
            chunks.append(current)
        elif current is None:
            continue
        elif kind == "prefill_end":
            current["end"] = row
        else:
            current["steps"].append(row)
    summary = []
    for chunk in chunks:
        steps = chunk["steps"]
        first = [s for s in steps if s["decode_forward"] <= 32]
        later = [s for s in steps if s["decode_forward"] > 32]
        # Samples are consecutive inside the transient window, so their byte deltas sum to
        # exactly the first 32 forwards; past it they are every STEADY_EVERY forwards.
        first_bytes = sum(s["bytes"] for s in first)
        first_tokens = sum(s["tokens"] for s in first)
        first_forwards = len(first)
        steady_per_forward = None
        later_forwards = 0
        if later:
            later_forwards = later[-1]["decode_forward"] - 32
            steady_per_forward = sum(s["bytes"] for s in later) / later_forwards if later_forwards else None
        n_layers = len(steps[0]["miss"]) if steps else 0
        first_layer = [0] * n_layers
        for step_row in first:
            for layer, count in enumerate(step_row["miss"]):
                first_layer[layer] += count
        later_layer = [0] * n_layers
        for step_row in later:
            for layer, count in enumerate(step_row["miss"]):
                later_layer[layer] += count
        steady_layer = [c / later_forwards if later_forwards else 0.0 for c in later_layer]
        summary.append({
            "prefill": chunk["prefill"],
            "end": chunk["end"],
            "steps_observed": [s["decode_forward"] for s in steps],
            "first32_bytes": first_bytes,
            "first32_forwards": first_forwards,
            "first32_tokens": first_tokens,
            "first32_miss_per_layer": first_layer,
            "steady_miss_per_layer": steady_layer,
            "steady_bytes_per_forward": steady_per_forward,
            "recovery": {str(s["decode_forward"]): [s["destroyed_resident"], s["destroyed"]]
                         for s in steps if s["decode_forward"] in (1, 2, 4, 8, 16, 32, 48, 64)},
            "max_resident_after": max((s["destroyed_resident"] for s in steps), default=0),
            "tokens_per_step": sorted({s["tokens"] for s in steps if s["tokens"]}),
        })
    return {"geometry": geometry, "chunks": summary}


def fmt(value, width=8, digits=2):
    if value is None:
        return " " * (width - 3) + "n/a"
    return f"{value:>{width}.{digits}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--probe", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    def pairs(items):
        out = {}
        for item in items:
            label, _, path = item.partition("=")
            out[label] = path
        return out

    cases = {label: case_summary(read_jsonl(path)) for label, path in pairs(args.cases).items()}
    probes = {label: probe_summary(read_jsonl(path)) for label, path in pairs(args.probe).items()}
    report = {}

    for label, by_case in cases.items():
        print(f"\n=== {label} : client-side, uninstrumented ===")
        print(f"{'case':<15}{'prompt':>7}{'cached':>7}{'ttft ms':>10}{'first32':>10}"
              f"{'after128':>10}{'events':>8}  sha1")
        for name, row in by_case.items():
            print(f"{name:<15}{row['prompt_tokens']:>7}{row['cached_tokens']:>7}"
                  f"{row['ttft_ms']:>10.1f}{fmt(row['first32'].get('mean_ms'), 10)}"
                  f"{fmt(row['after128'].get('mean_ms'), 10)}{row['events']:>8}  "
                  f"{row['output_sha1']}")
        for prefill, cached in (("short", "short-cached"), ("long", "long-cached"),
                                ("switch", "switch-cached")):
            if prefill not in by_case or cached not in by_case:
                continue
            a, b = by_case[prefill], by_case[cached]
            def ratio(key):
                x, y = a[key].get("mean_ms"), b[key].get("mean_ms")
                return None if not x or not y else x / y
            print(f"  {prefill:<12} vs {cached:<14} first32 {fmt(ratio('first32'), 6, 2)}x  "
                  f"after128 {fmt(ratio('after128'), 6, 2)}x  ttft "
                  f"{fmt(a['ttft_ms'] / b['ttft_ms'] if b['ttft_ms'] else None, 6, 2)}x"
                  f"   (both arms prefilled a 64-token-aligned tail; only the prefix reuse differs)")
        report[label] = {"cases": by_case}

    all_cases: dict[str, dict] = {}
    for label, by_case in cases.items():
        for name, row in by_case.items():
            all_cases[f"{label}:{name}"] = row

    for label, summary in probes.items():
        print(f"\n=== {label} : server-side probe (attribution only) ===")
        assign_cases(summary["chunks"], all_cases)
        geom = summary["geometry"]
        if geom:
            print(f"  arena {sum(geom['arena_bytes']) / 2**30:.2f} GiB, "
                  f"{geom['slots_total']} slots, borrowed {geom['borrowed_union_slots']} "
                  f"slots = {geom['borrowed_union_bytes'] / 2**30:.2f} GiB "
                  f"({100 * geom['borrowed_union_bytes'] / geom['slot_bytes_total']:.1f}% of slot bytes)")
            classes = ", ".join(
                f"{c['key']}:{c['count']}sl/{len(c['layers'])}L/{c['slot_bytes'] / 2**20:.2f}MiB"
                for c in geom["classes"])
            print(f"  classes {classes}")
        for i, chunk in enumerate(summary["chunks"], 1):
            pre = chunk["prefill"]
            end = chunk["end"] or {}
            if not chunk["steps_observed"] and not pre["occupied_slots"]:
                tag = chunk.get("case")
                if tag:
                    # A later chunk of a long prompt: the first chunk already cleared the
                    # region, and no decode is sampled until the prompt finishes.
                    print(f"  chunk {i} [{tag}]: 0 destroyed (region already cleared by this "
                          f"prompt's first chunk)")
                else:
                    print(f"  chunk {i}: startup prefill, {pre['borrowed_slots']} borrowed slots, "
                          f"cache cold - skipped")
                continue
            tag = chunk.get("case") or "?"
            print(f"  chunk {i} [{tag}]: destroyed {pre['occupied_slots']}/{pre['borrowed_slots']} "
                  f"slots = {pre['occupied_bytes'] / 2**30:.2f} GiB over "
                  f"{len(pre['occupied_layers'])} layers; cache live {pre['cache_live_slots']}"
                  f" -> {end.get('cache_live_slots')}")
            print(f"    layers {pre['occupied_layers']}")
            if chunk["steps_observed"]:
                forwards = chunk["first32_forwards"] or 32
                per_forward = chunk["first32_bytes"] / forwards / 2**20
                steady = chunk["steady_bytes_per_forward"]
                steady_mib = None if steady is None else steady / 2**20
                print(f"    refetch first {forwards} fwd: {per_forward:.1f} MiB/fwd "
                      f"({chunk['first32_bytes'] / 2**30:.2f} GiB total); steady "
                      f"{fmt(steady_mib, 6, 1)} MiB/fwd")
                if steady is not None:
                    excess = chunk["first32_bytes"] - forwards * steady
                    print(f"    excess over steady: {excess / 2**30:+.2f} GiB "
                          f"({100 * excess / (forwards * steady):+.0f}% of steady volume)")
                print(f"    destroyed experts resident again {chunk['recovery']}"
                      f"  max {chunk['max_resident_after']}/{pre['occupied_slots']}")
                print(f"    tokens/forward observed {chunk['tokens_per_step']}")
                if chunk["first32_miss_per_layer"]:
                    borrow_layers = sorted(int(k) for k in pre["occupied_layers"])
                    def rate(per_layer, scale):
                        total = sum(per_layer)
                        hit = sum(per_layer[layer] for layer in borrow_layers)
                        return hit / scale, (total - hit) / scale
                    b32, o32 = rate(chunk["first32_miss_per_layer"], forwards)
                    st_b, st_o = rate(chunk["steady_miss_per_layer"], 1)
                    print(f"    misses/forward, layers that had residency in the borrowed region "
                          f"({len(borrow_layers)}L): first32 {b32:.1f} steady {st_b:.1f}; "
                          f"other layers: first32 {o32:.1f} steady {st_o:.1f}")
        report.setdefault(label, {})["probe"] = summary

    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)
        print(f"\njson: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
