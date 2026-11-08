"""Kernel fusion advisor: ranks the chains of small kernels worth fusing from a decode-step profile.

A captured graph pays a fixed dispatch gap (about 4 us on the RX 6800) between every pair of kernels, so a chain of N tiny
kernels that always run back to back costs N-1 gaps plus most of its tiny kernels' own run time. The advisor finds the chains that
repeat (once per layer, once per sublayer), prices each one from the gaps measured in the trace, and says where in the Python they
come from, so the next fusion can be picked from a list instead of from reading the model.

    FT_TORCH_PROFILE=6 FT_TORCH_PROFILE_TRACE=graph.json ...          # graph run: the timeline that is actually paid for
    FT_TORCH_PROFILE=6 FT_TORCH_PROFILE_TRACE=eager.json FT_TORCH_PROFILE_STACK=1 ...   # optional eager run, for source lines
    python benchmarks/fusion_advisor.py graph.json --steps 6 [--eager eager.json] [--json out.json]

A chain is a run of consecutive kernels on one stream; it is not proof that the kernels are data-dependent or fusable. The flags
say what to look at: a host operation inside the chain (stream wait, copy) is a barrier; a long kernel is a bandwidth-bound anchor the small
ones can only join as a prologue or epilogue. Savings are calibrated on the DeepSeek V4.1 fusions: removing about 1000 kernels saved 6.3 ms
(5.1 us of measured gap each plus about 40% of a tiny kernel's own time).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys

TINY_US = 10.0  # a kernel this short is mostly its own launch
LONG_US = 60.0  # a kernel this long is bandwidth-bound work that fusion will not make faster
TINY_SAVED = 0.4  # share of a tiny kernel's run time that disappears when it is folded into a neighbour
HOST_OPS = ("BatchStreamOp", "Memcpy", "__amd_rocclr", "hipMemcpy")


def norm_name(name: str) -> str:
    """A stable identity for a kernel: template arguments kept (the quantization type matters), the argument list dropped."""
    name = name.replace("(ggml_type)", "ggml_type_")
    name = re.sub(r"^void ", "", name)
    return re.sub(r"\(.*$", "", name)[:140]


def short(name: str, width: int = 34) -> str:
    name = name.replace("at::native::", "").replace("ggml_type_", "t")
    name = re.sub(r"<.*", "", name) if not name.startswith("mul_mat_vec_q") else name.replace("mul_mat_vec_q<", "mmvq<")
    return name[:width]


def load_kernels(path: str) -> list[dict]:
    events = json.load(open(path))["traceEvents"]
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    kernels.sort(key=lambda e: e["ts"])
    return [{"name": norm_name(e["name"]), "ts": e["ts"], "dur": e["dur"], "stream": e.get("tid"), "corr": e.get("args", {}).get("correlation")} for e in kernels]


def eager_sites(path: str) -> list[tuple[str, str]]:
    """``(normalized kernel name, "file(line): func <- caller")`` in launch order from an eager trace made with FT_TORCH_PROFILE_STACK=1."""
    events = json.load(open(path))["traceEvents"]
    frames, launches = collections.defaultdict(list), []
    for e in events:
        if e.get("ph") != "X":
            continue
        if e.get("cat") == "python_function":
            frames[e["tid"]].append((e["ts"], e["ts"] + e["dur"], 0, e["name"]))
        elif e.get("cat") == "cuda_runtime" and "Launch" in e["name"]:
            frames[e["tid"]].append((e["ts"], e["ts"] + e["dur"], 1, e["args"].get("correlation")))
    site_of = {}
    for items in frames.values():
        items.sort(key=lambda t: (t[0], -t[1], t[2]))
        stack = []
        for ts, te, kind, payload in items:
            while stack and stack[-1][1] <= ts:
                stack.pop()
            if kind == 0:
                stack.append((ts, te, payload))
            else:
                own = [f[2] for f in reversed(stack) if "freetoken" in f[2]]
                if own:
                    site_of[payload] = " <- ".join(re.sub(r"^.*/python/freetoken/", "", f) for f in own[:2])
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel"]
    kernels.sort(key=lambda e: e["ts"])
    return [(norm_name(e["name"]), site_of.get(e["args"].get("correlation"), "")) for e in kernels]


def is_barrier(kernel: dict, pattern: re.Pattern | None) -> bool:
    """A kernel small kernels cannot be folded into: a host operation, a long kernel, or one the user named (a library GEMV)."""
    name = kernel["name"]
    return any(h in name for h in HOST_OPS) or kernel["dur"] >= LONG_US or bool(pattern and pattern.search(name))


def mine(kernels: list[dict], steps: int, min_count: int, max_len: int, gap_cap_us: float = 40.0, barrier: re.Pattern | None | bool = False) -> list[dict]:
    """Repeated runs of consecutive kernels, priced and chosen greedily so that no kernel is counted in two chains.

    With ``barrier`` (a pattern or None) a run never contains a barrier kernel (see :func:`is_barrier`): what is mined is the segments
    between them, each reported with the barrier kernels that usually come just before and after it."""
    names = [k["name"] for k in kernels]
    blocked = [0]
    for k in kernels:
        blocked.append(blocked[-1] + (1 if barrier is not False and is_barrier(k, barrier) else 0))

    def clean(i, n):
        return blocked[i + n] - blocked[i] == 0
    gaps = [max(0.0, kernels[i + 1]["ts"] - (kernels[i]["ts"] + kernels[i]["dur"])) for i in range(len(kernels) - 1)] + [0.0]
    candidates = []
    for n in range(2, max_len + 1):
        counts = collections.Counter(tuple(names[i : i + n]) for i in range(len(names) - n + 1) if clean(i, n))
        for gram, c in counts.items():
            if c >= min_count:
                candidates.append((n, gram))
    # price every occurrence from its own measured gaps and durations
    positions = collections.defaultdict(list)
    wanted = {gram for _, gram in candidates}
    lengths = sorted({len(g) for g in wanted})
    for n in lengths:
        for i in range(len(names) - n + 1):
            gram = tuple(names[i : i + n])
            if gram in wanted and clean(i, n):
                positions[gram].append(i)

    def price(gram, i):
        n = len(gram)
        inner_gaps = sum(min(g, gap_cap_us) for g in gaps[i : i + n - 1])
        durs = [kernels[j]["dur"] for j in range(i, i + n)]
        tiny = sum(d for d in durs if d < TINY_US)
        biggest_tiny = max((d for d in durs if d < TINY_US), default=0.0)
        return inner_gaps + TINY_SAVED * (tiny - biggest_tiny)

    scored = []
    for gram, pos in positions.items():
        total = sum(price(gram, i) for i in pos)
        scored.append((total, gram, pos))
    scored.sort(key=lambda t: -t[0])
    taken = bytearray(len(names))
    chains = []
    for total, gram, pos in scored:
        n = len(gram)
        free = [i for i in pos if not any(taken[i : i + n])]
        # occurrences of one chain may not overlap each other either
        keep, last = [], -1
        for i in free:
            if i >= last:
                keep.append(i)
                last = i + n
        if len(keep) < min_count:
            continue
        for i in keep:
            taken[i : i + n] = b"\x01" * n
        durs = [[kernels[i + j]["dur"] for i in keep] for j in range(n)]
        saved = sum(price(gram, i) for i in keep) / 1000.0 / steps
        before = collections.Counter(names[i - 1] for i in keep if i > 0)
        after = collections.Counter(names[i + n] for i in keep if i + n < len(names))
        chains.append({
            "kernels": list(gram), "length": n, "before": before.most_common(1)[0][0] if before else "", "after": after.most_common(1)[0][0] if after else "", "count_per_step": len(keep) / steps, "saved_ms_per_step": saved,
            "mean_us": [statistics.fmean(d) for d in durs], "first_positions": keep[:3],
            "gap_us": statistics.fmean(sum(gaps[i : i + n - 1]) / max(1, n - 1) for i in keep),
        })
    chains.sort(key=lambda c: -c["saved_ms_per_step"])
    return chains


def flags(chain: dict) -> list[str]:
    out = []
    if any(h in k for k in chain["kernels"] for h in HOST_OPS):
        out.append("HOST-OP")
    if any(d >= LONG_US for d in chain["mean_us"]):
        out.append("HAS-LONG")
    if all(d < TINY_US for d in chain["mean_us"]):
        out.append("ALL-TINY")
    return out


def attribute(chains: list[dict], kernels: list[dict], eager: list[tuple[str, str]]) -> None:
    """Attach the Python lines the chain's kernels come from, by finding the same name sequence in the eager launch order."""
    names = [n for n, _ in eager]
    for chain in chains:
        gram = chain["kernels"]
        n = len(gram)
        votes = collections.Counter()
        for i in range(len(names) - n + 1):
            if names[i : i + n] == gram:
                votes[tuple(eager[i + j][1] for j in range(n))] += 1
        if votes:
            seq = votes.most_common(1)[0][0]
            chain["sites"] = [s for s in dict.fromkeys(seq) if s]  # distinct, in order
        else:
            by_name = collections.defaultdict(collections.Counter)
            for nm, site in eager:
                by_name[nm][site] += 1
            chain["sites"] = [s for s in dict.fromkeys(by_name[k].most_common(1)[0][0] for k in gram if k in by_name) if s]
            chain["sites_approximate"] = True


def launch_tax(kernels: list[dict], steps: int, top: int) -> list[tuple[str, float, float, float]]:
    """Kernels by the time their existence costs (a gap before each, plus their own time when tiny), for what is left after the chains."""
    by = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for i, k in enumerate(kernels[:-1]):
        gap = max(0.0, kernels[i + 1]["ts"] - (k["ts"] + k["dur"]))
        by[k["name"]][0] += 1
        by[k["name"]][1] += min(gap, 40.0)
        by[k["name"]][2] += k["dur"] if k["dur"] < TINY_US else 0.0
    rows = [(nm, c / steps, (g + TINY_SAVED * t) / 1000.0 / steps, g / max(c, 1)) for nm, (c, g, t) in by.items()]
    rows.sort(key=lambda r: -r[2])
    return rows[:top]


def report(chains: list[dict], kernels: list[dict], steps: int, top: int, fh, title: str = "repeated chains") -> None:
    span = (max(k["ts"] + k["dur"] for k in kernels) - kernels[0]["ts"]) / 1000.0 / steps
    busy = sum(k["dur"] for k in kernels) / 1000.0 / steps
    total = sum(c["saved_ms_per_step"] for c in chains)
    print(f"{len(kernels) / steps:.0f} kernels/step, step span {span:.1f} ms, kernel busy {busy:.1f} ms, idle {span - busy:.1f} ms", file=fh)
    print(f"{len(chains)} {title}; all of them fused would save about {total:.1f} ms/step ({100 * total / span:.0f}% of the step)\n", file=fh)
    cum = 0.0
    for rank, c in enumerate(chains[:top], 1):
        cum += c["saved_ms_per_step"]
        print(f"#{rank}  {c['length']} kernels x {c['count_per_step']:.0f}/step  saves ~{c['saved_ms_per_step']:.2f} ms/step ({100 * c['saved_ms_per_step'] / span:.1f}%, running {cum:.2f})  {' '.join(flags(c))}", file=fh)
        if c.get("before") or c.get("after"):
            print(f"     between  {short(c['before'], 26) or '-'}  and  {short(c['after'], 26) or '-'}", file=fh)
        print("     " + " -> ".join(f"{short(k, 28)}[{d:.0f}]" for k, d in zip(c["kernels"], c["mean_us"])), file=fh)
        for s in c.get("sites", [])[:3]:
            print(f"     at {s}{' (approximate)' if c.get('sites_approximate') else ''}", file=fh)
    print("\nlaunch tax by kernel name (gap after each + 40% of tiny run time), ms/step:", file=fh)
    for nm, per_step, ms, gap in launch_tax(kernels, steps, 12):
        print(f"  {ms:5.2f} ms  {per_step:6.0f}/step  gap {gap:4.1f} us  {short(nm, 60)}", file=fh)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("trace", help="Chrome trace of the graph-mode decode steps")
    p.add_argument("--steps", type=int, required=True, help="decode steps in the trace (FT_TORCH_PROFILE=N)")
    p.add_argument("--eager", help="Chrome trace of an eager run made with FT_TORCH_PROFILE_STACK=1, for source lines")
    p.add_argument("--min-count", type=int, default=None, help="fewest occurrences of a chain (default: the step count x 8)")
    p.add_argument("--max-len", type=int, default=16)
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--anchor", default=r"mul_mat_vec_q|Cijk_|fast_index_copy|_sparse_attn_packed|_indexer_logits",
                   help="regex of library or bandwidth-bound kernels that segments are cut at, besides host ops and kernels over 60 us")
    p.add_argument("--json", help="write the chains and segments as JSON")
    args = p.parse_args(argv)
    kernels = load_kernels(args.trace)
    min_count = args.min_count or args.steps * 8
    chains = mine(kernels, args.steps, min_count, args.max_len)
    segments = mine(kernels, args.steps, min_count, args.max_len, barrier=re.compile(args.anchor))
    if args.eager:
        sites = eager_sites(args.eager)
        attribute(chains[: args.top * 2], kernels, sites)
        attribute(segments[: args.top * 2], kernels, sites)
    print("=== segments between bandwidth-bound / library / host kernels (the units to fuse) ===", file=sys.stdout)
    report(segments, kernels, args.steps, args.top, sys.stdout, title="fusable segments")
    print("\n=== whole chains, anchors included ===", file=sys.stdout)
    report(chains, kernels, args.steps, min(args.top, 6), sys.stdout)
    if args.json:
        json.dump({"segments": segments, "chains": chains}, open(args.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
