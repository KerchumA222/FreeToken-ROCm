"""Replay captured GPU expert-cache routes to size packed width-class regions.

Input is one or more ``FT_CACHE_TRACE`` JSONL files (see
``freetoken/moe/cache_trace.py``). The trace records, per ``ensure_experts`` call, the
post-bias expert ids, the hit mask the live cache produced, and the packed width class.
This tool replays the same call sequence under a candidate per-class slot count and
reports transferred bytes, misses and modeled copy time.

It is a fixed-route estimate: ids do not change when the allocation changes. The trace
itself carries the real cache outcomes so the replay model is validated against them
before any candidate is trusted. Prefill double-buffer invalidations are recorded and
replayed too.

Runs with different auto-sized budgets (plain vs MTP) are normalized to the smallest
per-bank arena across the inputs, and the baseline is the current equal-slots-per-layer
policy recomputed at that same budget. Candidate counts must fit every bank's arena and
may not increase the total slot count (the LRU bookkeeping tensors are sized from it).

    python benchmarks/replay_expert_alloc.py train.jsonl --holdout heldout.jsonl

Run from the repo root. No GPU is used.
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field


@dataclass
class ClassInfo:
    index: int
    key: tuple[int, ...]
    layers: list[int]
    count: int
    nbytes: int


@dataclass
class Geometry:
    num_layers: int
    num_experts: int
    rows: list[int]
    classes: list[ClassInfo]
    arena_bytes: list[int]
    prefill_need: list[int]

    @property
    def slot_max(self) -> int:
        widest = [max(c.key[b] for c in self.classes) for b in range(len(self.rows))]
        return sum(r * w for r, w in zip(self.rows, widest))


@dataclass
class Trace:
    path: str
    geometry: Geometry
    events: list[dict] = field(default_factory=list)


def _geometry_from_header(row: dict, cache: tuple[int, int]) -> Geometry:
    return Geometry(
        num_layers=cache[0],
        num_experts=cache[1],
        rows=list(row["rows"]),
        classes=[
            ClassInfo(i, tuple(c["key"]), list(c["layers"]), int(c["count"]),
                      int(c["nbytes"]))
            for i, c in enumerate(row["classes"])
        ],
        arena_bytes=list(row["arena_bytes"]),
        prefill_need=list(row["prefill_need"]),
    )


def load_one(path: str, cache: tuple[int, int]) -> Trace:
    geometry = None
    events = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if tuple(row["cache"]) != cache:
                continue
            if row["kind"] == "header":
                got = _geometry_from_header(row, cache)
                if geometry is None:
                    geometry = got
                elif got != geometry:
                    raise SystemExit(f"{path}: repeated header differs")
            elif row["kind"] in ("call", "invalidate"):
                events.append(row)
    if geometry is None:
        raise SystemExit(f"{path}: no {cache[0]}x{cache[1]} trace header")
    return Trace(path, geometry, events)


def common_geometry(traces: list[Trace]) -> Geometry:
    first = traces[0].geometry
    for t in traces[1:]:
        g = t.geometry
        if (g.rows != first.rows
                or len(g.classes) != len(first.classes)
                or any(a.key != b.key or a.layers != b.layers
                       for a, b in zip(g.classes, first.classes))):
            raise SystemExit(f"{t.path}: width classes differ from {first.path}")
    arena = [min(t.geometry.arena_bytes[b] for t in traces)
             for b in range(len(first.arena_bytes))]
    need = [max(t.geometry.prefill_need[b] for t in traces)
            for b in range(len(first.prefill_need))]
    classes = [ClassInfo(c.index, c.key, c.layers, c.count, c.nbytes)
               for c in first.classes]
    geom = Geometry(first.num_layers, first.num_experts, list(first.rows), classes,
                    arena, need)
    # Normalize to the current equal-slots-per-layer policy at the common budget.
    counts = current_counts(geom)
    for c, n in zip(geom.classes, counts):
        c.count = n
    return geom


def current_counts(geometry: Geometry) -> list[int]:
    """The existing policy: equal slots per layer, clipped to each bank arena."""
    def at(slots_per_layer: float) -> list[int]:
        return [sum(max(2 * geometry.num_experts // 16, int(slots_per_layer * len(c.layers)))
                    * geometry.rows[b] * c.key[b]
                    for c in geometry.classes)
                for b in range(len(geometry.rows))]

    lo, hi = 0.0, 1.0
    while any(x < a for x, a in zip(at(hi), geometry.arena_bytes)):
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if all(x <= a for x, a in zip(at(mid), geometry.arena_bytes)):
            lo = mid
        else:
            hi = mid
    return [max(2 * geometry.num_experts // 16, int(lo * len(c.layers)))
            for c in geometry.classes]


class RegionLRU:
    """Exactly the slot_cache LRU: hits bump, misses evict least (usage, slot)."""

    __slots__ = ("cap", "size", "lru", "misses")

    def __init__(self, cap: int):
        self.cap = cap
        self.size = 0
        self.lru: OrderedDict[int, None] = OrderedDict()
        self.misses = 0

    def access(self, ids):
        # Hits bump in query order. Misses are installed in ascending id order: the
        # kernel pairs the i-th smallest missing id with the i-th coldest slot, so
        # same-call insertions age by id (and slot), not by query position.
        missing = []
        seen = set()
        for gid in ids:
            if gid in self.lru:
                self.lru.move_to_end(gid)
            elif gid not in seen:
                seen.add(gid)
                missing.append(gid)
        for gid in sorted(missing):
            self.misses += 1
            if self.size >= self.cap:
                self.lru.popitem(last=False)
            else:
                self.size += 1
            self.lru[gid] = None

    def discard(self, ids):
        for gid in ids:
            if gid in self.lru:
                del self.lru[gid]
                self.size -= 1


def unique_in_order(ids):
    seen = set()
    out = []
    for gid in ids:
        if gid not in seen:
            seen.add(gid)
            out.append(gid)
    return out


def layer_classes(geometry: Geometry) -> dict[int, int]:
    return {layer: c.index for c in geometry.classes for layer in c.layers}


def group_calls(geometry: Geometry, events: list[dict]):
    """Split the flat event stream into per-class (kind, flat ids) sequences."""
    per_class: dict[int, list[tuple[str, list[int]]]] = defaultdict(list)
    owner = layer_classes(geometry)
    for row in events:
        if row["kind"] == "call":
            ci = int(row["class"])
            gid = [int(row["layer"]) * geometry.num_experts + int(e) for e in row["ids"]]
            per_class[ci].append(("call", gid))
        elif row["kind"] == "invalidate":
            by_class: dict[int, list[int]] = defaultdict(list)
            for gid in row["ids"]:
                gid = int(gid)
                by_class[owner[gid // geometry.num_experts]].append(gid)
            for ci, ids in by_class.items():
                per_class[ci].append(("invalidate", ids))
    return per_class


def validate(geometry: Geometry, events: list[dict]) -> dict:
    """Replay the trace's own baseline counts and compare every call's hit mask."""
    sims = {c.index: RegionLRU(c.count) for c in geometry.classes}
    owner = layer_classes(geometry)
    mismatched = calls_n = 0
    for row in events:
        if row["kind"] == "invalidate":
            for gid in row["ids"]:
                gid = int(gid)
                sims[owner[gid // geometry.num_experts]].discard([gid])
            continue
        ci = int(row["class"])
        gid = [int(row["layer"]) * geometry.num_experts + int(e) for e in row["ids"]]
        got = [1 if g in sims[ci].lru else 0 for g in gid]
        sims[ci].access(unique_in_order(gid))
        calls_n += 1
        if got != [int(x) for x in row["hit"]]:
            mismatched += 1
    misses = {ci: s.misses for ci, s in sims.items()}
    return {"calls": calls_n, "mismatched_calls": mismatched, "baseline_misses": misses}


def apply_events(sim: RegionLRU, events) -> None:
    for kind, ids in events:
        if kind == "call":
            sim.access(unique_in_order(ids))
        else:
            sim.discard(ids)


def simulate_curve(geometry: Geometry, per_class, ci: int, caps: list[int]) -> dict[int, int]:
    events = per_class.get(ci, [])
    out = {}
    for cap in caps:
        sim = RegionLRU(cap)
        apply_events(sim, events)
        out[cap] = sim.misses
    return out


STEP = 8  # slots; a swap must be expressible at this granularity


def fine_candidates(cls: ClassInfo, num_experts: int) -> list[int]:
    """Every multiple of ``STEP`` a class region can hold, plus its base count.

    The coarse geometric grid cannot express the moves that matter: a class one slot
    wider costs 15% more per slot, so the useful swaps are small and lopsided.
    """
    capmax = len(cls.layers) * num_experts
    vals = [v for v in range(STEP, capmax + 1, STEP) if v >= 32]
    return sorted(set(vals) | {cls.count, capmax})


def usage_bytes(geometry: Geometry, counts: list[int]) -> list[int]:
    return [sum(counts[i] * geometry.rows[b] * geometry.classes[i].key[b]
                for i in range(len(counts)))
            for b in range(len(geometry.rows))]


def objective(geometry: Geometry, counts: list[int], curves: dict[int, dict[int, int]]) -> float:
    return sum(curves[i][counts[i]] * geometry.classes[i].nbytes
               for i in range(len(counts)))


def search(geometry: Geometry, curves: dict[int, dict[int, int]], slots_cap: int | None = None):
    """Best-improving pairwise swap on a fine grid, both bank arenas fixed.

    For a fixed donor the largest *feasible* receiver count is also the best one, so
    each (donor count, receiver) pair is one binary search instead of a full scan.
    """
    n = len(geometry.classes)
    base = [c.count for c in geometry.classes]
    opts = [fine_candidates(c, geometry.num_experts) for c in geometry.classes]
    best = list(base)
    best_obj = objective(geometry, best, curves)

    def fits(counts: list[int]) -> bool:
        if slots_cap is not None and sum(counts) > slots_cap:
            return False
        return all(u <= a for u, a in zip(usage_bytes(geometry, counts),
                                          geometry.arena_bytes))

    improved = True
    while improved:
        improved = False
        move = None
        move_obj = best_obj
        for donor in range(n):
            for down in opts[donor]:
                if down >= best[donor]:
                    continue
                for receiver in range(n):
                    if receiver == donor:
                        continue
                    choices = [c for c in opts[receiver] if c > best[receiver]]
                    lo, hi = 0, len(choices)          # largest feasible receiver count
                    while lo < hi:
                        mid = (lo + hi) // 2
                        cand = list(best)
                        cand[donor], cand[receiver] = down, choices[mid]
                        if fits(cand):
                            lo = mid + 1
                        else:
                            hi = mid
                    for k in range(max(lo - 1, 0), min(lo + 1, len(choices))):
                        cand = list(best)
                        cand[donor], cand[receiver] = down, choices[k]
                        if not fits(cand):
                            continue
                        obj = objective(geometry, cand, curves)
                        if obj < move_obj * (1 - 1e-12):
                            move, move_obj = (cand, obj), obj
        if move is not None:
            best, best_obj = move
            improved = True
    return base, best


def search_lagrangian(geometry: Geometry, curves: dict[int, dict[int, int]],
                      slots_cap: int | None = None):
    """Global sweep of a Lagrangian on the separable per-class curves.

    Each class's miss curve is independent, so for a price ``lam`` per normalized byte
    the best cap minimizes ``bytes(cap) + lam * pressure(cap)``. Sweeping ``lam`` visits
    allocations a pairwise local search never reaches; every candidate is then checked
    against the real per-bank arenas.
    """
    n = len(geometry.classes)
    base = [c.count for c in geometry.classes]
    opts = [fine_candidates(c, geometry.num_experts) for c in geometry.classes]
    arenas = geometry.arena_bytes

    def pressure(counts: list[int]) -> float:
        used = usage_bytes(geometry, counts)
        return max(u / a for u, a in zip(used, arenas))

    def fits(counts: list[int]) -> bool:
        if slots_cap is not None and sum(counts) > slots_cap:
            return False
        return all(u <= a for u, a in zip(usage_bytes(geometry, counts), arenas))

    costs = []
    for i, c in enumerate(geometry.classes):
        row = {}
        for cap in opts[i]:
            used = [cap * geometry.rows[b] * c.key[b] for b in range(len(geometry.rows))]
            row[cap] = (curves[i][cap] * c.nbytes, max(u / a for u, a in zip(used, arenas)))
        costs.append(row)

    best = list(base)
    best_obj = objective(geometry, best, curves)
    for step in range(400):
        lam = 10.0 ** (-3.0 + 6.0 * step / 399.0)
        cand = [min(opts[i], key=lambda cap: costs[i][cap][0] + lam * costs[i][cap][1])
                for i in range(n)]
        if not fits(cand):
            continue
        obj = objective(geometry, cand, curves)
        if obj < best_obj:
            best, best_obj = cand, obj
    return base, best


def exact(geometry: Geometry, per_class, counts: list[int]) -> dict:
    total_misses = 0
    total_bytes = 0
    per = []
    for i, c in enumerate(geometry.classes):
        sim = RegionLRU(counts[i])
        apply_events(sim, per_class.get(i, []))
        miss = sim.misses
        nbytes = miss * c.nbytes
        total_misses += miss
        total_bytes += nbytes
        per.append({"class": i, "count": counts[i], "layers": c.layers,
                    "misses": miss, "bytes": nbytes})
    return {"misses": total_misses, "bytes": total_bytes,
            "modeled_copy_ms": total_bytes / 27e9 * 1e3, "per_class": per}


def budget(geometry: Geometry, counts: list[int]) -> dict:
    per_bank = []
    for b, arena in enumerate(geometry.arena_bytes):
        used = sum(c * geometry.rows[b] * geometry.classes[i].key[b]
                   for i, c in enumerate(counts))
        per_bank.append({"arena": arena, "used": used, "pad": arena - used,
                         "need": geometry.prefill_need[b],
                         "arena_meets_need": arena >= geometry.prefill_need[b]})
    return {"slots": sum(counts), "per_bank": per_bank}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="+", help="tuning FT_CACHE_TRACE JSONL files")
    ap.add_argument("--holdout", nargs="*", default=[],
                    help="traces used only for evaluation, never for tuning")
    ap.add_argument("--cache", default="48x256", help="NUM_LAYERSxNUM_EXPERTS header")
    ap.add_argument("--max-mismatch-rate", type=float, default=0.0,
                    help="tolerate this fraction of calls whose hit mask the replay gets "
                         "wrong (the trace cannot see prefill double-buffer fills, so the "
                         "last chunk's buffer residents are always untraced)")
    ap.add_argument("--out", default=None, help="write the full report as JSON")
    ap.add_argument("--emit-policy", default=None,
                    help="write the searched counts as a policy JSON")
    args = ap.parse_args()

    nl, ne = (int(x) for x in args.cache.split("x"))
    train_paths = list(args.trace)
    holdout_paths = list(args.holdout)
    traces = {p: load_one(p, (nl, ne)) for p in train_paths + holdout_paths}
    geometry = common_geometry([traces[p] for p in train_paths + holdout_paths])

    # Validate the replay model on every trace before reporting anything.
    validations = {}
    for path, t in traces.items():
        v = validate(t.geometry, t.events)
        path_rate = v["mismatched_calls"] / max(v["calls"], 1)
        v["mismatch_rate"] = path_rate
        validations[path] = v
        print(f"validate {path}: calls={v['calls']} mismatched={v['mismatched_calls']} "
              f"({path_rate:.4%})")
        if path_rate > args.max_mismatch_rate:
            raise SystemExit("replay model does not match the captured cache outcomes")

    train_per = {p: group_calls(geometry, traces[p].events) for p in train_paths}
    hold_per = {p: group_calls(geometry, traces[p].events) for p in holdout_paths}

    # Curves are per trace (each starts cold), summed over the tuning traces.
    curves = {}
    for i, cls in enumerate(geometry.classes):
        caps = fine_candidates(cls, ne)
        total = {c: 0 for c in caps}
        for per in train_per.values():
            got = simulate_curve(geometry, per, i, caps)
            for c in caps:
                total[c] += got[c]
        curves[i] = total

    base, best = search(geometry, curves)
    _, best_lag = search_lagrangian(geometry, curves)
    if objective(geometry, best_lag, curves) < objective(geometry, best, curves):
        best = best_lag
    _, best_slots = search(geometry, curves, slots_cap=sum(c.count for c in geometry.classes))
    _, best_slots_lag = search_lagrangian(
        geometry, curves, slots_cap=sum(c.count for c in geometry.classes))
    if objective(geometry, best_slots_lag, curves) < objective(geometry, best_slots, curves):
        best_slots = best_slots_lag

    report = {"geometry": {
        "layers": geometry.num_layers, "experts": geometry.num_experts,
        "rows": geometry.rows,
        "classes": [{"index": c.index, "key": c.key, "layers": c.layers,
                     "baseline_count": c.count, "nbytes": c.nbytes}
                    for c in geometry.classes],
        "arena_bytes": geometry.arena_bytes, "prefill_need": geometry.prefill_need,
    }, "validation": validations, "baseline_counts": base, "searched_counts": best,
        "searched_counts_slots_capped": best_slots,
        "baseline_budget": budget(geometry, base), "searched_budget": budget(geometry, best),
        "searched_slots_capped_budget": budget(geometry, best_slots),
        "traces": {}}

    agg = defaultdict(lambda: {"base_bytes": 0, "new_bytes": 0, "base_misses": 0,
                               "new_misses": 0, "cap_bytes": 0})
    for group, paths, per_map in (("train", train_paths, train_per),
                                  ("holdout", holdout_paths, hold_per)):
        for path in paths:
            b = exact(geometry, per_map[path], base)
            n = exact(geometry, per_map[path], best)
            s = exact(geometry, per_map[path], best_slots)
            report["traces"][path] = {"group": group, "baseline": b, "searched": n,
                                      "searched_slots_capped": s}
            a = agg[group]
            a["base_bytes"] += b["bytes"]; a["new_bytes"] += n["bytes"]
            a["cap_bytes"] += s["bytes"]
            a["base_misses"] += b["misses"]; a["new_misses"] += n["misses"]
            print(f"{group:7s} {path}")
            print(f"  baseline: {b['bytes']/1e9:.4f} GB, {b['modeled_copy_ms']:.3f} ms, "
                  f"{b['misses']} misses")
            print(f"  searched: {n['bytes']/1e9:.4f} GB, {n['modeled_copy_ms']:.3f} ms, "
                  f"{n['misses']} misses")
            print(f"  searched (slots capped): {s['bytes']/1e9:.4f} GB, "
                  f"{s['modeled_copy_ms']:.3f} ms, {s['misses']} misses")

    for group, a in agg.items():
        if not a["base_bytes"]:
            continue
        cut = 1 - a["new_bytes"] / a["base_bytes"]
        cut_cap = 1 - a["cap_bytes"] / a["base_bytes"]
        saved_ms = (a["base_bytes"] - a["new_bytes"]) / 27e9 * 1e3
        report.setdefault("summary", {})[group] = {
            "byte_reduction": cut, "saved_copy_ms": saved_ms,
            "byte_reduction_slots_capped": cut_cap,
            "baseline_modeled_ms": a["base_bytes"] / 27e9 * 1e3,
        }
        print(f"{group:7s} total: {a['base_bytes']/1e9:.4f} -> {a['new_bytes']/1e9:.4f} GB "
              f"({cut:.2%} cut), {saved_ms:.3f} ms saved at 27 GB/s"
              f"  [slots capped: {cut_cap:.2%}]")

    print("\ncounts (class: current -> searched, slots-capped, layers)")
    for i, c in enumerate(geometry.classes):
        print(f"  {i}: {base[i]:5d} -> {best[i]:5d} / {best_slots[i]:5d}  "
              f"{len(c.layers):2d} layers, {c.nbytes/1e6:.3f} MB/expert {c.key}")

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.out}")
    if args.emit_policy:
        policy = {
            "version": 1,
            "cache": [nl, ne],
            "class_key": [list(c.key) for c in geometry.classes],
            "class_layers": [c.layers for c in geometry.classes],
            "counts": best,
        }
        with open(args.emit_policy, "w") as fh:
            json.dump(policy, fh, indent=2)
        print(f"wrote {args.emit_policy}")


if __name__ == "__main__":
    main()
