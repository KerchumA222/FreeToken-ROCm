"""Attribute GPU idle time in a torch profiler Chrome trace (FT_TORCH_PROFILE_TRACE): how much of a decode step is gaps between
kernels, and which kernels they sit next to.

Usage: python benchmarks/trace_gaps.py TRACE.json [STEPS]
"""
import collections
import json
import sys

trace = json.load(open(sys.argv[1]))
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
events = trace["traceEvents"] if isinstance(trace, dict) else trace
GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation"}
gpu = [e for e in events if e.get("ph") == "X" and e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}]
cats = collections.Counter(e.get("cat") for e in events if e.get("ph") == "X")
print("event categories:", dict(cats.most_common(12)))
gpu.sort(key=lambda e: e["ts"])
print(f"gpu events: {len(gpu)}  streams: {sorted({e.get('tid') for e in gpu})}")

t0, t1 = gpu[0]["ts"], max(e["ts"] + e["dur"] for e in gpu)
span = t1 - t0
# union of busy intervals over all streams
busy, cur_s, cur_e = 0.0, None, None
gaps = []  # (gap_us, prev_event, next_event)
prev = None
for e in gpu:
    s, d = e["ts"], e["dur"]
    if cur_e is None:
        cur_s, cur_e, prev = s, s + d, e
        continue
    if s > cur_e:
        busy += cur_e - cur_s
        gaps.append((s - cur_e, prev, e))
        cur_s, cur_e, prev = s, s + d, e
    elif s + d > cur_e:
        cur_e, prev = s + d, e
busy += cur_e - cur_s
print(f"span {span / 1000:.1f} ms  busy {busy / 1000:.1f} ms  idle {(span - busy) / 1000:.1f} ms  (per step: span {span / 1000 / steps:.1f}, busy {busy / 1000 / steps:.1f})")

big = [g for g in gaps if g[0] > 3000]
print(f"gaps > 3 ms (step boundaries / host waits): {len(big)}, total {sum(g[0] for g in big) / 1000:.1f} ms")
for g in big[:12]:
    print(f"  {g[0] / 1000:7.2f} ms  after {g[1]['name'][:50]}  before {g[2]['name'][:50]}")
small = [g for g in gaps if g[0] <= 3000]
print(f"small gaps: {len(small)}, total {sum(g[0] for g in small) / 1000:.1f} ms ({sum(g[0] for g in small) / 1000 / steps:.1f} ms/step), mean {sum(g[0] for g in small) / max(1, len(small)):.1f} us")

hist = collections.Counter()
for g in small:
    b = "<2us" if g[0] < 2 else "2-5us" if g[0] < 5 else "5-10us" if g[0] < 10 else "10-50us" if g[0] < 50 else "50-300us" if g[0] < 300 else ">300us"
    hist[b] += g[0]
print("small-gap time by size bucket (ms):", {k: round(v / 1000, 1) for k, v in hist.items()})


def short(n):
    return n.split("(")[0][:60]


by_next = collections.defaultdict(lambda: [0, 0.0])
by_prev = collections.defaultdict(lambda: [0, 0.0])
for gap, a, b in gaps:
    if gap > 3000:
        continue
    by_next[short(b["name"])][0] += 1
    by_next[short(b["name"])][1] += gap
    by_prev[short(a["name"])][0] += 1
    by_prev[short(a["name"])][1] += gap
for title, d in (("idle time BEFORE a kernel (waiting to launch it)", by_next), ("idle time AFTER a kernel", by_prev)):
    print(f"\n{title}, ms per step:")
    for k, (n, t) in sorted(d.items(), key=lambda kv: -kv[1][1])[:14]:
        print(f"  {t / 1000 / steps:6.2f} ms  n/step={n / steps:6.1f}  mean={t / n:6.1f} us  {k}")

# busy time by kernel
kt = collections.defaultdict(lambda: [0, 0.0])
for e in gpu:
    kt[short(e["name"])][0] += 1
    kt[short(e["name"])][1] += e["dur"]
print("\nbusiest kernels (ms/step, calls/step, mean us):")
for k, (n, t) in sorted(kt.items(), key=lambda kv: -kv[1][1])[:20]:
    print(f"  {t / 1000 / steps:6.2f} ms  n/step={n / steps:6.1f}  mean={t / n:7.1f} us  {k}")

# small-kernel population: the launch-overhead candidates
tiny = [e for e in gpu if e["dur"] < 10]
print(f"\nkernels shorter than 10 us: {len(tiny) / steps:.0f}/step, {sum(e['dur'] for e in tiny) / 1000 / steps:.2f} ms/step of {len(gpu) / steps:.0f} kernels/step")
