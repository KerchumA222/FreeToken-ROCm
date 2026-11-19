# Sizing the packed GPU expert cache per width class (negative)

**Status:** measured and stopped. Reallocating the packed slot-cache regions by class does
not transfer: the best allocation fitted on one workload set cut transferred expert bytes
by 2.3% on the traces it was fitted to and **raised** them by 1.0% on held-out traces; the
reverse fit found no improving allocation at all. The predeclared bar was a 20% byte cut, so
no allocation policy was implemented. Measured 2026-10-30 on the RX 6800 (`gfx1030`), ROCm
7.14, Python 3.12, PyTorch 2.11, `Qwen3.8-Flash-Next-GSQ-RCO-Coder` IQ1_M with the 512-expert MTP
sidecar.

Two opt-in tools came out of it and are kept: `FT_CACHE_TRACE` and
[`benchmarks/replay_expert_alloc.py`](../../benchmarks/replay_expert_alloc.py).

## Question

`FT_GPU_PACK=1` gives each width class its own region in one byte arena per bank, sized so
every layer gets the same number of slots (`offload_cache._alloc_slot_caches`). That is the
right split if every layer is equally popular. Routing is not uniform per layer, so the
question was whether measured routes justify moving bytes between class regions - before
attempting anything riskier such as variable-size slots.

## Method

`FT_CACHE_TRACE=<path>` records, at `ensure_experts`, the ids the cache is about to serve
(post-bias), the hit mask the live cache produced, the width class, and per-expert bytes;
prefill double-buffer invalidations are recorded too. This is not `FT_ROUTE_TRACE`: that
runs before the resident bias and never sees cache outcomes.

The replay tool holds the two per-bank arenas fixed (in bytes, as allocated), requires the
prefill need per bank to stay satisfiable, replays exact LRU semantics, and searches counts
on a fine grid (multiples of 8 slots) with both a pairwise best-improving swap and a global
Lagrangian sweep over the separable per-class miss curves. Plain and MTP runs auto-size
different budgets, so both are normalised to the smaller arena and the current
equal-slots-per-layer policy is recomputed at that budget.

Traces were captured eager (`--no-graph`), which is the only place the Python hook runs;
per-layer host sync makes the capture ~3x slower than serving, so only the byte/cache
statistics are used, never the capture throughput.

## Replay validation

The replay must reproduce the captured hit masks, or its candidate ranking is worthless.

| trace | calls | hit masks wrong | rate |
|---|---:|---:|---:|
| plain, 256 decode | 24,480 | 16 | 0.07% |
| MTP, 256 decode | 7,824 | 48 | 0.61% |
| plain, 128 decode after ~32k prompt | 12,192 | 5 | 0.04% |
| MTP, 128 decode after ~32k prompt | 3,936 | 47 | 1.19% |

The residual is understood, not noise: prefill fills the two double buffers on device and
those insertions are not traced. The final chunk's buffer residents (a few hundred ids -
the last recorded invalidations hold 301 and 317) stay in `slot_for_id` for the whole decode,
so the replay predicts a miss where the live cache hits. Example: plain trace, forward 256,
layer 40, expert 49 - actual hit, no insertion ever recorded for that id. The artifact makes
the *baseline* look slightly worse than it is, i.e. it is biased in favour of any candidate,
and it is still smaller than 1.2% of calls.

## Result

Base budget (both traces normalised to the MTP arena): 3,113 slots in
`[3769779200, 2600755200]` bytes, counts `[64, 584, 909, 974, 64, 194, 324]`.
Transferred bytes at the baseline: 46.03 GB over the two short traces, 33.65 GB over the two
long ones (each a cold cache over 48 layers x 10 experts per step).

| fitted on | searched allocation | train | holdout |
|---|---|---|---|
| short traces | no improving allocation found | 0.00% | 0.00% |
| long traces | `[64, 520, 968, 974, 72, 192, 328]` | **2.33% cut** | **0.97% worse** |
| long traces, slots capped | `[64, 520, 960, 974, 72, 194, 328]` | 2.09% cut | 1.11% worse |

The one allocation that helps in-sample trades wide-class slots for narrow-class slots
(class 1 down 64, class 2 up 59, plus small moves). It does not survive the prompt-length
change: the same eight classes sorted the other way round lose on the short traces. The
2.33% is 0.79 GB over 256 generated tokens, about 0.11 ms/token if PCIe copies were fully
serialised at 27 GB/s - roughly 0.4% of a 27 ms token, and negative once held out.

An earlier smoke trace (32 decode steps, at the larger plain budget) had shown a 1.1% cut;
that is the same in-sample-only effect, and it does not reproduce.

## Why equal slots per layer is already right

Per-layer miss rate at the baseline on the plain trace is 1.3% to 8.3% (mean 4.5%), so
layers are not equally popular - but capacity is already proportional to class width, and
what the search can move is only the split *between* width classes. Around the base counts
the marginal value of a slot is 6.8x to 16x its byte cost, i.e. the cache is far from
saturated everywhere, and the classes are within a factor of 2.4 of each other. That leaves
no free lunch: any swap that pays for itself in one direction costs more in the other.

Concretely, on the two short traces, +8 slots is worth -126 MB (class 1), -263 MB (class 2),
-239 MB (class 3) and -196 MB (class 6) of transferred bytes, at a cost of 12-19 MB of arena
each. But the curve is steeper *below* the base count than above it (class 1: -8 slots costs
+280 MB), so every single swap away from the base loses, in both directions. That notch sits
exactly at the capacity the trace was recorded at: the trace is endogenous, its LRU state and
its resident-biased routing were produced by these very counts, which is also why the
out-of-sample direction reverses instead of merely flattening.

## Decision

Predeclared bar: a held-out reduction of transferred bytes of about 20% (order 0.16-0.65
ms/token depending on whether the measured 0.8 ms/token exposed copy time or a serialised
27 GB/s model is used), with the per-bank arenas unchanged and no slot-count increase.
Best observed held-out change: -1.0%. Nothing was implemented, no policy flag was added, and
no end-to-end TG or quality run was warranted - a 0-2% byte change is 0.01-0.07 ms/token,
below the ~1-2% TG repeatability of this box.

The per-class split stays as it is. If this is revisited, the thing to attack is not the
split between classes but the fact that all layers share one LRU per class region: a
per-layer split (variable-size regions, the risky option this was meant to rule out) would
have to beat a curve that is already locally flat, and would inherit the same endogeneity.

## Limitations

- One checkpoint (7 width classes, 48 layers, top-10 of 256), one GPU, one prompt family.
- Fixed-route replay: ids do not change when the allocation does. Resident-biased routing
  (`FT_ROUTE_BIAS=0.8`) would reinforce whatever allocation is live, so on-policy gains
  could exceed the replay's, but not by the order of magnitude the bar required.
- The replay models copy *bytes*, not overlap; the 27 GB/s figure is a serialised upper
  bound and the profiled exposed cost is 0.8 ms/token.
- Traces are eager; graph replay never reaches the hook.
- The MTP traces include verify forwards, whose per-call id sets are wider; they are kept
  separate in the table rather than mixed into one number.

## Reproduce

Capture (RX 6800 box, from the checkout that has these changes synced):

```bash
/tmp/coder-arm.sh trace-plain-short BIAS=0.8 KV=131072 MEMR=0.96 HOST_SLOTS=9500 RUNS=1 \
  DECODE=256 FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1 FT_PREFETCH= \
  FT_VERIFY_BUDGET= FT_CACHE_TRACE=/tmp/ft-pack-bench/trace-plain-short.jsonl \
  EXTRA_ARGS=--no-graph

/tmp/coder-arm.sh trace-plain-long BIAS=0.8 KV=131072 MEMR=0.96 HOST_SLOTS=9500 RUNS=1 \
  DECODE=128 PROMPT_REPEATS=512 FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1 \
  FT_PREFETCH= FT_VERIFY_BUDGET= \
  FT_CACHE_TRACE=/tmp/ft-pack-bench/trace-plain-long.jsonl EXTRA_ARGS=--no-graph
```

MTP adds `FT_SPEC_DEPTH=3 FT_SPEC_ADAPT=0` and
`EXTRA_ARGS="--no-graph --speculative-draft-tokens 3 --speculative-draft-path $D"`.

Replay (CPU only, repo root):

```bash
python3 benchmarks/replay_expert_alloc.py \
  /tmp/opencode/trace-plain-short.jsonl /tmp/opencode/trace-mtp-short.jsonl \
  --holdout /tmp/opencode/trace-plain-long.jsonl /tmp/opencode/trace-mtp-long.jsonl \
  --max-mismatch-rate 0.02 --out /tmp/opencode/alloc-report-short-to-long.json

python3 benchmarks/replay_expert_alloc.py \
  /tmp/opencode/trace-plain-long.jsonl /tmp/opencode/trace-mtp-long.jsonl \
  --holdout /tmp/opencode/trace-plain-short.jsonl /tmp/opencode/trace-mtp-short.jsonl \
  --max-mismatch-rate 0.02 --out /tmp/opencode/alloc-report-long-to-short.json
```

Reports: `/tmp/opencode/alloc-report-short-to-long.json`,
`/tmp/opencode/alloc-report-long-to-short.json`; traces `trace-{plain,mtp}-{short,long}.jsonl`
in the same directory. Capture throughput, for the record only: 10.1/10.0 tok/s plain,
26.6/25.5 tok/s MTP (eager, traced), greedy sha1 `909b044266eb` / `9e109719683f` /
`b8281e626292` / `50c68dc654d5`.
