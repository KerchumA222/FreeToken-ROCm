# Gather launch geometry for packed expert rows

The decode expert copy (`copy_missing`) is one fused multi-bank gather per MoE layer:
it reads the missing rows out of the pinned host tier over PCIe and writes them into the
packed GPU slot arena. This experiment asked whether its launch geometry - threads per
block and blocks per bank - is leaving throughput on the table at the shapes the model
actually produces, including MTP verify rows.

It is not. At production buffer sizes the gather already runs at the pinned-copy (DMA)
rate for its per-launch byte counts, and the best geometry in the grid is ~1-3% faster
on the captured workload (1.25% on the combined tight run). The declared gate was a 10% standalone copy-time improvement
before any full-model A/B, so the experiment stops here: no candidate kernel change and no
default change.

Measured on the RX 6800 (gfx1030), ROCm 7.14.1, `Qwen3.8-Flash-Next-GSQ-RCO-Coder`
IQ1_M with the IQ2XSIQ4NL MTP sidecar.

## Dispatch audit

Decode (`OffloadMoeCache.copy_missing`, fused path when `_copy_fused_ok`):

```
fast_index_copy_multi_jit(dst_ptrs, src_ptrs, feat_bytes,
                          evict_slots, src_indices, num_indices,
                          copy_bytes=..., src_stride=..., num_threads=1024,
                          blocks_per_bank=8)
```

One launch per layer covers every bank (grid = `blocks_per_bank * banks`), with the bank
chosen per 16-byte unit by dividing the unit index by the bank's unit count.
`kernel/csrc/jit/fast_index_copy.cuh` -> `fast_index_copy_multi` is a grid-stride loop of
16-byte vector copies; the only per-unit cost besides the copy is that integer divide.

Prefill has three different callers, two of which are gathers:

| caller | geometry | notes |
| --- | --- | --- |
| `_enqueue_tier_fill` packed hit | `1024 x 8` (defaults) | host-tier hit rows into the prefill buffer |
| `_enqueue_tier_fill` GPU tier -> buffer | `blocks_per_bank=64` | already a wider grid |
| `copy_missing` decode | `1024 x 8` | 55% of launches move zero rows |

The bank layout is 2 banks (`gate_up`, `down`) and 7 width classes, so a layer's slots are
one row of 1.51-2.66 MB (decimal) split across the two banks. Every class region is
`256 experts * layer count` rows inside one arena: 3.64 + 2.51 GiB in the plain capture and
3.51 + 2.42 GiB with the MTP draft cache resident. The packed host tier holds all 12288
experts, 23.42 GiB, in exactly these class regions (see
`expert-copy-geometry-plans.txt`).

## Plan capture

`python/freetoken/moe/copy_plan_trace.py` (new, `FT_COPY_PLAN_TRACE=<path>`,
`FT_COPY_PLAN_TRACE_MAX_CALLS`) records, per real launch, the static per-layer geometry
(slot stride, payload bytes, host row stride, bank base pointers, class membership) and the
`dst`/`src` index lists plus the device-side miss count. Recording requires a readback, so it
runs only in eager decode (`--no-graph`); it refuses to record while a stream capture is
active.

Eager capture is still the right source: under graph replay the Python path never runs, but
the plan itself is produced by the device-side LRU kernel from the same routing, so the
plans are the ones a captured graph replays. The eager runs' throughput numbers are not used
anywhere in this report.

```
NOGRAPH=1 FT_COPY_PLAN_TRACE=<path> /tmp/ft-plan-capture.sh <label>   # 192.168.1.61 ~/ft-pack
```

Three captures (96-token AIME prompt unless noted):

| trace | prompt | decode tokens | launches (main / draft) | payload |
| --- | --- | --- | --- | --- |
| `expert-copy-plans-cap-plain-short.jsonl` | 96 | 16 | 1440 / - | 4248 MiB |
| `expert-copy-plans-cap-mtp-short.jsonl` | 96 | 16 | 672 / 40 | 4395 + 1825 MiB |
| `expert-copy-plans-cap-mtp-long.jsonl` | 411 | 24 | 864 / 50 | 6100 + 1825 MiB |

Distribution summary for all three is in `expert-copy-geometry-plans.txt` (per-step byte
totals, n histograms, duplicate-index counts, class table). The shape of it:

- 1440 decode launches over 30 steps = 48 layers x 30; 799 of them (55%) move nothing, and
  the miss count is heavily bimodal - a cold first step (937 MiB) and a long tail of
  1-3-row launches.
- MTP verify raises the per-launch miss count: median 1, mean 3.3, max 18 on the 96-token
  capture and max 23 on the 411-token capture, because the 3 draft tokens are verified
  against the target with a 4-row batch.
- The draft cache is a separate 1-layer, 512-expert cache. Its 40 launches are 38 empty and
  two whole-layer `n=512` copies of 912.5 MiB (the two first verify steps fill the whole
  draft layer), i.e. 43.5 ms each in a single measured launch.
- No captured plan contains a duplicate destination or source index, so there is no
  intra-launch write conflict and the fused ordering cannot change a result.
- Prefill is the same gather at 52.3 GiB per 96-token request: 288 whole-layer `prefill_hit`
  plans plus 38 GPU-tier plans.

## Replay bench

`benchmarks/bench_copy_plan_replay.py` rebuilds the captured address space at production
size - one device arena per bank sized from the trace header, one pinned host pool per bank
and width class (23.42 GiB total), the captured pointers/strides/payloads and the class
region offsets - then replays the captured plans through `fast_index_copy_multi_jit` at a
configurable geometry.

Modes: `--summary` (plan statistics), `--per-plan` (one launch at a time, to separate fixed
overhead from per-byte cost), `--sweep` (interleaved rounds, every config timed on every
captured step within each round, plus paired ratios against production on the same step),
`--check` (bit-exact payload verification) and `--h2d` (pinned-copy reference).

```
python benchmarks/bench_copy_plan_replay.py \
    --plans <traces...> --check --per-plan --sweep --rounds 6 --repeats 11 \
    --configs 1024x8 256x16 512x16 1024x4 --json-out <out.json>
```

`--check` passed on 40 plans at production geometry with three assertions per moved row and
bank: the payload matches the host source bit for bit, the remainder of the destination slot
(`copy_bytes..feat`) is still untouched, and the following slot is untouched unless the plan
itself writes it. Non-integer or mis-strided copies would show up in either canary.

## Per-launch cost

Single launch at production geometry, MTP capture, by miss count `n` across the 7 width
classes (`expert-copy-replay-per-plan.json`, 21 repeats, medians):

| n | MiB moved | time | rate |
| --- | --- | --- | --- |
| 0 | 0 | 9.1-9.2 us | - |
| 1 | 1.4-2.5 | 71-116 us | 16-22 GB/s |
| 2 | 2.9-5.1 | 131-231 us | 21-23 GB/s |
| 3 | 5.6-7.6 | 271-319 us | 22-23 GB/s |

A linear fit per width class over n = 1..3 gives **~5-15 us fixed + ~40-45 us/MiB
marginal**, i.e. 22-25 GB/s asymptotically; the fixed part is the launch plus the
grid-stride prologue, already visible in the 9 us empty launch. That caps what geometry can
win: at the median steady-state step (87 MiB over 48 launches, 34 of them empty) the
empty-launch floor is ~0.3 ms of ~3.7 ms, and the transfer part is already at the pinned-copy
rate below.

Single-launch timings for one- and two-row copies move 10-25% between runs, which is why the
decision uses the interleaved sweep (hundreds of launches per sample) rather than these
points. One whole draft layer (`n=512`, 912.5 MiB) is 43.5 ms in a single launch, 20.5 GB/s.

## Geometry sweep

Paired ratios are each config's step time against production `1024x8` on the same captured
step, median over all steps; byte-weighted GB/s is total payload over total time, which is
dominated by the first four (cold) steps.

Plain decode, 1440 launches / 4248 MiB (`expert-copy-replay-plain-short.json`):

| config | GB/s | paired median | worst step |
| --- | --- | --- | --- |
| 1024x8 | 23.07 | 1.000 | 1.000 |
| 1024x4 | 23.42 | 0.993 | 1.042 |
| 1024x16 | 23.14 | 1.007 | 1.065 |
| 1024x32 | 23.28 | 1.005 | 1.045 |
| 512x8 | 23.19 | 1.004 | 1.089 |
| 512x16 | 23.29 | 0.996 | 1.055 |
| 512x4 | 20.64 | 1.126 | 1.189 |
| 256x16 | 23.86 | 0.981 | 1.021 |
| 256x32 | 22.95 | 1.032 | 1.192 |

MTP main cache, short + long captures, 1536 launches / 10496 MiB
(`expert-copy-replay-mtp.json`):

| config | GB/s | paired median | worst step |
| --- | --- | --- | --- |
| 1024x8 | 23.95 | 1.000 | 1.000 |
| 1024x4 | 23.92 | 0.997 | 1.043 |
| 1024x16 | 23.42 | 1.025 | 1.075 |
| 1024x32 | 23.74 | 1.012 | 1.036 |
| 512x8 | 23.95 | 1.000 | 1.020 |
| 512x16 | 23.97 | 1.000 | 1.025 |
| 512x4 | 21.10 | 1.135 | 1.175 |
| 256x16 | 24.20 | 0.988 | 1.011 |
| 256x32 | 23.82 | 1.004 | 1.103 |

MTP draft cache, 90 launches / 3650 MiB: all configs 23.2-24.4 GB/s, paired medians
0.987-1.035; the two 912 MiB whole-layer copies dominate the byte weight, and they are
already at 23.8-24.1 GB/s with every geometry - a single 512-row launch is large enough that
the fixed overhead is irrelevant.

Prefill hit path, 288 plans / 52309 MiB: `1024x8` 23.93 GB/s, `256x16` 23.80 (1.004),
`512x16` 23.83 (1.005), `1024x64` 23.62 (1.007), `1024x4` 23.56 (1.012), `1024x32` 23.47
(1.011), `1024x16` 23.49 (1.014). Production geometry is the best point here; the prefill
path is also already 8x wider than decode, and widening it further does not help.

Tight confirmation run (all three captures combined, 62 main-cache steps / 14744 MiB,
6 interleaved rounds, `expert-copy-replay-tight.json`):

| config | GB/s | paired median | worst step |
| --- | --- | --- | --- |
| 1024x8 | 23.69 | 1.000 | 1.000 |
| 256x16 | 24.05 | 0.983 | 1.018 |
| 512x16 | 23.79 | 0.995 | 1.043 |
| 1024x4 | 23.72 | 0.995 | 1.049 |

So the whole grid sits inside +/-2.5% of production, the one repeatable winner is `256x16` at
1.7% (2.3% including the draft cache), `512x4` is the only real loser (13%), and the
per-step spread is larger than the difference between the good configs.

## Pinned copy reference

Same-stream `torch` pinned H2D copies of the same byte counts, i.e. what the link does
without any gather (`expert-copy-replay-plain-short.json`, `h2d`):

| bytes | time | rate |
| --- | --- | --- |
| 1 MiB | 58 us | 16.7 GB/s |
| 2 MiB | 126 us | 15.6 GB/s |
| 4 MiB | 243 us | 16.1 GB/s |
| 16 MiB | 929 us | 16.8 GB/s |
| 64 MiB | 2638 us | 23.7 GB/s |

The gather matches or beats the plain pinned copy at every size it uses (2.5 MiB launch:
21-22 GB/s vs 16 GB/s for a 2 MiB `copy_`), and the asymptote (25.3 GB/s marginal) is above
the 23.7 GB/s seen for a 64 MiB contiguous copy. The kernel is saturating the link; the
remaining gap to 25 GB/s is per-launch overhead, not access pattern.

## What the copy costs the model

`FREETOKEN_SKIP_FAST_INDEX_COPY=1` keeps the LRU bookkeeping and the kernel launch but skips
the movement, so the difference between the arms is an upper bound on the exposed copy cost.
Two replicates per arm, interleaved, 96-token prompt, 256 greedy decode tokens:

| arm | tok/s | ms/token |
| --- | --- | --- |
| MTP base | 49.54, 49.61 | 20.186, 20.159 |
| MTP skip | 61.33, 61.23 | 16.306, 16.332 |
| plain base | 33.99, 33.99 | 29.418, 29.422 |
| plain skip | 36.49, 36.37 | 27.402, 27.494 |

- MTP: 3.85 ms/token exposed, 19.1% of token time. Ceiling for *any* copy improvement is
  +23.6% TG.
- Plain: 1.97 ms/token exposed, 6.7% of token time. Ceiling +7.2% TG.

## Decision

Gate declared before the sweep: a candidate is only worth a full-model A/B if the standalone
byte-weighted copy time improves by >=10%, which at 19% exposure would be a ~1.9% TG move -
above the 0.15% run-to-run spread of the arms above. The best geometry improves the captured
workload by **1.0-3.4%** per capture (**1.25%** on the combined tight run), i.e. a projected 0.25-0.5% TG for MTP and 0.1% for plain: inside
the noise of the same measurement.

Result: negative. No kernel change, no dispatch change, no default change. The decode
`1024 x 8`, prefill hit `1024 x 8` and prefill GPU `64 blocks/bank` geometries stay as they
are. The finding is also structural rather than a tuning miss: the gather is
PCIe-bandwidth-bound at >=20 GB/s per launch, the pinned-copy reference at the same sizes is
slower, and the only lever left (fewer, larger launches) is already taken by the per-layer
fusion.

## What stays in the tree

- `python/freetoken/moe/copy_plan_trace.py` - opt-in plan capture, inactive unless
  `FT_COPY_PLAN_TRACE` is set.
- `python/freetoken/moe/offload_cache.py` - `copy_plan_trace.enabled()` guards at the three
  gather call sites (decode, prefill hit, prefill GPU) plus row counts for the non-gather
  prefill path. Nothing executes when the env var is unset.
- `benchmarks/bench_copy_plan_replay.py` - the replay/sweep/check bench above.
- `tests/moe/test_fused_copy.py` - geometry is not allowed to change the moved bytes. New
  cases: a partial payload inside a wider slot with a source stride different from the slot
  stride, non-contiguous indices, `n = 0/1/7/23`, over `1024x8 1024x4 1024x32 512x16 256x16
  512x4`; and a two-bank heterogeneous case (`8192/8000/9216` and `4608/4608/5120`,
  `n = 0/1/10/64`) covering the Flash-Next bank layout. 52 tests pass on the RX 6800.

`banks_per_call` in the trace header records how many destination base pointers a layer has
(2 for packed class regions, 1 when a layer shares one bank address), not how many banks one
launch covers - every captured launch covers all banks.

## Limitations

- Plans were captured in eager decode. The plans are the ones a captured graph replays, but
  the wall-clock of the capture runs says nothing about graph-mode throughput, so no
  throughput number here comes from a capture run.
- Replay rebuilds buffers of the right shape and uses the captured indices, so it measures
  the kernel, not the model's L2/TLB behaviour against real weights. It is a comparator
  across geometries; absolute numbers are upper bounds for the real path.
- The byte-weighted aggregates are dominated by the four cold steps (~3.5 GiB of the
  14.7 GiB combined trace). Median-step ratios and paired ratios are reported alongside for
  that reason; they agree.
- The standalone decode replay (~3.9 ms per median 87 MiB step) is larger than the
  in-model exposed difference (2.0 ms/token plain). The replay runs launches back to back
  with no GPU compute in between and no warm cache, so only its ratios are used.
- The `FREETOKEN_SKIP_FAST_INDEX_COPY` arm changes the model's outputs (stale experts), so
  its routing, and therefore its own miss pattern, differs from the base arm. It sizes the
  ceiling; it is not itself a candidate.
- The plain base arm is not reproducible across runs in this configuration
  (`7abb43234639` vs `d8e2833877a6`), so its TG is compared only within a pair.
- `torch` pinned `copy_` is a practical reference for the same transfer sizes, not a peak
  DMA microbenchmark.
- No conversation-switch or long steady-state session was replayed: every capture starts
  cold, so per-step byte counts reflect a fresh 96/411-token prompt.

## Artifacts

| file | contents |
| --- | --- |
| `expert-copy-plans-cap-plain-short.jsonl` | captured plans, plain decode |
| `expert-copy-plans-cap-mtp-short.jsonl` | captured plans, MTP short prompt (main + draft caches) |
| `expert-copy-plans-cap-mtp-long.jsonl` | captured plans, MTP 411-token prompt |
| `expert-copy-geometry-plans.txt` | plan distributions and width-class table |
| `expert-copy-replay-plain-short.json` | plain sweep, per-plan costs, h2d reference |
| `expert-copy-replay-mtp.json` | MTP sweep (main and draft cache) |
| `expert-copy-replay-prefill.json` | prefill hit-path sweep |
| `expert-copy-replay-tight.json` | combined 6-round confirmation sweep |
| `expert-copy-replay-per-plan.json` | single-launch cost by `n` and width class |
| `expose-{base,skip}.jsonl` | MTP exposure arms |
| `expose-plain-{base,skip}.jsonl` | plain exposure arms |

Raw plan traces regenerate with the capture command above; the sweeps then rerun exactly as
listed under "Replay bench". The bench needs the 23.42 GiB pinned host pools, so it runs on
the benchmark box, not a small dev machine.
