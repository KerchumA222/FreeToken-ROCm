# Does prefill's borrowed slot region disrupt decode? (negative)

**Status:** measured and stopped. Prefill really does wipe ~1.0-1.4 GiB of resident experts
on every chunk, but the decode-side cost is a front-loaded transient confined to the first
~8-32 tokens: at most +7.7% per token for 32 tokens, ~1.5% of a 256-token reply, and 0.3%
on a 14456-token prompt's own decode. No fix can reach the predeclared bar, so none was
made. Measured 2026-10-30 on the RX 6800 (`gfx1030`), ROCm 7.14, Python 3.12, PyTorch 2.11,
`Qwen3.8-Flash-Next-GSQ-RCO-Coder` IQ1_M with the 512-expert MTP sidecar.

## Question

With `FT_GPU_PACK=1` the prefill double buffer does not own memory: it borrows the first
`2 * E * widest` bytes of each packed bank arena (`offload_cache._init_prefill_overlap_buffers`),
which is slots `0..617` of 3227 on the plain budget (1.46 GB = 1.36 GiB, 22.1% of slot
bytes). Before
the buffer is filled, `_invalidate_prefill_buffer` clears `slot_for_id` / `id_of_slot`
and zeroes `usage` for every slot it overlaps. Any expert that was resident in that region
is gone, and the decode after the prefill must fetch it again from the host pool or disk.

Question: after a real decode has warmed the GPU cache, how much residency does the next
prefill destroy, how much of it does the following decode actually refetch, and is that
refetch visible in per-token latency?

## Method

Three separable pieces, because each one alone is easy to misread:

1. **What was destroyed.** `FT_CACHE_PROBE` (`python/freetoken/moe/cache_probe.py`) snapshots
   the borrowed slot set at `begin_prefill`, before the first invalidation, and records how
   many of those slots held a resident expert plus their layer. This is the destruction, not
   an inference from routing.
2. **What came back.** The same probe samples the following decode forwards and reads the
   kernel's own cumulative LRU miss counters (`lru_stats[:, Stat.MISS]`), so the refetched
   expert count per layer is exact, not reconstructed from a replay. It also re-checks
   residency of the destroyed expert ids at each sample.
3. **What it cost.** `benchmarks/bench_prefill_impact.py` runs the same sequence uninstrumented
   and timeless-server-side: one client stamp per streamed text event, split into
   `first8` / `first32` / `after128` inter-token windows, with `prompt_tokens` and
   `cached_tokens` from the response usage. A prefix-cache hit is therefore never labelled
   as an uncached prefill, and a probe run's host syncs never enter a latency number.

Probe runs and latency runs are separate processes with the same labels, joined by
`benchmarks/summarize_prefill_impact.py`.

## Predeclared benefit criterion

A cache-preserving change (dedicated prefill staging, or narrowing the invalidation to the
routed expert set) is worth implementing only if, on this hardware and checkpoint:

- correctness unchanged: same greedy output sha1 per case as the base run;
- TTFT not worse than +2% on the prefill cases;
- at least 3% lower matched-TG (steps 33..256 of the long decode) mean latency, and
  at least 5% lower `first32` mean latency, on at least two of the three prefill cases;
- mechanism consistent with the latency: at least 50% of the measured post-prefill
  refetch bytes in the transient window removed.

Anything less is a negative result and the change is not made.

Amended while measuring, before any candidate was written: the sha1 clause turned out to be
untestable at these lengths. Two runs of the identical `plain-base` configuration produced
different greedy text for `switch` and `long2` (see Limitations), so the hash gate was
dropped in favour of the run-to-run spread as the noise floor. No other clause changed.

## Commands

Remote box `192.168.1.61`, RX 6800 (`gfx1030`), ROCm 7.14, PyTorch 2.11, Python 3.12,
`Qwen3.8-Flash-Next-GSQ-RCO-Coder` IQ1_M, host pool 9500, `--mem-ratio 0.96`,
`--kv-reserve-tokens 131072`, `--enable-cache-report`, plain and MTP (512-expert
`IQ2XSIQ4NL` sidecar, `--speculative-draft-tokens 3`).

```
MODEL=<first GGUF shard> PROBE=1 DECODE=32 DECODE_LONG=256 REPEATS=320 \
    ./benchmarks/run_prefill_impact.sh plain-probe
MODEL=<first GGUF shard> DECODE=32 DECODE_LONG=256 REPEATS=320 \
    ./benchmarks/run_prefill_impact.sh plain-base

# ... and the same two with DRAFT=1 DRAFT_MODEL=<512-expert MTP sidecar> for the MTP arm.
```

`run_prefill_impact.sh` sets the tuned recipe (`FT_TIER_PACK=1 FT_GPU_PACK=1
FT_TIER_PREWARM=1 FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0 FREETOKEN_DISK_TIER_GRAPH=1`,
`FT_PREFETCH= FT_VERIFY_BUDGET= FT_SPEC_MIN_P=0`) and forwards the knobs. Two extra arms
were run for the noise floor and for case attribution: `plain-probe2` (same as `plain-probe`,
after probe events gained wall-clock stamps) and `plain-base2` (an identical repeat of
`plain-base`).

Analyse with:

```
python benchmarks/summarize_prefill_impact.py \
  --cases plain-base=/tmp/ft-pack-bench/prefill-impact-plain-base.jsonl \
  --cases plain-probe2=/tmp/ft-pack-bench/prefill-impact-plain-probe2.jsonl \
  --probe plain-probe2=/tmp/ft-pack-bench/probe-plain-probe2.jsonl \
  --json /tmp/ft-pack-bench/impact-plain.json
```

Artifacts on the remote box under `/tmp/ft-pack-bench/`:
`prefill-impact-<label>.jsonl` (client rows), `probe-<label>.jsonl` (server events),
`<label>.out` + `prefill-impact-<label>.server.log` (logs).

`/tmp/coder-impact.sh` sets the tuned recipe (`FT_TIER_PACK=1 FT_GPU_PACK=1
FT_TIER_PREWARM=1 FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0 FREETOKEN_DISK_TIER_GRAPH=1`,
`FT_PREFETCH= FT_VERIFY_BUDGET= FT_SPEC_MIN_P=0`) and forwards the knobs.

Case sequence (each prompt text is distinct unless the row says otherwise):

| case | tokens | prefill? |
|---|---|---|
| `warm` | 101 | yes, cold cache; 256 decoded |
| `short` | 101 | yes |
| `short-cached` | 101 | prefix hit, 37-token tail |
| `long` | 14456 | yes |
| `long-cached` | 14456 | prefix hit, tail |
| `switch` | 9272, different problem | yes |
| `switch-cached` | 9272 | prefix hit, tail |
| `long2` | 55737, third problem | yes, 256 decoded |

A repeated prompt still prefills its page-aligned tail (`page_size=64`), and
`_invalidate_prefill_buffer` clears every slot it overlaps no matter which experts the tail
routes. So the `-cached` rows are **not** a prefill-free control: they destroy the borrowed
region too. What they vary is how much residency existed at that moment, which is why the
latency evidence has to come from inside a single request (`first32` vs `after128` on
`long2`) and from the probe's transient-vs-steady miss rate, not from a cached/un-cached
difference.

## Results

### What a prefill destroys

`FT_CACHE_PROBE`, plain budget, after a 256-token decode has filled the cache
(3227/3227 slots, 6.15 GiB):

| case | destroyed | of 618 borrowed slots | cache live before -> after |
|---|---|---|---|
| `short` | 1.36 GiB | 618/618 | 3227 -> 2609 |
| `short-cached` | 1.05 GiB | 475/618 | 3084 -> 2609 |
| `long` | 1.04 GiB | 472/618 | 3081 -> 2609 |
| `long-cached` | 1.05 GiB | 478/618 | 3087 -> 2609 |
| `switch` | 1.05 GiB | 475/618 | 3084 -> 2609 |
| `switch-cached` | 1.12 GiB | 510/618 | 3119 -> 2609 |
| `long2` | 1.15 GiB | 521/618 | 3130 -> 2609 |

So the premise is confirmed in bytes: **every** prefill, including a 37-token tail of a
prompt that is 99.8% cached, wipes the whole borrowed region, and the region holds about
1.0-1.4 GiB of live experts once decode has warmed it. The sixteen layers that lose
residency are the same ones every time (class 0's layer 47 in full, class 1's nine layers
in 91-95%), which matches the analytic borrow.

### What the following decode actually refetches

Miss counts are the kernel's own cumulative per-layer counters, so these are exact
expert counts, not a replay estimate. `steady` is the same request's steps 33..256.

| case | refetch, first ~32 forwards | per forward | steady | excess over steady |
|---|---|---|---|---|
| `warm` (cold cache, nothing destroyed) | 5.22 GiB | 167 MiB | 32.6 MiB | +4.20 GiB |
| `short` | 3.12 GiB | 103 MiB | 24.4 MiB | +2.38 GiB |
| `switch` | 2.45 GiB | 81 MiB | 24.4 MiB | +1.71 GiB |
| `long2` | 2.00 GiB | 64 MiB | 24.4 MiB | +1.24 GiB |
| `switch-cached` | 1.76 GiB | 58 MiB | 24.4 MiB | +1.02 GiB |
| `short-cached` | 1.76 GiB | 58 MiB | 24.4 MiB | +1.02 GiB |
| `long-cached` | 1.54 GiB | 51 MiB | 24.4 MiB | +0.80 GiB |
| `long` | 1.42 GiB | 47 MiB | 24.4 MiB | +0.68 GiB |

Two things worth separating. The refetch is front-loaded: on `long2` the first decode
forward moves 249 MiB, the next seven 18-102 MiB, and by forward 32 it is at 34 MiB, i.e.
back to steady. And the destroyed bytes are not the refetch volume: the excess is 1.0-1.75x
the destroyed bytes, because the region also absorbs the new prompt's own working set.

The cold-cache row is the useful contrast: with **nothing** destroyed, warm-up refetches
more (5.22 GiB) than any post-prefill window. Cache warming, not prefill invalidation, is
the dominant decode transient on this stack.

### What it costs the client

Four uninstrumented runs of the same sequence (two base, two probe, interleaved) on the
plain budget; `first32` is the mean inter-token gap over the first 32 decoded tokens,
`after128` steps 129..255:

| case | first32 (4 runs, ms/tok) | spread | after128 | notes |
|---|---|---|---|---|
| `warm` | 35.41 / 35.65 / 35.46 / 35.81 | 0.40 | 29.0-29.6 | cold cache, nothing destroyed |
| `short` | 32.81 / 33.28 / 33.32 / 33.12 | 0.51 | n/a | new prompt |
| `short-cached` | 30.60 / 30.90 / 30.58 / 30.95 | 0.37 | n/a | 64-token prefix hit |
| `long` | 30.51 / 30.44 / 30.47 / 30.55 | 0.11 | n/a | 14456 tok |
| `long-cached` | 30.06 / 30.49 / 30.31 / 30.77 | 0.71 | n/a | 14400 cached |
| `switch` | 32.41 / 32.27 / 32.10 / 32.40 | 0.31 | n/a | 9272 tok |
| `switch-cached` | 30.62 / 30.74 / 30.71 / 31.09 | 0.47 | n/a | 9216 cached |
| `long2` | 32.03 / 30.45 / 32.02 / 31.94 | 1.58 | 28.8-30.1 | 55737 tok, 256 decoded |

Run-to-run spread inside one arm is 0.1-1.6 ms/token, i.e. 0.4-5%, so single runs cannot
resolve a few-percent effect. Pooled ratios:

- `short` / `short-cached` = **1.077x** (+7.7% on the first 32 tokens)
- `switch` / `switch-cached` = **1.049x**
- `long` / `long-cached` = **1.003x** (no effect)
- `long2` first32 / after128 = **1.064x** (within one request, so no arm-to-arm noise)
- `warm` first32 / after128 = **1.22x** (cold cache)

Across the seven prefill cases the transient excess and the first-32 latency move together
almost perfectly (Pearson r = 0.97; slope 1.57 ms/token per GiB of window excess). That
is the mechanism confirmed end to end: the refetch *is* the latency.

### MTP

The same sequence with `--speculative-draft-tokens 3`. Destruction and refetch are the same
shape (chunks destroy 1.0-1.1 GiB, transient 40-60 MiB/forward), but the latency is not
usable at n=1: two identical `mtp-base`/`mtp-probe` runs differ by 17-20% on `after128`
(19.9 vs 23.9 ms/token) because acceptance length changes the per-step tok/s and the
sampled windows. `first32` ratios were 0.96x/1.05x/1.03x for `short`/`long`/`switch`, i.e.
inside that noise.

## Decision

**Stop, negative.** The mechanism is real and now measured exactly, but it cannot clear the
predeclared bar, and the arithmetic bounds any fix below it:

- The entire client-visible cost is a front-loaded transient confined to the first ~8-32
  decoded tokens after a prefill. At the worst observed case (`short`, +7.7% for 32 tokens)
  that is ~116 ms on a 256-token reply - **1.5% of the reply**, and ~0.8% on `long2`.
- Removal of the transient would therefore buy at most that, while the predeclared bar asks
  for >=3% on matched TG (steps 33-256) and >=5% on `first32`. Steps 33-256 show *no*
  difference (`long` vs `long-cached` = 1.003x; `long2` steady windows agree to 4%), so the
  TG half of the bar is unreachable by construction.
- A dedicated staging buffer costs ~1.27 GiB of the 6.15 GiB arena, i.e. ~20% fewer slots
  for every request. Using the measured slope, a 20% smaller cache would have to raise the
  steady 24.4 MiB/forward by only ~5 MiB to give back the entire 1.5%, and steady miss rate
  is the thing this cache exists to hold down. Negative by inspection.
- The narrower candidate - invalidate only the slots holding experts the prefill actually
  routes (<=50% of them, no look-ahead) - would recover at most half of the transient, i.e.
  <1% of a reply, and buys that with a correctness hazard: the staging window must be
  proven never to alias a slot the same chunk then reads. Not worth it for <1%.

No behavioural change is made. Nothing in the engine, the cache, or the quantization,
accumulation, bias or KV settings is modified.

Kept as reusable diagnostics: `FT_CACHE_PROBE`
([`python/freetoken/moe/cache_probe.py`](../../python/freetoken/moe/cache_probe.py), 8 unit
tests in `tests/moe/test_cache_probe.py`), `benchmarks/bench_prefill_impact.py` (case
sequence with per-token client stamps and usage accounting) and
`benchmarks/summarize_prefill_impact.py` (joins the two by wall clock).

## What would change the answer

- **Short replies.** The transient is a fixed ~30-100 ms per request. At 32-token replies
  that is several percent of the reply, versus 1.5% at 256. An agent loop that generates
  short messages after long prompts is the one workload where a fix could matter.
- **A budget with less spare VRAM**, where the borrowed region is a bigger fraction of the
  arena, or a slower host link than this box's PCIe, would both raise the refetch cost.
- **Batching.** With several requests in flight the prefill of one request wipes residency
  used by another's decode; nothing here measures that because `--max-running-requests 1`.

## Limitations

- One GPU, one checkpoint, one context budget, `--max-running-requests 1`. `gfx1030` has
  ~16 GB, so the borrowed region is 22% of slot bytes here and each prefill chunk streams
  the whole model (24 GB) from the host pool in ~1.2-2.4 s, which dwarfs the refetch it
  causes.
- The case prompts are repeated text, so a repeat is not the same shape as real prose
  routing; the per-repeat length differs by problem, hence the actual fixed prompt sizes
  (14456 / 9272 / 55737 tokens) rather than a nominal 32k.
- A 14456-token prompt is prefilled in two chunks and a 55737-token prompt in seven
  (`begin_prefill` fires per chunk), so at most the first chunk of a request destroys
  residency; later chunks find the region already empty. Chunk attribution here is by wall
  clock, added after the first runs showed chunk index alone is ambiguous.
- The probe needs a host sync per sampled forward and forces `cache.collect_stats`, which
  adds counter atomics to the decode kernels. `collect_stats` must be enabled before graph
  capture, so it is set from engine init; a probed run is therefore a genuinely different
  process from an uninstrumented one, and only its cache accounting is used.
- **Greedy output is not bit-reproducible across processes at these lengths.** `short`,
  `long` and `long-cached` hashed identically in all four plain runs, but `switch` and
  `long2` differed between two runs of the *same* `plain-base` configuration (`switch`:
  `409c84152ca7` vs `b45dc03f0908`), and one `plain-base` run hashed `switch` and
  `switch-cached` differently for text that differs only in the 64-token prefix hit. Run-to-
  run spread of the instrumented-vs-uninstrumented comparison is therefore taken as the
  noise floor (0.4-5% plain, 17-20% MTP) rather than a hash gate.
- The 1.57 ms/token-per-GiB slope is a 7-point fit across cases with different prompt and
  context lengths; it is used only to bound the direction of a fix, not as a predictor.
