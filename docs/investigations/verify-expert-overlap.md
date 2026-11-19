# Flash-Next Coder MTP verify-row expert overlap

## Result

On the RX 6800, a four-row target verify presents 40 expert routes per layer
(four token rows, top-k 10), but those routes name about 23 distinct experts on
average. This is 41.7-41.9% repeated expert payload by byte across the 48 target
layers. That is an upper bound on weight traffic a grouped kernel could avoid;
the current route kernel already benefits from cache reuse. A low-cost warmed
kernel comparison with one captured route pattern found only a 1.5% latency
difference between repeated and all-unique IDs. Grouping also needs per-layer
group metadata and output remapping. The evidence does not justify a prototype
or a serving gain claim.

No routing, weights, or production kernels were changed. The capture used the
working recipe with decode route bias 0.8. Route weights were not recorded, so
the weighted metric below is expert-payload-byte-weighted, not router-probability
weighted. There is no bias-0 counterfactual; the recorded IDs are the final
resident-biased routes.

## Method

The target MoE route trace is taken in `OffloadMoeCache.ensure_experts`, after
top-k selection and resident bias, before expert IDs are replaced by GPU cache
slots. It records the raw expert IDs and whether each ID was resident before
that layer call. There is one call record per target layer and forward. MTP's
draft head is separate and resident; it does not receive the target's multi-row
verify batch.

The trace synchronizes once per layer, so its timing is diagnostic only. Both
captures used the default AIME-25 problem, greedy sampling, and the 512-expert
MTP sidecar. The short prompt was 96 tokens with 255 decode steps. The long
prompt used 720 prompt repeats and measured 32,451 tokens with 127 decode
steps. The trace contained 163 target forwards for the short run and 89 for the
long run, each with all 48 target layers.

| Setting | Value |
|---|---|
| GPU / software | RX 6800 (`gfx1030`), ROCm 7.14.1, Python 3.12, PyTorch 2.11 |
| Target | `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf` |
| Draft | `mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf` |
| MTP | Fixed depth 3; `FT_SPEC_DEPTH=3`, `FT_SPEC_ADAPT=0`, minimum probability 0 |
| Routing | Decode bias 0.8; prefill bias 0; no predictor prefetch or verify budget |
| Expert cache | 48 layers x 256 experts; 3,113 packed GPU slots (about 65/layer); packed host pool prewarmed with all 12,288 experts; 9,500 widest-slot budget; memory ratio 0.96 |
| KV | TurboQuant 4-bit, 131,072-token reservation |
| Capture | Eager (`--no-graph`), `FT_CACHE_TRACE`; `FT_QSA_PREFILL_SINGLE_STAGE=0` |

## Measured overlap

Each table row groups routes by one target layer and one forward. A route is one
token-row/expert choice. `Unique` is the number of distinct expert IDs within
that layer-call; IDs from different layers are separate experts. Repeats are
`route entries - unique IDs`. Byte-weighted repeat share is:

```text
sum((route entries - unique IDs) * packed expert bytes for that layer)
-----------------------------------------------------------------------
sum(route entries * packed expert bytes for that layer)
```

| Prompt | Target forwards by row count | Four-row layer-calls | Four-row routes | Unique IDs summed by layer-call | Repeated routes | Byte-weighted repeats |
|---|---:|---:|---:|---:|---:|---:|
| 96-token prompt | 3 x 1, 5 x 2, 155 x 4 | 7,440 | 297,600 | 173,496 | 124,104 (41.70%) | 41.73% |
| 32,451-token prompt | 4 x 1, 6 x 2, 79 x 4 | 3,792 | 151,680 | 88,115 | 63,565 (41.91%) | 41.95% |

For four-row verifies, mean distinct experts per layer-call were 23.32 (median
23) short and 23.24 (median 23) long, out of 40 routes. Average pairwise
intersection between the four rows was 4.20 and 4.28 experts out of each
10-expert row, respectively. The per-layer mean distinct count ranged from
15.43 to 33.76 short, and 15.05 to 33.99 long: overlap varies materially by
layer. Layer 0 had the most distinct experts on average; layer 31 had the
fewest.

Two-row verifies had less overlap: 1,353 repeats of 4,800 routes (28.19%) in
five short rounds, and 1,524 of 5,760 (26.46%) in six long rounds. The three
short and four long single-row forwards had no within-row repeats.

### Payload-weighted upper bound

For four-row verifies, the packed expert payload associated with all routes was
567.18 GiB short and 289.08 GiB long. Reading each distinct expert once per
layer-call would reduce those accounting totals by at most 236.66 GiB and
121.27 GiB over the captured rounds, or about 1.53 GiB per four-row target
forward across all layers. These are sums of stored expert payload sizes, not
measured DRAM transactions or bytes transferred from VRAM. The current MMVQ
kernel and GPU caches can serve repeated weight reads from cache, and every
route still needs its own activation dot product, router weight, and output.

## Residency and bias

The `hit` mask is sampled before the current layer's `ensure_experts` call, so
it reports prior GPU residency. With bias 0.8, the four-row route-entry hit
fractions were 96.07% short and 94.31% long; weighted over unique IDs instead,
94.02% and 91.47% were resident. That leaves 1.39 and 1.98 unique GPU misses
per four-row layer-call on average. Two-row route-entry hit fractions were
89.88% and 91.96%. Single-row hit fractions were lower at 44.37% short and
59.74% long. These are per-capture means; their difference is not a causal bias
or prompt-length effect.

These are outcomes under the resident bias of 0.8, not a causal estimate of
what bias changes. A same-prompt bias-0 capture would be needed to separate
the bias effect from the request's evolving tokens and LRU state. The host
pool was prewarmed; remaining misses in this trace are GPU-slot misses served
from pinned host memory, not proof of disk reads.

## Grouping falsification and decision

The current GGUF vector kernel launches work per route (`blockIdx.z` indexes a
route). To cheaply test whether repeated IDs are already inexpensive, a HIP
graph microbenchmark replayed one captured layer-15 four-row pattern (18 unique
experts of 40 routes, 55% repeats) against an all-unique 40-ID control. It used
production dimensions (hidden 2,560, intermediate 640, top-k 10), synthetic
packed IQ1_M gate/up and Q4_0 down banks, 50 replays per timing sample, and
seven alternating trials:

| Route IDs | Median per call | Trial samples |
|---|---:|---|
| Captured repeated IDs | 249.108 us | 249.001, 249.196, 248.993, 249.108, 249.023, 249.339, 249.909 |
| All unique | 252.793 us | 252.692, 252.903, 252.788, 252.830, 252.727, 252.793, 253.633 |

The repeated pattern was 1.5% faster, despite 55% route duplication. This is a
falsification check on the large traffic-saving hypothesis, not a candidate
kernel comparison: it used synthetic weights, one layer pattern, and warmed
graph replay. It suggests repeated expert data is already cheap in this
four-row route shape. At a 12.3 ms routed-expert verify profile from the prior
pinned-pool investigation, a 1.5% improvement would be about 0.18 ms for the
whole target forward. A grouping pass would add metadata construction and
route-output remapping across 48 layers; even one extra 2.8 us launch per layer
is about 0.13 ms before its work. This estimate is only directional, but the
margin is too small to justify a prototype from this evidence.

There was no candidate kernel, numerical-parity test, or paired end-to-end TG
comparison. The traced serving rates (27.98 tok/s short and 24.90 tok/s long)
are not valid performance results because the trace forces host synchronization
and disables CUDA graph replay. No TG gain is claimed.

## Reproduction

On the bench host, use its `ft714` environment and run from `/tmp` so the
canonical Python package (which contains the already-built `_ple_store` and
`_pinned_tensor` extensions) wins import resolution. The route trace is an
append-only JSONL file. Run one command at a time and choose a fresh trace path.

```bash
source ~/.venvs/ft714/bin/activate
export PYTHONPATH=/home/ajkerchum/ft-pack-canon/python:/home/ajkerchum/ft-pack-canon/.deps
export LD_LIBRARY_PATH=/home/ajkerchum/ft-pack-canon/.lib
export CPATH=/home/ajkerchum/ft-pack-canon/.inc
export TVM_FFI_CACHE_DIR=/home/ajkerchum/ft-pack-canon/.tvmcache
export FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1
export FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0
export FREETOKEN_DISK_TIER_GRAPH=1 FT_PREFETCH= FT_VERIFY_BUDGET=
export FT_SPEC_MIN_P=0 FT_SPEC_DEPTH=3 FT_SPEC_ADAPT=0
export FT_QSA_PREFILL_SINGLE_STAGE=0
cd /tmp
export FT_CACHE_TRACE=/tmp/ft-pack-bench/verify-short.jsonl
python /home/ajkerchum/ft-pack-canon/benchmarks/bench_decode_moe.py \
  --model "$HOME/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf" \
  --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
  --moe-host-cache-size 9500 --mem-ratio 0.96 \
  --max-seq-len 131072 --kv-reserve-tokens 131072 \
  --decode 256 --measure-runs 1 --greedy --no-graph \
  --speculative-draft-tokens 3 \
  --speculative-draft-path "$HOME/models/Qwen3.8-Flash-Next-MTP-GGUF/MTP/mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf"
```

For the long sample, use a new `FT_CACHE_TRACE`, replace `--decode 256` with
`--decode 128`, and add `--prompt-repeats 720`.

The measured captures and microbenchmark were run on 2026-10-30. The trace
files remain on the bench host at `/tmp/ft-pack-bench/expert-overlap-mtp-short-r2.jsonl`
and `/tmp/ft-pack-bench/expert-overlap-mtp-long-r1.jsonl`.

## Validation and host state

No test suite was run; this investigation made no source or kernel changes. The
two route captures and the microbenchmark completed. The RX 6800 was checked
before every GPU workload. After the last one, `rocm-smi` reported 0% GPU use,
about 17 MB VRAM in use, and `amd-smi process` reported no running processes.
