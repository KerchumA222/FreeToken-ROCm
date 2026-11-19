# Flash-Next Coder: pin every expert in RAM, pack the slots

**Result:** DASLab Coder on the RX 6800 (TurboQuant 4-bit KV, 128k reserved, decode bias 0.8)
went from 23.8 to **33.0 tok/s** on a short prompt and from 21.8 to **32.1 tok/s** after a
32,451-token prompt. At bias 0 (exact routing) the output is byte-identical to the original
engine and 2.5x faster (10-11 -> 27.9 tok/s). Measured 2026-10-29/30 on the RX 6800
(`gfx1030`), ROCm 7.14 userspace, Python 3.12, PyTorch 2.11, a 39 GiB guest.

The checkpoint file is named `...IQ1_M...` but its routed experts are IQ2_S / IQ3_XXS /
IQ3_S / IQ4_XS (gate, up) and IQ4_NL / Q2_0 (down) -- the IQ3 model with half the experts
pruned (256 per layer, 48 layers, top 10).

## Where the time was

`FT_TIER_STATS` on the previous default (2,048 host slots) showed
`2400 ensures, 1712 stalled (71%), 1.05 s in disk reads` per 50 tokens: ~21 ms of a ~45 ms
token was the host callback reading experts into the pinned pool (page cache -> pinned
memory through a thread pool), not the GPU. The pool was 2,048 of 12,288 experts.

## What changed

All opt-in, environment variables:

- `FT_TIER_PACK=1`: the pinned host pool is one pool per *width class* of layers (7 classes
  here) instead of slots sized for the widest layer. A slot for the widest layer (the single
  IQ4_XS gate/up layer) is 2.54 MiB; the average expert is 1.95 MiB, so ~23% of every padded
  slot was empty. The pool is clamped at every expert of a layer. All 12,288 experts are
  23.4 GiB packed (30.5 GiB padded).
- `FT_GPU_PACK=1`: the same for the GPU slot cache, one byte arena per bank cut into a
  region per width class. The same VRAM holds 30% more slots (2,098 -> 2,725 at 0.90;
  2,484 -> 3,227 at 0.96). Sizing those regions from measured routes instead of equal
  slots per layer was tried and did not transfer - see
  [gpu-expert-cache-alloc.md](gpu-expert-cache-alloc.md).
- `FT_TIER_PREWARM=1`: read every expert that fits into the pool at startup (27 s) so the
  first requests do not meet a cold slot.
- The copy kernel moves only the bytes of a layer's real expert, not the padded slot
  (`copy_bytes` / `src_stride` in `fast_index_copy_multi`).
- `--moe-host-cache-size N` still means "N widest-type slots of RAM"; with `FT_TIER_PACK=1`
  any `N` whose RAM holds every expert (here 9,500) pins the whole model.

```bash
FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1 FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0 \
FREETOKEN_DISK_TIER_GRAPH=1 \
ft serve --model <first shard> --moe-strategy offload --moe-cache-auto \
  --moe-host-cache-size 9500 --ple-backend disk --memory-ratio 0.96 \
  --kv-cache-dtype turboquant_4bit_nc --kv-reserve-tokens 131072 \
  --max-seq-len-override 131072 --max-running-requests 1 --cuda-graph-max-bs 1
```

## Results

Short prompt (96 tokens), 256 decode tokens, greedy, median of 4 timed runs after a warmup.

| Config | TG tok/s | Host stalls |
|---|---:|---:|
| previous default (padded, 2,048 host slots, 0.90) | 23.8 | 71% |
| GPU + host packed, 2,048 host slots | 26.1 | ~70% |
| + every expert pinned (packed, prewarmed) | 32.4 | 0% |
| + `--memory-ratio 0.96` | 33.0 | 0% |

Packing the GPU cache is worth little once the host pool is pinned: with the host pool and
0.96 identical, 3,227 packed GPU slots measured 33.0 tok/s and 2,484 padded slots 32.4 (+2%
for +30% slots). It was +13% before pinning, when a GPU miss could mean a disk stall.

Pinned + packed, 0.96:

| Decode bias | TG tok/s | 24-question probe |
|---|---:|---:|
| 0 (exact) | 27.9 | 23/24 |
| 0.8 | 33.0 | 23/24 |
| 1 | 33.6 | 23/24 |
| 2 | 34.8 | 23/24 |

The probe is `bias-qa.py`'s 24 short factual / code questions, greedy; the unbiased padded
baseline also scores 23/24 and every configuration misses the same item. It catches gross
regressions only. Bias 0 output hashes match the original engine's bit for bit.

KV reservation (bias 0.8, pinned + packed, 0.96): 32k 33.7, 128k 33.0, 262k 32.1 tok/s.
TurboQuant keeps the reservation nearly free: the planner gives up 18% of the GPU expert
slots between 32k and 262k and TG moves 5%.

After a 32,451-token prompt (bias 0.8, 128k): 32.1 tok/s pinned against 21.8 for the
previous default.

## Where the time goes now

Eager `FT_PROFILE_DECODE` of the pinned config, per token (~24 ms of kernels):

| | ms |
|---|---:|
| `_small_gemv_kernel` (hyper-connection BF16 weights, routers) | 5.1 |
| Q6_K dense MMVQ (QKV, `ssm_out`, gate, LM head) | 4.5 |
| routed experts | 3.9 |
| QSA sparse attention | 1.1 |
| PCIe expert copies | 0.8 |

The two largest are at memory roofline (15.6 us for a 6.25 MiB matrix; ~1.74 GiB of Q6_K a
token). Plain decode is bandwidth-bound on dense weights, so tuning single-token kernels is
close to done.

## MTP with the 512-expert sidecar

The sidecar `mtp-...IQ2XSIQ4NL.gguf` was cut from the base model (512 experts); the pruned
trunk has 256. The draft head now takes the MoE geometry its file declares and gets a
one-layer cache of its own with a slot per expert (`Engine._init_head_moe_cache`), so it
never fetches once warm.

| | TG tok/s | tokens / round |
|---|---:|---:|
| no MTP (bias 0.8) | 33.0 | 1 |
| adaptive depth <= 4 | 33.7 / 38.1 / 34.1 | 2.9 |
| fixed k = 2 | 35.5-36.0 | 2.6 |
| fixed k = 3 | 34.7-36.9 | 3.1 |
| k = 3, `FT_VERIFY_BUDGET=16` / `48` | 17.3 / 26.1 | 1.5 / 2.3 |
| adaptive, bias 1 / bias 2 | 32.9 / 35.8 | |

The verify budget loses as it did on the disk tier. MTP is worth ~9% because a 4-row verify
forward costs 2.7x a plain step; per forward (eager kernels, ms):

| | plain | 4-row verify |
|---|---:|---:|
| QSA sparse attention | 1.1 | 13.2 |
| Q6_K dense MMVQ | 4.5 | 14.3 |
| `_small_gemv` | 5.1 | 10.6 |
| routed experts | 3.9 | 12.3 |
| expert copies | 0.8 | 6.5 |

Reading each weight once for all rows would put a round near 50 ms; QSA decode with several
query rows (12x for 4 rows) is the worst offender.

## Follow-up: tuned speculative verification (2026-10-30)

The canonical development tree is `/home/ajkerchum/FreeToken-ROCm`, branch
`flash-next`; the RX 6800 benchmark mirror is `/home/ajkerchum/ft-pack`.
Do not select another serving tree merely because an old launcher names it.
The other branches remain available as `official/*` refs, with local bundles and
dirty-file archives under `/home/ajkerchum/ft-backup-20261030`. Remote source-tree
archives are under the same path on the guest. No old directories were deleted.
Preserving a branch is not the same as integrating its features: the newer
DeepSeek V4.1 engine remains a separate code line and is not validated by these
Flash-Next numbers.

Two changes after the earlier MTP table restored throughput above 40 tok/s:

- QSA uses the measured decode split geometry for 2-8 verify rows on gfx1030,
  instead of the prefill geometry that underfilled the GPU.
- Small GEMV supports up to eight rows and uses measured hyper-connection tile
  configurations, avoiding the five-row rocBLAS fallback.

Both changes retain FP32 accumulation. The GGUF expert matvec also accumulates
in C++ `float`; quantized integer dot products and FP16 stored outputs are
distinct from the accumulation type. Changed reduction geometry can change
rounding, so this does not promise identical token sequences.

Short prompt: 96 input tokens, 256 requested output tokens, greedy; samples are
from `/tmp/ft-pack-bench/e8-*.out` and `e10-*.out` on the guest. Every arm below
uses packed GPU slots, every host expert pinned/prewarmed, memory ratio 0.96,
128k KV reservation, prefill bias 0, and no predictor prefetch.

| MTP configuration | Decode bias | Samples (tok/s) |
|---|---:|---|
| fixed depth 3 | 0.8 | 45.82, 46.64, 45.79 |
| adaptive depth capped at 3 | 0.8 | 44.91, 45.49, 42.80 |
| fixed depth 3 | 0 | 33.82, 33.60, 33.95 |
| fixed depth 3 | 1 | 44.18, 42.30, 45.23 |
| fixed depth 3 | 2 | 46.99, 46.55, 48.29 |

At 32,451 input tokens, fixed depth 3 / bias 0.8 measured 44.89 and 41.07 tok/s
(`e8-long-k3`). These are decode rates after prefill, not prefill throughput.
Depth 3 is the best measured depth in this sweep, not a general optimum.
Bias 2 is the fastest measured setting but has not received the MTP quality
check that bias 0.8 has; retain bias 0.8 as the working recipe.

A fresh invocation of the checked-in runner at bias 0.8 measured 47.99, 48.75,
and 48.11 tok/s (`results-e12-confirm.jsonl`). Its three output hashes match
the corresponding `e8-k3` samples. Timing varied between runs; this is a
reproduction of the configuration, not another kernel improvement.

The MTP QA probes at bias 0 and 0.8 each scored 23/24, missing the same question
as plain decode. This small probe does not establish quality parity. Unbiased
MTP reproduced its own hash across three samples but differed from plain
unbiased decode. Batch-shape rounding is a possible explanation, not a proven
diagnosis of that difference.

Reproduce with an activated environment and this checkout on `PYTHONPATH`:

```bash
export MODEL=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
export DRAFT=/path/to/mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf
bash benchmarks/run_flash_next_coder.sh mtp
# Plain control, same host/GPU pool budget and bias:
bash benchmarks/run_flash_next_coder.sh plain
# Long-context decode (actual prompt length is reported by the harness):
PROMPT_REPEATS=720 DECODE=128 RUNS=2 bash benchmarks/run_flash_next_coder.sh mtp
```

The host-specific compiler headers and runtime library paths are environment
setup, not additional algorithm flags. Use one HIP runtime consistently.

## Memory limits

- The pinned pool takes 23.4 GiB of a 39 GiB guest. The sampler saw 4.7 GiB available at
  the low point; `FT_TIER_PREWARM` reads 23 GiB through the page cache while pinning and
  pushed swap to full for about two minutes at startup, then recovered. No OOM, but there
  is little room for anything else on the guest.
- The prefetch / predictor work in `daslab-bias-aware-prefetch.md` stays off: with no host
  stalls it has nothing to hide.
