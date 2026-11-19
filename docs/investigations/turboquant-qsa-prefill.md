# TurboQuant QSA prefill GEMM (RX 6800)

**Status:** experimental and opt-in. `FT_QSA_TURBOQUANT_GEMM=1` enables the tiled GEMM
path for TurboQuant QSA prefill. Without it, TurboQuant uses the existing per-row sparse
attention path. `FT_QSA_GEMM=0` still disables both GEMM paths.

Measured 2026-09-29 on an RX 6800 (`gfx1030`), with model
`Qwen3.8-Flash-Next-UD-IQ3_XXS` from
`/home/ajkerchum/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf`.

The path retains the packed cache, gathers only pages in each tile's union, decodes those
pages to temporary GEMM buffers, and applies the original per-row token masks. Keys remain
in their rotated TurboQuant space; values decode to model space. A tile whose estimated
working set exceeds 128 MiB falls back to sparse attention. The estimate
includes decoded buffers and decode temporaries, while measured total workspace can also
include the full-Q rotation and union/mask bookkeeping.

## Current validation and dispatch

The server-capacity guard is removed. With the opt-in flag, short prefill chunks can
use GEMM even on a 128k-context server; oversized tile unions still fall back under the
128 MiB workspace estimate. The compressed cache and decode path are unchanged.

The early-stop attribution is retracted. The user also observed early stops with FP16
KV and substantial disagreement between identical FP16 runs at bias 0 (KL up to 0.83
at 40k). This raw-text first-token probe does not establish a GEMM kernel bug, and did
not justify disabling the optimization server-wide. The nondeterminism remains a
separate investigation.

GEMM retains FP32 scores, softmax probabilities and PV accumulation.
Regression tests cover close large scores that model-dtype rounding previously erased,
and small probabilities that underflowed before multiplication by large values. Adjacent
sparse fallback ranges are coalesced so an all-sparse kernel invocation preserves the
original batch's split-K profile. Dispatcher tests now ensure the opt-in path is available
at 128k capacity while preserving the master flag, small-row and graph-capture guards.
The QSA, chunked-prefill and request/accounting suites pass against the updated serving
checkout: 66 passed, 1 skipped (FlashInfer is absent on this ROCm host).
The two opt-in long-capacity cases fail against the previous server-wide guard.

### Frozen-input layer replay

`benchmarks/replay_turboquant_qsa.py` replays saved Q, selections, packed KV, page tables
and quantization metadata without rerunning the model or selector. It compares both
kernels against FP32 decoded-cache attention on up to 64 worst/uniform sampled rows.
One reference rounds Q/K/V to model dtype before FP32 arithmetic to match kernel inputs;
the other retains unrounded FP32 inputs. Oracle sampling is not an exhaustive proof.

| Saved capture | Budget | GEMM / sparse rows | Max GEMM-sparse error | Relative L2 error vs rounded FP32, GEMM / sparse |
|---|---:|---:|---:|---:|
| Layer 27, 512 rows | 128 MiB | 512 / 0 | 0.0078125 | 0.000198 / 0.000207 |
| Layer 47, 8192 rows | 128 MiB | 0 / 8192 | 0 | 0.000207 / 0.000207 |
| Layer 47, 8192 rows | 256 MiB diagnostic | 6400 / 1792 | 0.001953125 | 0.000207 / 0.000207 |

Both kernels produced bit-identical outputs over three repeated calls on each frozen
capture. No non-finite outputs were observed. The 256 MiB budget is diagnostic only:
it exercises mixed dispatch, but is slower (1.85 s versus sparse 0.61 s) and is not
deployed. Production keeps the 128 MiB limit. The 512-row short-context capture takes
5.29 ms through GEMM versus 33.80 ms through sparse; these are isolated kernel timings,
not whole-model throughput.

### Larger row tiles and cheaper sparse fallback

`FT_QSA_GEMM_TQ` selects consecutive query rows per GEMM tile (accepted values 16, 32, 64,
128, 256 and 512); the default remains 32. On the RX 6800, the refreshed 512-row layer
capture measured 2.88 ms at TQ64 versus
4.17 ms at TQ32 (31% lower latency), with sparse at 34.16 ms. TQ64 is repeat-stable and
has rounded-FP32 relative L2 error 1.978e-4 versus 1.981e-4 for TQ32. The two GEMM tile
sizes are not bit-identical: max absolute difference is 0.0078125, RMS 7.20e-6, and 962
fp16 elements differ. This remains an opt-in tradeoff pending broader capability testing.

The all-fallback 8,192-row capture exposed unnecessary mask construction: each tile group
built a large GEMM token mask and gathered physical pages before checking whether the
workspace fit. The dispatch now deduplicates selected pages into a compact per-tile
membership bitmap, checks the workspace, and only builds masks/page gathers for GEMM groups.
On the RX 6800 this reduced the measured fallback overhead versus direct sparse from about
27 ms to 8.5 ms at TQ64. The refreshed all-sparse timing was 616.69 ms for TQ64 versus
608.18 ms sparse; TQ32 was 625.30 ms versus 607.36 ms sparse. Fallback outputs are exactly
the sparse outputs. With the updated code, the 512-row capture measured 2.88 ms at TQ64
versus 4.17 ms at TQ32, with zero repeat variance for both.

Two post-change 8k first-token runs measured 32.04 s at TQ64 and 32.67 s at TQ32 on the
same warmed 128k-capacity server setup (about 2% faster). This is one run per tile size,
so it is not strong enough to change the default; TQ64 remains selectable through the
environment variable. The 32-token cached follow-ups use decode and are not evidence about
the prefill tile. On the RX 6800, all 29 QSA kernel tests and both generic GEMM attention
tests pass, including a regression assertion that oversized fallback tiles do not build a
GEMM mask.

A packed-mask prototype stored each page's token selection as two 32-bit words and used
`atomic_or` to preserve duplicate/idempotent indices. It passed the membership and attention
correctness tests, but did not improve latency: the 512-row capture measured 2.97 ms (TQ64)
and 4.43 ms (TQ32), versus 2.88 and 4.17 ms with the boolean mask; the 256 MiB TQ32 mixed
capture measured 1.89 s versus the earlier 1.85 s. The prototype was removed, and production
keeps the boolean mask.

The all-fallback workload is dominated by the sparse kernel, so the RX 6800 (`gfx1030`)
now has a shape-scoped TurboQuant sparse profile for Flash-Next QSA (24 query heads,
2 KV heads, head dimension 256, selection width 2051): `BLOCK_N=16`, one split, eight
warps, and the existing two pipeline stages. On a captured 32k-context layer, this was
4.08-5.45x faster than the default sparse profile across 32-1,024 query rows. At 8,192
rows, two independent captures measured 4.95-4.98x speedups (about 122-140 ms versus
605-696 ms). Maximum output difference from the default profile was 0.001953125, with
RMS around 3e-5; repeat outputs were stable and the sampled decoded-cache FP32 oracle
remained within the prior error range. These are single-layer replay timings, not
whole-model prefill measurements. The profile does not apply to FP16 KV, other
architectures, explicit tuning, or different QSA shapes.

The sparse kernel also used to recompute each selected key's decoded-code norm on every
query row. Cache writes now fold that normalization into a per-key scale (FP32), removing
the repeated 256-element reduction from QSA sparse attention, QSA GEMM decode, and generic
TurboQuant attention. On the same 8,192-row capture, this reduced the tuned sparse replay
from about 140.5 ms to 122.8 ms (12.6%); versus the original wide-tile profile the combined
change is about 5.7x. The max difference from the old path was 0.001953125, RMS 7.97e-6,
and the sampled rounded-FP32 relative L2 error was unchanged to the reported precision.
On a one-row, 32k-context replay, sparse latency also fell from 0.578 ms to 0.513 ms
(11%).
FP32 scale metadata costs two additional bytes per key/head/token; KV budget accounting
includes this increase. FP16 scale storage showed no additional material speed gain and
increased the oracle error, so production keeps FP32 metadata. The RX 6800 QSA-kernel and
generic Triton-attention suites pass with the new cache representation (107 passed).

The GEMM-prefill dispatcher also checked workspace for each eight-tile group, causing 32
host/device count synchronizations on the 8,192-row all-fallback replay. Increasing the
group to 16 is now automatic only for the same RX 6800 Flash-Next TurboQuant shape. On a
512-row capture where GEMM fits, paired latency fell 24% (2.77 ms to 2.24 ms); outputs
remain within the existing tolerance. On the 8,192-row all-fallback capture, wrapper
latency fell about 2%. Group 32 gave no material further benefit. Other devices and
explicit group settings retain their prior behavior. FWHT query rotation was also checked
around the sparse path and lost by about 1%, so it remains disabled there.

### Fused TurboQuant gather and decode

The PyTorch profile of the 512-row layer replay showed the GEMMs were not the only meaningful
cost: packed K/V gathers, nibble extraction, centroid lookup, norm/dequantization and masking
were issued as many separate tensor operations. `_turboquant_gather_decode_kernel` now fuses
page gather, 4-bit unpack, K normalization, V dequantization and inactive-token clearing for
one KV head into one Triton launch. `FT_QSA_TQ_FUSED_GATHER=0` retains the old implementation
for A/B checks; fused gather/decode is the default when the experimental TurboQuant GEMM path
is enabled. The GEMM path itself remains opt-in.

On the RX 6800 (`gfx1030`), the 512-row layer-27 capture (TQ64, 128 MiB) improved from 2.86 ms
to 2.29 ms median (20% faster). The 8,192-row layer-47 mixed capture at a diagnostic 256 MiB
budget (TQ32, 6,400 GEMM rows and 1,792 sparse rows) improved from 1.84 s to 1.52 s (17%
faster); this diagnostic budget remains slower than all-sparse and is not deployed. Repeated
calls were stable. On the 512-row capture, fused and original GEMM outputs were bit-identical.
On the larger mixed capture, max absolute difference was 0.001953 and RMS was 4.30e-6 across
the output; relative L2 error versus rounded decoded-FP32 attention was 2.058e-4 fused versus
2.069e-4 original.

Two fresh-server 8k first-token pairs used the same Flash-next IQ3 model, TurboQuant cache,
128k context capacity and 0.8 routing bias, with TQ GEMM enabled and TQ32. Baseline times were
32.24 s and 31.78 s; fused times were 30.50 s and 30.70 s (means 32.01 s vs 30.60 s, 4.4%
faster). Cached 32-token follow-ups averaged 1.295 s baseline and 1.245 s fused. These are
only two runs per arm, so treat the end-to-end result as directional; frozen-input replay is
the stronger kernel-level comparison. Both benchmark servers were stopped by the runner.
The RX 6800 QSA kernel/backend/GEMM set passes 84 tests with 1 skipped. Coverage includes
both gather paths and dense/FWHT rotation across FP16/BF16 and GEMM tiles from 32 to 512.

A fused-path tile sweep on the 512-row capture measured 5.47/3.00/2.22/2.05/2.06/2.01 ms
for TQ16/32/64/128/256/512 (group 8). At TQ64, group sizes 1/2/4/8 measured 10.11/5.42/
3.02/2.22 ms. TQ512 and TQ128 outputs were bit-identical on this capture; the larger tiles
remain opt-in via `FT_QSA_GEMM_TQ`. However, fresh-server 8k first-token times did not show an
end-to-end win: TQ64 averaged 30.57 s over two runs, TQ128 was 30.79 s for one run, and the
recent fused TQ32 pair averaged 30.60 s. Keep TQ32 as the default until a longer or repeated
serving benchmark shows a meaningful benefit. The layer capture is short and does not
represent the mixed sparse-fallback behavior at larger contexts.

### Query rotation FWHT experiment

The dense query rotation is a signed normalized Hadamard transform. A Triton FWHT kernel
was added behind `FT_QSA_TQ_FWHT_Q_ROTATE=1`; it is disabled by default, and the service
passes the Hadamard marker only for TurboQuant's generated rotation. On the RX 6800 512-row
capture, fused KV decode plus dense Q rotation measured 2.24 ms. FWHT measured 2.54-2.61 ms
across 1/2/4/8 Triton warps, so this Triton variant loses 13-17% and must remain off there.
All FP16/BF16 fused/unfused decode x dense/FWHT rotation combinations pass the sparse
attention comparison tests.

A standalone Windows HIP port using shared-memory butterflies was also compared against
rocBLAS SGEMM on the RX 7900 XTX (gfx1100). It measured 0.0872 ms dense vs 0.0400 ms FWHT
for 12,288 query-head rows, and 1.683 ms vs 0.606 ms for 196,608 rows (2.18x/2.78x faster),
with max output difference 0.001953 in FP16. This is an algorithm-level HIP microbenchmark,
not a measurement of the Triton production kernel; no gfx1100 production win is claimed.
The result suggested a native HIP implementation was worth testing, while FreeToken's
default dispatch remained on dense rocBLAS rotation.

A HIP wave-shuffle variant keeps all butterflies within an AMD wave in registers and uses
shared memory only for cross-wave stages. In the Windows HIP microbenchmark it was
bit-identical to the shared-memory FWHT and 1.17-1.41x faster on the RX 7900 XTX; a
standalone ROCm build on the RX 6800 measured 1.17-1.25x. The native PyTorch-extension
integration was then tested and discarded: repeated RX 6800 replays of the captured QSA
layer were slower than dense rotation (2.319 ms vs 2.240 ms for the full TQ64 GEMM, and
0.279 ms vs 0.185 ms for the isolated rotation call). Therefore no production HIP FWHT
dispatch remains. The standalone result is useful as an algorithm-level benchmark, but
does not establish a serving win. The Triton FWHT remains separately opt-in and also
loses to dense rotation on the RX 6800.

Reproduction on the RX 6800:

```bash
FT_QSA_TQ_FUSED_GATHER=1 FT_QSA_TQ_FWHT_Q_ROTATE=0 \
  PYTHONPATH=/tmp/freetoken-turboquant-test/python \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/replay_turboquant_qsa_tune.py \
  /tmp/flashnext-qsa-32k-compare.pt --gemm-tq 64 --repeats 5 --compare-fwht-q-rotation

FT_QSA_TQ_FUSED_GATHER=1 FT_QSA_TQ_FWHT_Q_ROTATE=1 FT_QSA_TQ_FWHT_NUM_WARPS=4 \
  PYTHONPATH=/tmp/freetoken-turboquant-test/python \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/replay_turboquant_qsa_tune.py \
  /tmp/flashnext-qsa-32k-compare.pt --gemm-tq 64 --repeats 5 --compare-fwht-q-rotation
```

Reproduction on Windows PowerShell with the HIP SDK:

```powershell
.\run_hadamard_qrotate.ps1 -Repeats 100 -Trials 9 -HipArch gfx1100
```

On the test host:

```bash
PYTHONPATH=/tmp/freetoken-turboquant-test/python \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/replay_turboquant_qsa.py \
  /tmp/flashnext-qsa-32k-compare.pt /tmp/flashnext-qsa-32k-mixedchunk.pt

PYTHONPATH=/tmp/freetoken-turboquant-test/python \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/replay_turboquant_qsa.py \
  /tmp/flashnext-qsa-32k-mixedchunk.pt --gemm-mib 256
```

Remote outputs: `/tmp/tq-qsa-restored-replay-{128,256}.jsonl`. These earlier layer
captures are not the user's actual Claude Code request.
The two serving attention files are synced, with the guard-era files backed up under
`/tmp/freetoken-tq-gemm-restored-backup.azZVxx`.

### Restored short-prefill timing

Fresh server per arm, same saved prompts and warm-up sequence, IQ3_XXS, TurboQuant
4-bit KV, 128k reserved/context capacity, and 0.8 bias for decode and prefill:

| Prompt | Flag on | Flag off |
|---|---:|---:|
| 9,223 tokens | 32.65 s | 35.03 s |
| 32,752 tokens | 86.84 s | 86.65 s |

These are single end-to-end request-duration measurements to the first token, after
warm-up. Removing the capacity guard restores about a 7% short-prompt benefit in this
pair. The 32k measurement shows no gain. First-token choices and KL are not used as
kernel correctness criteria; that validation uses the frozen-input replay above.
No decode kernel or cache-format changes are made in this revision.

The flag-on server rebuilt GGUF kernels during startup; timings above exclude startup.
The flag-off control was run afterward with the same source and compiled kernel cache.
The served checkout has the same attention source as this tested checkout, and the
server is left stopped at the user's request.

```bash
REPRO_LABEL=/tmp/backend-tq-repro-1-restored \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/repro_tq_backend.py 1
REPRO_LABEL=/tmp/backend-tq-repro-0-restored \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/repro_tq_backend.py 0
```

The runner uses `/tmp/freetoken-turboquant-test`, private port 8134 and one output
token for uncached timings, followed by a cached request for up to 32 tokens. Model,
memory ratio, cache and warm-up details are recorded in the historical reproduction
section below. Logs/probability dumps use `/tmp/backend-tq-repro-{0,1}-restored.{log,jsonl}`.

### Separate nondeterminism investigation

Frozen QSA replay is deterministic in the cases above. The GGUF grouped MoE prefill
path uses floating-point atomics through both `scatter_add_transposed` and
`Tensor.index_add_`, independently of routing bias. Repeating these operations on
fixed synthetic FP16 expert outputs and fixed weights demonstrates output variation:

| Operation | Repeats | Max FP32 variation | Max differing FP16 output elements |
|---|---:|---:|---:|
| `scatter_add_transposed` | 20 | 3.58e-7 | 380 |
| `index_add_` | 20 | 2.38e-7 | 27 |

The case uses eight experts, 512 shared token rows and hidden size 2048. This identifies
a nondeterministic reduction in the real prefill implementation, but that isolated test
alone does not prove a full-model KL contribution. The intervention below supplies
full-model evidence for one controlled case. No serving MoE code is changed here.
Remote reproducer: `/tmp/check_moe_reduction_stability.py`.

### Controlled full-model MoE KL intervention

Four fresh servers replayed the same saved 32,752-token code prompt: two with the
original atomic reductions and two with fixed-order sums. The IQ3_XXS checkpoint,
FP16 KV, sparse attention (`FT_QSA_GEMM=0`), 128k capacity, 8192-token chunks,
2070-expert GPU cache and zero routing bias were held fixed. Each server first ran
the same reversed 8k-file warm-up. Full vocabulary logits were captured before sampling;
KL was computed with FP64 log-softmax, without truncation or decimal rounding.

| Within-mode comparison | KL(A || B) | KL(B || A) | Max absolute logit difference |
|---|---:|---:|---:|
| Original atomics, two fresh runs | 0.001251988 | 0.001371485 | 2.459839 |
| Fixed-order sums, two fresh runs | 0 | 0 | 0 |

SHA-256 fingerprints localize the first atomic drift to the first MoE call, at the
end of the first 8192-token chunk: input activations, expert IDs and routing weights
are bit-identical, but the MoE outputs differ. Across the four chunks, all 192 MoE
outputs differ between atomic runs; 188 later inputs, expert-ID tensors and routing
weight tensors differ. In the fixed-order pair, all 192 calls match on every recorded
field, and the complete final logit vectors are bit-identical. Both pairs select
end-of-turn; that token choice is not the correctness criterion.

The diagnostic changes only grouped expert output accumulation: within each already
planned expert group, it visits experts in fixed order and adds each expert's unique
token contribution with `index_select` / `index_copy_`, excluding padded rows by the
existing per-expert counts. It leaves the expert GEMMs, activation functions, weights,
group planning, routing algorithm and attention implementation unchanged. Downstream
routing may differ as a consequence of perturbed activations; it is not artificially
frozen. The helpers match serial CPU accumulation exactly on a padding test case.

This controlled intervention demonstrates that MoE reduction order contributes to
full-model KL and removes the observed repeat variation in this 32k case. It does
not establish an additive percentage of KL, guarantee determinism for all shapes,
or explain the user's larger historical KL of 0.83 at 40k. That original experiment
used a different attention/prompt sequence and requires its own controlled replay.
Atomic versus fixed-order run A has KL 0.003186016, showing that choosing a stable
sum order also changes the numerical result; repeatability is not proof of better
model quality.

Instrumentation exists only in temporary launcher scripts, not the serving source.
The diagnostic prompt durations were 92.58 / 92.69 s for atomics and 95.87 / 96.80 s
for fixed sums. They include layer hashing and are not production performance numbers.
All diagnostic servers are stopped; no MoE implementation is deployed or committed.

Remote artifacts:

- `/tmp/moe_kl_probe_cli.py`: temporary fixed-order intervention and layer fingerprints.
- `/tmp/run_moe_kl_probe.py`: private-port 8135 server runner and cleanup.
- `/tmp/verify_moe_kl_reduction.py`: serial-sum/padding correctness check.
- `/tmp/analyze_moe_kl_probe.py`: full-vocabulary FP64 KL and fingerprint comparison.
- `/tmp/moe-kl-{atomic,stable}-{a,b}.{log,trace.jsonl,logits.pt}`: all four runs.
- `/tmp/moe-kl-{atomic,stable}-summary.json`: within-mode comparisons.

```bash
/home/ajkerchum/.venvs/ft/bin/python /tmp/run_moe_kl_probe.py atomic a
/home/ajkerchum/.venvs/ft/bin/python /tmp/run_moe_kl_probe.py remaining
/home/ajkerchum/.venvs/ft/bin/python /tmp/analyze_moe_kl_probe.py \
  /tmp/moe-kl-atomic-a /tmp/moe-kl-atomic-b
/home/ajkerchum/.venvs/ft/bin/python /tmp/analyze_moe_kl_probe.py \
  /tmp/moe-kl-stable-a /tmp/moe-kl-stable-b
```

The runner refuses to overwrite existing artifacts; use new run tags for repeats.

### Historical server-context guard replay (guard removed)

Fresh flag-on/off runs of the saved code benchmark, with the guard and the same
128k context/cache settings and 0.8 expert bias:

| Prompt | Flag on duration | Flag off duration | Estimated first-token KL(on || off) |
|---|---:|---:|---:|
| 9,223 tokens | 35.00 s | 35.62 s | 0.000028 |
| 32,752 tokens | 88.38 s | 88.26 s | 0.0480 |

Both fresh 32k arms select end-of-turn: 76.3% on and 87.4% off. Cached follow-ups
also stop, with estimated KL 0.0457. Crucially, the fresh flag-off run differs from
the earlier flag-off baseline by KL 0.767 and flips its first token. These observations
show substantial variation between separate runs even without TurboQuant GEMM; they
do not establish the cause of that variation or prove the Claude Code symptom is gone.
The now-removed guard dispatched to sparse regardless of the flag, so these measurements
did not exercise GEMM and cannot validate its correctness or performance.
KL estimates use rounded top-256 log probabilities, not complete vocabulary dumps.

Artifacts: `/tmp/backend-tq-repro-{0,1}-context.{log,jsonl}` on the test host;
the intermediate prompt-only guard used suffix `1-guarded`. Only the two attention
source files are updated in the serving checkout, with originals backed up under
`/tmp/freetoken-turboquant-fix-backup.DGTfJp`.

## Historical prototype results

One 8,192-token service run per arm, same prompt and startup settings (7,168 new tokens plus
1,024 cached tokens):

| Path | Request to first token | Decode TG | Output hash |
|---|---:|---:|---|
| Sparse | 19.37 s | 19.57 tok/s | `4b53cd2e6bf4` |
| TQ GEMM | 15.70 s | 18.07 tok/s | `df9bf28f59ec` |

These are exploratory single runs. They show lower measured first-token latency and lower
decode TG for the GEMM arm in this pair; the output hashes differ. The GEMM result predates
the final opt-in environment gate and the more conservative tile grouping, so it is not a
measurement of the final default configuration. The server logs are preserved remotely as
`/tmp/tq-qsa-sparse-ttft-flashnext-serve.log` and
`/tmp/tq-qsa-gemm-ttft-flashnext-serve.log`.

An isolated synthetic benchmark used 256 rows, D=256, 24 query heads, 2 KV heads, random
TurboQuant codes, and dispersed 2,048-token selections. Timings are one run after warmup;
workspace is the increase over persistent allocations:

| Context | Path | Time | Workspace |
|---:|---|---:|---:|
| 8,192 | TQ GEMM, final grouping | 17.50 ms | 106 MiB |
| 8,192 | Sparse | 36.19 ms | 30 MiB |
| 131,072 | GEMM dispatch with oversized-group fallback | 39.29 ms | 66 MiB |
| 131,072 | Sparse | 37.59 ms | 30 MiB |

The long-context arm falls back because the tile estimate exceeds the budget. Before the
guard, the 131,072-token union selected a Triton softmax with `BLOCK=131072`; compilation
was interrupted after about 90 seconds without a result. The guarded path completed, with
about 4.5% overhead over direct sparse attention in this synthetic shape. These synthetic
indices do not reproduce the model's selector distribution, and the workspace cap is a
per-GEMM estimate rather than a hard bound on all function temporaries.

## Reproduction

### Early end-of-turn investigation

The user reports premature termination when Claude Code reviews `~/backend` with the
TurboQuant GEMM flag enabled. A fresh replay of the saved raw code-completion benchmark
also changes the first token at 32,752 input tokens:

| First-token distribution | Sparse | TQ GEMM | Diagnostic FP32 GEMMs |
|---|---:|---:|---:|
| `<\|im_end\|>` | 28.4% | 92.5% | 22.4% |
| Two newlines | 71.4% | 7.4% | 77.1% |
| Request duration | 87.69 s | 88.88 s | 96.16 s |

The top-256 estimate of KL(GEMM || sparse) is 0.925; the captured source distribution
contains 99.9923% of the probability mass. Both paths terminate immediately at 9,223
tokens. At 32,752 tokens both cached follow-ups terminate, with end-of-turn probability
62.5% for sparse and 96.0% for GEMM. This observes a first-token difference between
separate arms, but run-to-run nondeterminism prevents attributing it to the flag.
It does not reproduce the full Claude Code request.

The replay starts a fresh server per arm, reverses `/tmp/pf-8k.txt` for warm-up, sends
the 8k prompt twice (1 and 32 output tokens), then sends the 32k prompt twice. Prompt
text is `[32k]\n` + `/tmp/pf-32k.txt` + `\n\nSummarize what this code does.` The latter
file has SHA-256 `03b2efb46fa47d4623458db05b446b9229bec5e7f6f9acee7906096d8483679c`.
Settings are IQ3_XXS, 131072 reserved/context tokens, memory ratio 0.96, radix cache,
no speculative decode, and both `FT_ROUTE_BIAS` and `FT_ROUTE_BIAS_PREFILL` set to 0.8.
The prompts and existing probability dumps may have been overwritten by later runs;
these fresh measurements do not reproduce the earlier quoted probabilities exactly.

Remote artifacts: `/tmp/repro_tq_backend.py`, `/tmp/backend-tq-repro-{0,1}.log`,
and `/tmp/backend-tq-repro-{0,1}.jsonl`. The default GEMM flag remains disabled.
The targeted QSA TurboQuant tests passed on the RX 6800: 3 passed, 22 deselected
(`pytest tests/models/qwen4_exp/test_qsa_kernels.py -k 'turboquant_qsa_gemm or turboquant_qsa_sparse' -q`).

An isolated launcher `/tmp/tq_fp32_cli.py` promotes the QK inputs, score/probability
buffers, and PV inputs to FP32, then casts the result back to model dtype. Decoded K/V
and rotated Q retain the production rounding before promotion. It reduces the 32k
first-token KL estimate against sparse from 0.925 to 0.0114 and restores the sparse
arm's first token. Its cached follow-up continues into `<think>` and code analysis.
This probe cannot establish intermediate rounding as the cause. It is not a validated
production fix: cached first-token KL is still 0.104, and FP32 loses the performance benefit (9k
prefill takes 34.25 s versus sparse 34.30 s and standard GEMM 31.57 s). These are single
end-to-end runs; expert routing bias and cache state can also amplify differences.
Artifacts have the suffix `1-fp32`; this diagnostic predates the direct kernel tests above.

### Original timing reproduction

On the RX 6800 test host, using the test checkout at `/tmp/freetoken-turboquant-test` and
the venv at `/home/ajkerchum/.venvs/ft`:

```bash
FT_QSA_GEMM=0 PYTHONPATH=/tmp/freetoken-turboquant-test/python \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/bench_flashnext_ttft.py \
  --code /tmp/freetoken-turboquant-test --label tq-qsa-sparse-ttft \
  --target 8192 --runs 1 --port 8130

FT_QSA_GEMM=1 FT_QSA_TURBOQUANT_GEMM=1 \
PYTHONPATH=/tmp/freetoken-turboquant-test/python \
  /home/ajkerchum/.venvs/ft/bin/python /tmp/bench_flashnext_ttft.py \
  --code /tmp/freetoken-turboquant-test --label tq-qsa-gemm-ttft \
  --target 8192 --runs 1 --port 8130
```

The original measured GEMM run used `FT_QSA_GEMM=1` before the dedicated opt-in variable
was added. The equivalent opt-in variable was confirmed to load as enabled; the full service
was not rerun after the final workspace grouping adjustment.
