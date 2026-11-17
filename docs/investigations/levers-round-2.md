# Second round of levers: deploy, DeepSeek norm, requant recheck, and the compiler items

RX 6800 (gfx1030). Flash-Next Coder IQ1_M with MTP depth 3, the shortlist draft head and route skip 0.12 (the live LAN
configuration); DeepSeek V4.1 Flash with its recorded fast recipe (`benchmarks/run_dsv41_flash.sh`).

## A measurement fix first

`benchmarks/mtp_draft_serve.py` reported "ms per step" as the server's tokens per verify step divided by greedy tok/s. The server's
counters are cumulative over every request (greedy, sampled and the QA set), and sampled requests accept drafts at a different rate,
so an arm whose sampled acceptance rose read as a slower greedy step. That made the fast Hadamard rotation look 1.6 ms slower on
Flash-Next while its profile showed less GPU time. The harness now takes the greedy phase's own counters (the difference of the
cumulative `MTP:` lines printed during it) and reports greedy and sampled tokens per step separately. Earlier ms-per-step
comparisons between arms whose text differs should be read with that in mind; profiles were not affected.

## 1. Deploying to the live server

`~/ft-stream` now carries commit `30f14e8`'s Python (engine, fusion, layers, models, speculative, kvcache, attention, kernel), the
benchmarks and the tests; the previous code is in `~/archive/ft-stream-code-before-deploy-20261116.tgz`. Serving (old against new,
alternating, two each): greedy 58.3-58.5 to 59.1-59.2 tok/s, **sampled 53.2-53.5 to 57.7-57.8 tok/s (+8%)**, QA 20/20, draft
acceptance 0.653 to 0.668. Profiled graph step: 60.2 to 56.9 ms span, 42.3 to 40.0 ms of kernels; the sparse attention kernel went
from 234 to 158 us a call (tuned settings plus the fast query rotation) and the expert copies from 77 to 62 us.

## 2. DeepSeek's generated sublayer norm

On in `run_dsv41_flash.sh` (`FT_DSV41_GENERATED_NORM=1 FT_FUSE_NORM_Q8=1`). 1.49x the RMSNorm + quantize pair in isolation and
bit-identical; served it is inside the noise (20.6/21.5 off, 21.2/21.4 on, mean tok/s of ten decodes), QA 24/24 in every arm.

## 3. The MTP head's packed Q8_0 boundary

Already explained (`fusion-four-targets`): the library path quantizes the boundary's activations to q8_1 and the generated kernel
keeps them in floats, so their outputs differ by more than rounding and the generated one is the closer to exact. Only its speed was
open; with split-K it is 1.13x the library at two rows and still slower at four, so it stays on the library.

## 4. Dense projections requantized to IQ4_NL at load

Rechecked on the deployed tree, three repeats each, interleaved:

| arm | ms per step | greedy tok/s | sampled tok/s | drafts accepted | tokens per step |
|---|---:|---:|---:|---:|---:|
| baseline | 50.6 / 50.5 / 50.8 | 59.1 / 59.2 / 58.9 | 57.8 / 57.5 / 57.5 | 0.668 x3 | 2.99 |
| Q6_K to IQ4_NL | 48.0 / 47.5 / 47.9 | 60.9 / 60.9 / 60.1 | 55.1 / 54.3 / 53.5 | 0.645 / 0.634 / 0.628 | 2.92 / 2.89 / 2.88 |

(ms per step here is the old mixed estimate; the ratios between arms are what matter.) The step is 5.5% shorter and acceptance
falls in every repeat, well outside the baseline's (which repeats exactly). Greedy gains 2-3%; sampled, which is what the live
server mostly serves, loses 4-7%. It stays off, as the first evaluation concluded.

## 7. One q8_1 quantization per activation

Every quantized GEMV quantized its own input, so a MoE block's shared expert and routed experts quantized the same activation
twice. `ggml.shared_q8()` marks a region where the activations do not change (a MoE block's forward, on both models); inside it,
`ggml.q8_of` quantizes each activation once and every reader takes those blocks. Outside a region nothing is shared: a Triton or ggml
kernel can rewrite a reused buffer without bumping its version, so a cache with a wider reach could hand back stale blocks. The
routed experts needed new extension ops (`mul_mat_id_q8`, `mul_mat_id_glu_q8`); a prebuilt library without them still works, the
experts then quantize as before. `FT_SHARE_Q8=0` turns sharing off.

The extension had not been rebuildable on the bench host since its OS upgrade removed `/opt/rocm` (the tree's `.inc` links dangle).
It now builds in about two minutes with the private header set in `~/verify/inc` on `CPATH`, in an isolated cache directory; the
tested library is at `/tmp/ggml-prebuilt/freetoken__ggml/` (the live server still loads `~/ft-prebuilt`). 724 GPU tests pass with
it; `test_real_rows_match_cpu_dequant[IQ1_S]` fails with both the old and the new library.

Audited at graph capture (every quantization, with the activation's identity): Flash-Next's verify graph goes from 217 quantize
launches to 168; DeepSeek saves one per layer (40). Serving, greedy ms per step with the corrected harness: 49.6 / 50.1 / 49.7 off,
49.5 / 49.3 / 49.6 on, about 0.3 ms (0.6%), with identical text (the same blocks). The rest of the quantizations are of distinct
activations; fewer of them needs producers that write q8_1 (the generated norm and boundary already can), one call site each.

## 8. Choosing the dense GEMV per shape

The small-row Triton GEMV is now a tunable (`small_gemv`: backend `small` or `library`, and its tiles), keyed by weight shape, dtype
and row count. Unquantized linears consult the measurements whatever `FREETOKEN_SMALL_GEMV` says; the flag only decides what an
unmeasured shape does (and the hand table `flash_next_gemv_config` is where a search starts). With `FT_FUSION_MISSES=path` a run
writes every (kernel, shape, rows) it met without a measurement, and `benchmarks/fusion_tune.py --misses path` tunes exactly those:
the bring-up step for a new model or GPU.

## 9. Structured constant weights

Recognized by the kernels that use them rather than by the compiler: `turboquant.hadamard_rotation` tags its tensor, and the rotation
sites (DeepSeek attention and store, Flash-Next QSA and TurboQuant) take the fast transform. One more site is new: DeepSeek's
decode-sized TurboQuant store now runs as one program per row (norm, transform, codes) instead of reading the 1 MiB rotation for
every row. A compiler-level weight kind would only pay once a traced graph multiplies by such a matrix; none does today.

## 6. The single-graph DeepSeek boundary

The 60 us finish kernel was scalarization, not lanes redoing shared work: the comb block of the 24 gate logits existed only as four
renamed windows, each a small static axis the code generator unrolls, so every Sinkhorn step was emitted once per element (2,481
lines, 174 loads, 32 exponentials). Three changes, all general:

- **`unflatten`** (IR op): one axis read as two, row-major. The comb window is now the `[4, 4]` it is, as in the separate gates graph.
- **The finish kernel's program axis** is the innermost axis of its largest store (the gate matrix's columns), not the first 4-wide
  axis it met (the pre gates beside it, which left both matrix axes unrolled). 457 lines, 35 loads, 4 exponentials.
- **Deterministic axis choice in row kernels.** Ties between equal axes were broken by set order, which follows Python's string
  hashing and so differs per process: the same graph compiled to a 430-line or a 1,137-line kernel, 5.1 or 22.6 us, under a
  different tuning key, depending on the run (found when the separate gates kernel timed 4x slower in one process). Ties now go to
  the innermost axis of the largest store. Every model kernel's key was checked stable across eight hash seeds, and Flash-Next's
  tuned boundary kernels keep their keys.

Result (`benchmarks/fusion_dsv41_mhc.py`, eight cold layers): the boundary and its gates as one graph with split-K, three kernels
(streams, statistic, layer input, norm and q8 blocks; partial gate sums; their sum and the gate math), 19.7 / 19.3 / 18.9 / 18.9 us at
2 / 4 / 8 / 16 splits against 19.4 us for the hand kernels, gates within 2.4e-7 of the hand path and the norm bit-identical. Parity:
the compiler now builds this boundary, Sinkhorn included, as fast as the hand kernels from the formula. It is not wired into the model
(0.5 us a boundary is 0.04 ms a step).

## 10. Launch settings of the remaining hand kernels

DeepSeek's attention keyed its tuning by the candidate width, a runtime argument that grows with the context (128 window rows at
first), so short contexts never found the entry measured at 640. It is now keyed by a power-of-two bucket, with a case per bucket.

Tuned this round (`fusion_tune.py --misses` on what a Flash-Next and a DeepSeek run recorded, plus the width buckets and QSA prefill
rows), RX 6800, against each kernel's built-in settings:

- DeepSeek attention, by width bucket 128 / 256 / 512 / 1024: 66.6 / 87.0 / 127.4 / 212.8 us to 50.0 / 68.4 / 104.9 / 163.6 us.
- QSA attention at prefill rows: 63.5 to 13.8 ms at 512 rows, 230 to 54 ms at 2,048 (one pipeline stage, fewer warps); every value
  within one fp16 step of the built-in settings' result. Against the live server's AMD prefill flag the margin is smaller.
- The small GEMV at Flash-Next's verify-row shapes: 2,560 x 2,560 at 2-4 rows 37.7 to 20.2 us, 640 x 2,560 14.2 to 9.4 us,
  10,240 x 2,560 154 to 117 us; one-row shapes 0-10%.

Serving the new table (`levers-round-2-decode.json`, `levers-round-2-prefill.json`; not deployed):

| | ms per step (greedy) | greedy tok/s | sampled tok/s | drafts accepted |
|---|---:|---:|---:|---:|
| previous table | 49.2 / 49.5 | 59.5 / 59.1 | 57.7 / 57.8 | 0.668 |
| new table | 49.1 / 49.2 | 58.6 / 58.5 | 56.0 / 55.8 | 0.638 |

The step is about 0.2 ms shorter. The new GEMV tiles add in another order, which changes the text, and on these 16 prompts the
drafts were accepted 0.03 less often: the size of the drift a rounding-level change gives either way. A larger prompt set is needed
before calling it systematic. These entries are kept out of `tuned.json` for now (`levers-round-2-small-gemv-tuning.json`, merge them back to use them); the live server keeps the previous table.

Time to first token, 10.6k-token prompts after warm-up: previous table 18.0-18.15 s, new table 18.0 s (the GEMM prefill path does
most of the work), new table with `FREETOKEN_QSA_GEMM_PREFILL=0` 17.4-17.55 s (3% faster: the tuned sparse kernel now beats the
GEMM path at this length). The 3.9k-token prompt is the first long one each server sees and includes compiling the new launch
configurations (5.6 s before, 6.1-6.8 s after); it needs a repeat to read.

## Follow-up validation

The automatic DeepSeek benchmark is available through
`benchmarks/fusion_dsv41_mhc.py --auto-select`. On the RX 7900 XTX it
validated all three split-K candidates against the graph reference. The
candidate medians in their least favorable runs were 27.12, 27.04 and
27.35 us for 4, 8 and 16 splits, versus 17.70-17.76 us for the paired hand
path. A new process with `--auto-select --prepare-only` retained the saved
fallback. These timings describe the XTX's automatic search with 64 calls
per captured graph. The earlier RX 6800 result used a different GPU and
timing protocol.

`python benchmarks/qsa_prefill_crossover.py --rows 256 512 --contexts 4096 10624`
compares warmed sparse and tiled prefill on identical synthetic TurboQuant
K/V and indices. Seven alternating timing pairs include host dispatch and
synchronization. All 16 cases passed output parity. At 4,096 context the
tiled path was 3.88-8.19x faster. At 10,624 the tiled path was 5.56-7.71x
faster for sliding selections and close to sparse for scattered selections
(0.98-1.14x). The tiled path can use its internal sparse fallback. The
synthetic sweep motivates checking the page-union distribution on actual
prompts before changing the serving selector. Raw timings and per-tile page
counts are in [qsa-prefill-crossover-7900.jsonl](qsa-prefill-crossover-7900.jsonl).

For the RX 6800 small-GEMV A/B, make a baseline copy of `fusion/tuned.json`
with the keys from `levers-round-2-small-gemv-tuning.json` removed. Use
`FT_FUSION_TUNED` to point each arm at its table and
`SAMPLED_SEEDS=1234,2345,3456` to pair seeds across arms. Run with MTP depth
3 on an isolated benchmark server. `FIDELITY=4` adds matched text-prefix
windows with verify counters. The results include per-request integer
counters, accepted drafts by position and a prompt-clustered bootstrap
interval for sampled throughput relative to the first arm.

Completed RX 6800 A/B with the deployed Flash-Next Coder IQ1_M configuration,
MTP depth 3, shortlist `top65536+16384`, route skip 0.12, and 131,072 reserved
KV tokens. The baseline used the deployed table with exactly the 21 small-GEMV
entries removed. One warmed server per arm ran the same 16 greedy requests and
48 sampled requests at temperature 0.7, 200 generated tokens each. The
instrumentation recorded exact verify counters at request completion. The
baseline ran first, so the prompt bootstrap interval does not account for
effects of server order.

| metric | entries off | entries on |
|---|---:|---:|
| Greedy tok/s | 59.42 | 58.40 |
| Estimated greedy ms/verify step | 50.25 | 50.57 |
| Greedy draft acceptance | 66.51% | 65.48% |
| Sampled tok/s, seed 1234 | 57.85 | 55.73 |
| Sampled tok/s, seed 2345 | 52.38 | 56.56 |
| Sampled tok/s, seed 3456 | 53.88 | 55.19 |
| Sampled tok/s, pooled mean | 54.71 | 55.83 |
| Sampled draft acceptance | 60.35% | 61.17% |
| QA | 20/20 | 20/20 |
| Exact replay windows against baseline text | 22/32 | 21/32 |

The prior sampled slowdown repeated at seed 1234. Across all seeds the
average paired relative change was +2.66% with a prompt-clustered 95%
bootstrap interval of -1.65% to +8.69%. One prompt averaged +35.0% and the
median prompt averaged -1.66%. Excluding the largest positive prompt changed
the paired mean to +0.50%. These results leave the sampled throughput effect
uncertain. The 32 replay windows restart from baseline text prefixes and
measure downstream text agreement and aggregate draft acceptance. They do
not identify the first divergent draft token.

[Per-request measurements and replay results](levers-round-2-small-gemv-sampled-ab-6800.json).
