# Flash-Next decode: two rocBLAS GEMVs were half the GPU time

**Result:** plain decode on the RX 6800 disk-tier service went from 19.6 to 34.0 tok/s on
the short prompt, and from 14-16 to 26.4 tok/s on the long one. Measured 2026-09-24,
`Qwen3.8-Flash-Next-IQ2_S-Q2SYM`, the service in
[disk-tier-expert-prefetch.md](disk-tier-expert-prefetch.md).

## Finding it

Host-callback timing (`FT_TIER_STATS` now logs time inside the admission host nodes)
showed that disk and file-cache reads were only 13-20% of a token: 6.5 ms of 52 ms short,
14 of 70 long. An eager profile
(`FT_PROFILE_DECODE=200,16,<path> FT_PROFILE_SHAPES=1`) found the rest:

| op | calls / token | us / call | ms / token |
|---|---:|---:|---:|
| `aten::mm [1,6144] x [6144,2560]` (GDN `ssm_out`) | 36 | 536 | 19.3 |
| `aten::mm [1,2560] x [2560,512]` (MoE router) | 48 | 83 | 4.0 |

54% of GPU time was these two fp16 rocBLAS GEMMs, run as large Tensile tiles at M=1.

- **`ssm_out` was served dense.** The GGUF stores GDN value heads in ggml's tiled order,
  so the reader permutes `ssm_out`'s input columns. IQ2_XS blocks are 256 wide and a head
  is 128, so the packed bytes could not be permuted, and the weight was dequantized to
  fp16. It now stays packed in the file's column order and the module gathers its
  6144-wide input into that order (`linear_attn.out_in_perm`, one `index_select`).
- **The router went through `nn.Linear`.** `Qwen4ExpMoE` now uses the Triton small-M
  GEMV, like the Qwen3.5 MoE router.

## Numerics

Against the previous plain path, over the divergence harness's prompts:

| change | median | p99 | max |
|---|---:|---:|---:|
| router only | 0.094 | 1.17 | 1.81 |
| router + packed `ssm_out` | 0.19 | 3.31 | 4.86 |

These are drifts in the top-1 logit. The packed path quantizes `ssm_out`'s input to
q8_1, as llama.cpp does for every IQ2_XS matmul, on top of a 2-bit weight. Output is
coherent. `FT_GGUF_DENSE_MODULES=linear_attn.out_proj` restores the dense weight.

## Consequence for MTP

Compute is ~1.7x faster, so a verify round's extra expert reads now weigh more:

| tok/s | short | long |
|---|---:|---:|
| plain | 34.0 | 26.4 |
| MTP, adaptive depth up to 3 | 41.2 | 22.3 |
| MTP depth 1 | 39.1 | 22.4 |

A depth-1 round spends ~31 ms on disk, against ~6 ms for a plain token.

The selector (`speculative/depth.py`) now also considers depth 0, a plain step. On the
long run it still settles on depth 2 (22.4 tok/s): inside the MTP configuration a plain
step costs 52.5 ms, not a plain server's 38 ms. Three things add to it:

- the draft head still runs, to keep a draft ready;
- verify rounds churn the expert cache (13 ms of disk against ~6);
- the head and the verify graphs take ~130 GPU cache slots.

On this model, disk-tier MTP pays on the short, repetitive run (41.1 against 34.0) and
not on the long run (22.4 against 26.4).

A plain step whose next round is also plain now skips the draft: the head only refreshes
its attention state (`Qwen4ExpMTPHead.refresh_kv`: KV and QSA index keys, no MoE, mixer
or lm_head), so a later draft still attends to every position. Long run 22.4 -> 24.0
tok/s (short 41.0). A depth-0 step inside the MTP configuration now costs 47.9 ms,
against 52.5 before and 38 in a plain server. What remains is mostly cache churn from the
verify rounds in between (10.8 ms of disk against ~6).

## Second pass: small GEMVs, IQ2_XS dot product, launch floor

Measured with `FT_PROFILE_DECODE` (`FT_PROFILE_SORT=count` for a table by call count) and
a per-shape MMVQ microbenchmark (random packed weights, M=1, inside a CUDA graph).

- **Every dense M<=4 linear on HIP now uses the Triton small GEMV**
  (`kernel/triton/small_gemv.dense_linear`), not rocBLAS. This covers the QSA indexer's
  BF16 `index_qk_proj`, at 85 us a call under rocBLAS.
- **IQ2_XS dot product (`vec_dot_iq2_xs_q8_1`): dp4a with a carry-free sign negate.**
  ROCm has no packed-byte compare or subtract, so the signs come from a 16-entry byte-mask
  table and `(g ^ s) + (s & 0x01010101)`. That is exact because IQ2_XS grid bytes are
  never 0. Outputs are bit-identical to the vendored scalar version:

  | shape (M=1) | before | after |
  |---|---:|---:|
  | GDN in, 6240 x 2560 | 32.2 us | 20.8 us |
  | ssm_out, 2560 x 6144 | 29.9 us | 19.2 us |
  | attention q+k, 12800 x 2560 | 49.9 us | 37.9 us |
  | shared expert gate/up, 1280 x 2560 | 11.1 us | 9.2 us |
  | hyper-connection down, 320 x 10240 | 12.3 us | 10.4 us |

  Plain decode, short prompt: 35.3 -> 36.7 tok/s.
- Rows per IQ2_XS MMVQ workgroup (`GGML_CUDA_MMV_Y` 1/2/4/8) made no difference on gfx1030.
- **IQ2_S expert decode has an architecture-specific row-tile win.** A native HIP sweep of
  the production `moe_vec_q` kernel at Flash-Next's `2560 x 1280`, top-k 10 shape found
  `MMV_Y=16` about 6.6% faster than 1 on the RX 7900 XTX, but 1.8% slower on the RX 6800.
  Outputs were bit-identical on both. FreeToken keeps this behind
  `FT_GGUF_IQ2S_MMV_Y16=1`, gated to gfx1100 and that exact single-token shape; there is no
  end-to-end TG result yet. See the [benchmark notes](../../benchmarks/windows_hip/README.md).
- **IQ2_S gate/up plus SwiGLU is now one kernel.** The same Flash-Next shape was bit-exact
  against separate matvec plus activation and 1.10x faster on the XTX, 1.21x on the RX
  6800 in the native HIP probe. A graph A/B through the actual FreeToken GGUF route on the
  RX 6800 measured 81.15 us separate vs 72.07 us fused (1.126x), including Q8_1 input
  quantization, down projection, route reduction, and allocation. The path is opt-in with
  `FT_GGUF_FUSED_IQ2S_SWIGLU=1` and restricted to that one-token shape. A full-model A/B
  on Qwen3.8-Flash-Next-IQ2_S-Q2SYM showed no decode gain: 10.03 vs 9.90 tok/s eager and
  23.50 vs 23.32 tok/s with disk-tier graphs enabled (separate vs fused), with the same
  greedy output hash. The synthetic operator win does not translate into an observed TG
  win, so the path remains off by default. Reproduce with
  [`bench_gguf_iq2s_swiglu.py`](../../benchmarks/bench_gguf_iq2s_swiglu.py).
- A second small-GEMV sweep compared the three decode shapes in
  `flash_next_gemv_config` on the RX 6800. It exposed a large row-tile waste: these decode
  calls have `M=1`, but the kernel reserved four rows. On the RX 6800 (PyTorch 2.10.0+rocm7.0,
  Triton 3.8.0), paired HIP-graph timings (300 replays x 9 trials) with random dense FP16
  weights showed that an `M=1` tile improved all three shapes:

  | shape | previous launch | tuned launch | latency | speedup |
  |---|---:|---:|---:|---:|
  | 336 x 10240 | 2/2048/4, `BLOCK_M=4`: 20.38 us | same, `BLOCK_M=1`: 16.84 us | -17% | 1.21x |
  | 512 x 2560 | 2/1024/2, `BLOCK_M=4`: 15.01 us | same, `BLOCK_M=1`: 12.90 us | -14% | 1.16x |
  | 640 x 2560 | 4/1024/2, `BLOCK_M=4`: 15.62 us | 2/1024/2, `BLOCK_M=1`: 13.21 us | -15% | 1.18x |

  Every candidate was checked against `torch.nn.functional.linear` (`rtol=2e-3`, `atol=2e-2`).
  The RX 6800 now defaults to one row only for `M=1`; other row counts and architectures keep
  the four-row tile. The 640x2560 dispatch also uses `BLOCK_N=2`. This is a kernel-only gain,
  not yet an end-to-end serving claim. Reproducible harness:
  [`bench_small_gemv_tune.py`](../../benchmarks/route_bias_profile/bench_small_gemv_tune.py).
- **Launch floor.** A trivial kernel costs 2.8 us inside a HIP graph on the RX 6800, and a
  Flash-Next decode token runs ~2,800 kernels. Of those, 531 are `quantize_q8_1`, one per
  packed matmul, and ~900 are the hyper-connection mix/combine chain (twice a layer).
- **Split-K MMVQ for thin matrices (4 waves per row) was tried and reverted.** Hyper-
  connection down went from 10.4 to 9.5 us, and `ssm_out` got slower (19.2 -> 23.6 us).
  Thin GEMVs sit at a two-kernel floor (quantize + GEMV), not at their arithmetic.
- **Disk-tier admission host nodes: ~66 us each, 48 a token (~3.2 ms, ~12%).** Measured in
  a HIP graph (`kernel + D2H/H2D copies` 11.9 us, `+ empty host node` 62.5 us per layer).
  A graph cannot skip the node on a layer without GPU misses (~31 of 48 on the short
  prompt). Stream-memop waits are not captured on this HIP (the PLE disk backend probes
  them and falls back to launch-gating). A device-side skip would therefore need a
  GPU-side spin on a pinned flag, answered by a host poller thread.

## Third pass: q8_1 activations from their producers

A packed GEMV quantizes its fp16 input to q8_1 (one launch per matmul, 531 a token).
Now:

- the C++ op splits into `ggml_quantize_q8_1` and `ggml_mul_mat_vec_q8`;
- a fused GGUF module with several packed runs (GDN in_proj, attention qkv) quantizes
  once;
- the hyper-connection rmsnorm, silu and gate-mix kernels and the shared expert's
  `silu_and_mul` write q8_1 blocks next to their fp16 output (`kernel/triton/q8_1.py`,
  bit-identical to the CUDA quantizer). The blocks ride on the output tensor
  (`layers/q8_act.py`) to the GEMV.

Plain decode is identical to before (zero logit drift over 1,024 tokens against
`FT_Q8_FUSE=0`). Short prompt: 36.7 -> 37.9 tok/s.

Same session (the long run's absolute numbers move with page-cache state between
sessions):

| tok/s | short | long |
|---|---:|---:|
| plain | 37.8 | 23.4 |
| MTP adaptive, depth up to 3 | 47.9 | 26.0 |

MTP now wins on both prompts. Admitting draft-only experts as least recently used
(`FT_SPEC_COLD_DRAFT`) was tried and removed: short 42.3, long 25.9. Accepted drafts
reuse those experts.

## Fourth pass: admission without host nodes

Captured decode graphs admitted each MoE layer's GPU-cache misses through a host function
node: ~66 us a layer (51 us of it the node itself), 48 layers a token, including the ~31
without a miss. Now (`kernel/admit_spin.py`, `csrc/admit/admit_spin.cu`, default on ROCm,
`FT_ADMIT_SPIN=0` to disable):

- a one-block kernel reads the miss count and returns at once when it is zero;
- otherwise it posts the miss list into coherent pinned memory (`hipHostMallocCoherent`)
  and spin-waits for a C++ poller thread, which runs the host tier's `ensure` under the
  GIL and writes the host slots back;
- the spin is capped at 5 s wall clock (`s_memrealtime`). On timeout the kernel flags an
  error, the step computes garbage and the engine raises, so it cannot hang the GPU.

A standalone harness measured a 5.3 us handshake (13.9 us with the Python callback),
against a 66 us host node. It also exercised the timeout path (poller stopped: the
kernel returns after the cap). Output is bit-identical to the host-node path (zero drift
over 1,024 tokens).

| tok/s (same session) | short | long |
|---|---:|---:|
| plain, host nodes | 37.8 | 23.4 |
| plain, spin admission | 40.9 | 24.6 |
| MTP adaptive, host nodes | 47.9 | 26.0 |
| MTP adaptive, spin admission | 50.0 | 25.4 |

## Prefill

A 2k-token prefill forward (eager profile, `FT_PROFILE_PHASE=prefill`) was ~19 s of GPU
time:

| part | GPU s | share |
|---|---:|---:|
| dense IQ-type linears through MMVQ, 6 rows a launch (no MMQ kernel for IQ quants) | 6.7 | 35% |
| routed experts through the per-(token, expert) `moe_vec_q` kernel | 5.1 | 27% |
| expert staging copies host -> GPU | 4.5 | 23% |
| QSA sparse attention | 1.5 | 8% |
| GDN chunked recurrence | 0.9 | 5% |

Fixes:

- **Chunk size.** `--moe-cache-auto` never budgeted for the prefill chunk: on the
  disk-tier service a ~2k-token prompt OOMed (8192-token chunk, ~0.2 GB headroom). The
  engine now probes activation growth with dummy prefills and caps the chunk. With a disk
  tier it also reserves VRAM for prefill (default 2 GB, at most 1/8 of the card). Every
  chunk re-streams the experts it routes to, so the chunk size is the prefill speed.
- **Dense IQ linears** with more than 64 rows dequantize once and run one GEMM.
- **Routed experts** with at least 16 rows per routed expert run as grouped GEMMs: groups
  of up to 8 experts of similar load are dequantized (IQ2_XS by the CUDA dequantizer,
  Q2_0/Q2_0_SYM by a new Triton one) and batched with `torch.bmm`, and results accumulate
  into an fp32 [T, H] buffer.

The small-batch IQ2_XS dense-linear crossover was measured on the RX 6800 for the
`6240x2560` and `12800x2560` shapes and the actual IQ2_S-Q2SYM tensor shape `6144x2560`.
Against six-row MMVQ chunks, dequantization plus the existing `W @ X.T` GEMM was slower at
16 rows (0.87-0.92x), then faster at 24 rows (1.24-1.34x), 32 rows (1.47-1.83x), and 48-64
rows (3.1-4.2x). The IQ2_XS dequant/GEMM threshold is therefore 23 rows on gfx1030 for these
three shapes; other architectures and GGUF types retain the 64-row threshold because their
crossover has not been measured here. A fresh 30-replay x 9-trial run reproduced the 16-row
slowdown and the 24-row win. The IQ2_XS `640x2560` shared projection crossed over later: 48
rows was nearly even (1.055x), while 52, 56, and 64 rows measured 1.15x, 1.23x, and
1.36x. The measured IQ2_XS `640x2560` shared projection therefore uses a 51-row threshold
on gfx1030; all other shapes, types, and architectures retain the 64-row default unless
listed above. The actual packed tensor's p99/RMS/max absolute error at 52 rows was
0.0083/0.0029/approximately 0.03. This remains a synthetic-activation single-linear check,
not a full-model quality result.
Synthetic operator outputs have p99 absolute drift around 0.4 and RMS around 0.15 from
replacing Q8_1 activation GEMV with FP16 GEMM. Replaying the actual IQ2_XS
`blk.0.attn_gate.weight` from Qwen3.8-Flash-Next-IQ2_S-Q2SYM with seeded Gaussian activations
reduced this to p99 0.0146, RMS 0.0050, and max 0.053 at 24 rows. This is still a single
linear with synthetic activations, not a full-model quality result. Reproduce with
[`bench_gguf_dequant_gemm_crossover.py`](../../benchmarks/bench_gguf_dequant_gemm_crossover.py)
and its `--gguf` / `--tensor-name` options.

Correction: a native HIP probe was also built for the RX 7900 XTX, but it calls `rocblas_hgemm`
directly. Production `_dense_gemm` uses PyTorch matmul followed by a Triton transpose, so this
is not the same GEMM path; its crossover numbers conflict with the Python-wrapper result and
must not be used to set dispatch thresholds. A fresh Windows HIP SDK 7.2 run (500 graph replays
x 11 trials) measured 0.15-0.94x for the 6240-output shape and 0.16-1.12x for 12800 outputs
through 64 rows, again with synthetic packed weights. No gfx1100 threshold is inferred from
that probe. Reproduce with
[`run_iq2xs_crossover.ps1`](../../benchmarks/windows_hip/run_iq2xs_crossover.ps1).

| prefill tok/s | ~630 tokens | ~2.5k | ~7.5k |
|---|---:|---:|---:|
| before (384-token chunks at 0.96) | ~43 | OOM | OOM |
| chunk fit + 2 GB reserve | ~50 | 107 | 134 |
| + dequant GEMMs + grouped experts | 58 | 149 | 283 |

Decode is unchanged (40.7 tok/s). Prefill numerics move from q8_1-activation GEMVs to fp16
GEMMs. Against the previous path, first-generated-token logits drift: median 0, p99 3.8.

Then:

- The disk-tier prefill fill gathers experts the GPU slot cache already holds device to
  device. Disk reads per 8k chunk fell from 4-9 GiB to 1.3 GiB.
- The grouped gate_up GEMM runs as `W @ x^T`. On gfx1030, rocBLAS runs `bmm(x, W^T)` over
  the dequantized row-major weight at ~4 TF/s and `bmm(W, x^T)` at ~9-12 TF/s; down, at
  K = 640, is already fast as `x @ W^T`.

| prefill tok/s | ~630 tokens | ~2.5k | ~7.5k |
|---|---:|---:|---:|
| + GPU-resident experts + flipped gate_up | 57-60 | 166-168 | 305 |

Where a prefill spends its time now:

- **~630 tokens:** ~11 s wall, 4.9 s of GPU. The chunk routes to ~95% of every layer's
  experts, so it moves ~25 GB (disk / page cache -> pinned -> PCIe); GPU-side staging
  copies alone are 2.0 s. Grouping experts at 4 rows each instead of 16 did not help
  (56.5 vs 59.7 tok/s).
- **~7.5k tokens:** ~20 s of GPU (eager). Grouped expert GEMMs are 32% (~115 GFLOP/s
  before the flip), and QSA sparse attention is 25% (the per-row split-K decode kernel
  runs for every prefill row, ~100 GFLOP/s).

## QSA prefill attention as batched GEMMs

The per-row QSA kernel (`_qsa_sparse_paged_gqa_splitk_kernel`) runs one program per
(query row, KV head), each gathering that row's ~2k selected tokens. On a 7.5k-token
prefill it was 25% of GPU time (404 ms a layer). The selections of neighbouring rows
nearly coincide. Dumping one prefill's selections (`FT_QSA_DUMP=<path>`), with a row
selecting ~55 of its visible 64-token blocks:

| rows per tile | union of blocks | K/V loads / | extra work |
|---:|---:|---:|---:|
| 4 | 57.7 | 3.8x | +5% |
| 8 | 58.5 | 7.5x | +6% |
| 32 | 59.0 | 29.9x | +7% |

- **A Triton tiled kernel** (5 rows x 12 heads per program, exact per-row token masks) was
  correct and no faster (421 vs 404 ms). It scaled with 1/tile rows because on gfx1030
  (no matrix units) Triton's `tl.dot` runs ~0.9 TFLOP/s: compute-bound, not load-bound.
- **As rocBLAS batched GEMMs** (`qsa_gemm_attention`), with tiles of 32 rows, 8 tiles a
  batch:
  - gather the union's pages once per KV head, straight into GEMM layout;
  - one Triton row kernel does scale, the per-row token mask and softmax in fp32;
  - PV, then `index_copy_` back.
  - Result: 119 ms a layer (3.4x), max abs error 0.002 vs the per-row kernel (fp16
    scores). Permuting a gathered [page, token, head, dim] block had run at ~26 GB/s and
    cost more than the GEMMs; per-head gathers fixed that.

Prefill batches of 256+ rows use it (`FT_QSA_GEMM=0` disables). Prefill tok/s:
~630 tokens 61, ~2.5k 164, ~7.5k 369 (from 305).

The TurboQuant variant remains opt-in (`FT_QSA_TURBOQUANT_GEMM=1`). Replaying the saved
32k final-chunk capture (layer 47, 7,162 rows, 2,051 selected indices per row) on the RX
6800 showed that the production 128 MiB budget routes every row to sparse fallback, with
both 16- and 32-row tiles. Raising the diagnostic budget to 512 MiB enables GEMM for all
rows, but the full wrapper took 1.64 s versus 0.61 s for sparse attention (two replays per
arm); max output difference was 0.00196, RMS 7.4e-5. Do not raise the budget or enable this
TurboQuant GEMM path for this workload based on these measurements. At the production cap,
the latest wrapper replay was 0.617 s versus 0.612 s for sparse attention; it computes no GEMM
and retains a small planning overhead. The wrapper now delays query rotation and union
compaction until after a tile passes the workspace check. It matched sparse fallback exactly
at the production cap and matched the sparse/oracle paths within the errors above when GEMM
was forced. Coverage instrumentation counts unique query IDs so padding in the final row tile
is not reported as extra GEMM work.

## Prefill: layout work

- **MoE transposes in Triton** (`kernel/triton/moe_prefill.py`). The flipped gate_up GEMM
  needs its gathered rows transposed and its result transposed back. torch's strided
  copies ran at ~26 GB/s (21% of a 7.5k-token prefill). A gather-transpose (6x faster
  than torch's) and a silu_and_mul that reads the transposed GEMM output replace them.
  7.5k 369 -> 383 tok/s, 2.5k 164 -> 179.
- **Dense GEMMs by row count** (`layers/gguf._dense_gemm`). On gfx1030 rocBLAS runs
  `x @ W^T` at 4-6 TF/s for 64-1024 rows, but `W @ x^T` (x^T as a view) at 15-25 TF/s at
  every size, and `x @ W^T` at ~25 TF/s from 2k rows up. Below 2k rows the dequantized
  path runs `W @ x^T` and a Triton transpose.
- **Q4_K and the other MMQ types** dequantize once and use that path from 256 rows: MMQ
  ran ~12 TF/s. 2.5k tokens 179 -> 190 tok/s.

| prefill tok/s | ~630 | ~2.5k | ~7.5k |
|---|---:|---:|---:|
| start of the day (0.96 memory ratio) | ~43 | OOM | OOM |
| now | 61 | 190 | 385 |

## Prefill: overlapping the disk reads

The disk-tier log now reports read and chunk time per prefill chunk. Reads were not
overlapped: the look-ahead layer's experts were read on the main thread before the
current layer's expert GEMMs were queued, so the GPU idled behind the host.

| prompt | chunk | reading |
|---|---:|---:|
| ~630 tokens | 10 s | 7.5 s |
| ~2.5k | 13 s | 7.5 s |
| ~7.5k | 19 s | 7.8 s |

The look-ahead fill now splits into:

- a plan on the main thread (host-tier bookkeeping; `claim_free` claims pool slots);
- a read on a worker thread (`fill_claims` and the misses into the pinned stage), after
  the previous copy out of that stage has retired;
- the H2D/D2D copies, queued when the layer is waited on.

Output is byte-identical to the synchronous path (`FT_PREFILL_ASYNC=0`). Short and
mid-length chunks now take as long as their reads.

| prefill tok/s | ~630 | ~2.5k | ~7.5k |
|---|---:|---:|---:|
| synchronous reads | 61 | 190 | 385 |
| async look-ahead reads | 71 | 256 | 485 |

These benchmarks run with an empty GPU expert cache (the startup probe resets it, and
`max_tokens=1` requests never decode), so every chunk reads ~29.5 GB. With a warm cache,
the GPU-resident experts (~1/3) are gathered device to device.

## Prefill: GDN kernel tiles for RDNA2

The fla chunked GDN kernels carry NVIDIA-tuned tiles. On gfx1030 (no matrix units) the
same kernels run 1.3-3.3x faster with smaller tiles and more warps. At a 7.5k-token
prefill of Flash-Next's 48 value heads, per layer:

| kernel | NVIDIA tile | RDNA2 tile | time |
|---|---|---|---:|
| `chunk_fwd_o` | BK 128, BV 64, 4 warps | BK 32, BV 64, 8 warps | 17.4 -> 7.8 ms |
| `chunk_gated_delta_rule_fwd_h` | BV 32, 4 warps | BV 16, 8 warps | 15.8 -> 4.9 ms |
| `recompute_w_u` | 4 warps, 3 stages | 2 warps, 1 stage | 8.6 -> 6.8 ms |

Outputs are identical: the divergence harness trace is byte-identical. They apply on
gfx103x only (`fla.utils.is_rdna2`, from Triton's driver target, so CUDA is not
initialized at import). The `SGLANG_GDN_CHUNK_H_*` env knobs still override
`delta_h`. Prefill at ~7.5k tokens 485 -> 545 tok/s; shorter prompts are read-bound.

## Where a long prefill stands (7.5k tokens, one chunk)

~13-14 s wall with ~9 s of overlapped reads; 12.3 s of GPU time (eager profile):

| part | GPU s | note |
|---|---:|---|
| grouped expert GEMMs | 3.4 | ~35 TFLOP (48 layers x 0.74), ~10 TF/s |
| expert staging copies | 3.1 | on the copy stream, mostly overlapped |
| dense GEMMs | 2.2 | ~37 TFLOP, ~17 TF/s |
| GDN | 0.8 | |
| gathers / index_add / sort | ~1.0 | |

The GEMMs are near what rocBLAS reaches on this card (15-27 TF/s); 512 experts at ~150
tokens each keep the expert GEMMs small. Up to ~2.5k tokens a chunk is bound by its
~29.5 GB of expert reads (~3.5 GB/s from page cache + virtual disk). More read threads
(16, 32) did not help.

Grouped down projection as `W @ a` (kept, `FT_MOE_DOWN_FLIP`, default below 256 padded rows):
1.4x faster in isolation at ~150 rows per expert and 7.5% faster per MoE layer in a 7.5k-token
microbench (99 vs 107 ms), but no end-to-end change on this VM (524 vs 542 tok/s, 13.2-14.3 s
chunks either way): shaving GPU time off the expert GEMMs does not shorten a chunk that waits
on staging and reads. Kept for hosts with faster storage or more page cache. Greedy output on
7.5k/2.8k-token chats differs from the old path no earlier than the old path differs from
itself run to run (atomic fp32 accumulation in both); `tests/moe/test_grouped_down_flip.py`
checks both layouts against a per-token reference.

### RDNA2 transposed scatter geometry (2026-10-05)

The flipped down-projection layout ends with an atomic scatter from `[experts, hidden, rows]`
into the fp32 token output. On the RX 6800, the production 64x64/4-warp launch measured
56.1/100.6/183.5 us for 64/128/256 rows. Taller tiles with narrower row coverage improved
the production wrapper to 40.6/78.0/147.1 us (28%/22%/20% faster), with maximum output error
below 1e-6. The gfx1030 dispatch now selects 16x256/4 warps through 64 rows, 16x256/8 through
128, and 32x256/8 above that. Existing tests compare both grouped layouts to the per-token
reference, and new dispatch tests protect the gfx1030 selection and gfx1100/NVIDIA fallback.
At intermediate row counts 160/192/224, the selected launch measured 95.9/110.9/129.4 us
and was within 2% of the fastest swept candidate at each size. Set
`FT_MOE_RDNA2_SCATTER=0` to force the previous geometry for A/B tests or rollback.

The RX 7900 XTX keeps 64x64/4: its Windows HIP scatter microbenchmark measured 95.6 us at
128 rows, versus 157.2 us for 16x256/256 threads. This is a kernel-only improvement; a full
prefill throughput A/B on the RX 6800 used two control/tuned pairs at 7,672 prompt tokens
(6,648 new, 1,024 prefix-cached), TurboQuant 4-bit KV, bias 0.8, one decode request, and a
fresh server per arm. The prefill chunk times were 19.50/17.21 s control and 17.50/17.31 s
tuned; the paired direction was inconsistent. Mean TTFT was 18.50 vs 17.54 s, but decode
throughput was 17.06 vs 17.14 tok/s. These runs do not establish an end-to-end benefit: disk
read and wait time were nearly unchanged, and chunk-to-chunk spread was larger than the
paired difference. Keep the dispatch based on its repeatable kernel-level win, not on a
serving-speed claim. The harness stopped each server; the RX 6800 GPU is idle.

## Prefill tier fills as DMA, and a warm GPU cache (2026-09-25)

The disk-tier prefill fill moved staged and pooled expert rows into the GPU buffer with the
zero-copy index kernel. In isolation it and DMA both reach ~25-28 GB/s on this link, but
during prefill the kernel's ~3 s per 7.5k chunk runs on compute units beside the GEMMs.
The fill now issues `copy_` DMA per run of consecutive rows (`FT_TIER_DMA`, default on;
more than 128 runs per bank falls back to the kernel). tok/s at ~630 / ~2.5k / ~7.5k:

| | 630 | 2.5k | 7.5k |
|---|---:|---:|---:|
| cold GPU cache, kernel | 70.4 | 259 | 523 |
| cold GPU cache, DMA | 68.7 | 266 | 566 |
| warm GPU cache, kernel | 86.3 | 301 | 585 |
| warm GPU cache, DMA | 83.7 | 304 | 582 |

"Warm" is `bench_prefill.py --warm-tokens 512`: a decode first fills the GPU expert cache
(7374 slots, ~30% of experts), and prefill then gathers ~26% of a long chunk's rows device to
device. Every earlier number here was cold, because `max_tokens=1` requests never populate
the cache; warm is what a second turn of a conversation sees and is 10-20% faster. The page
cache cannot be prewarmed usefully on this VM: 32.2 GiB of experts against 30 GB of RAM.

## Queue each layer's copies from the reader thread (2026-09-25)

A timeline of a warm 7.5k-token chunk (`FT_PROFILE_TRACE=1` exports the torch profiler
trace next to the table) showed the compute stream idle 5.7 of 16.5 s (stack profiling
inflates the chunk). The largest share, 1.6 s in 68 gaps of 10 ms or more, sat behind the
next layer's H2D copies: the look-ahead read finished on its worker thread, but its copies
were only queued from `wait_prefill_layer` when the layer's GEMMs needed them, so ~20-30 ms
of PCIe per layer ran with nothing to overlap. The reader thread now queues the copies
itself as soon as its read lands (`FT_FILL_IN_READER`, default on; its work runs under
`torch.inference_mode()`, which is thread-local).

Two smaller fixes on the way: the fill no longer builds its index tensors with blocking
copies when DMA does the copying, and the GPU-cache gather's indices are pinned. Neither
moved the numbers alone. Queuing from `release_prefill_layer` instead helped only +3%: by
then the next layer's read is rarely done, and blocking on it holds back the next layer.

Warm GPU cache, tok/s at ~630 / ~2.5k / ~7.5k: 88-92 / 306-312 / 596-613 before, 89 / 328 /
695 after (chunks ~12 -> 10.2-11.0 s). Greedy chat output on 7.5k / 2.8k-token prompts stays
coherent and diverges from earlier runs no sooner than runs of the old path diverge from
each other. The prefill log now also reports how long the main thread waited on reads.

## What idle is left in a warm long chunk (2026-09-26)

Stack-free timeline, warm 7.5k chunk: compute stream busy 9.28 of 11.23 s. Idle 1.95 s:
0.48 s in ~100k sub-10 us launch gaps (only fewer kernels shrinks this), ~0.3 s behind
expert copies whose reads finish late (a third look-ahead buffer would hide it), ~0.15 s in
the grouped MoE's host syncs, and ~0.6-0.9 s of Python host time spread over thousands of
30 us-1 ms gaps.

The grouped MoE now syncs once per layer (a fixed-size `bincount` instead of
`unique_consecutive`, which synced for its own output size) and plans every group's padded
rows on the host in one pass, gathering tokens and routing weights once per layer; each
group launches ~9 ops instead of ~17. Interleaved A/B (2 x 5 runs each): 2.5k prompts
308/325 -> 332/339 tok/s (smaller groups, where host overhead showed), 7.5k 685/666 ->
678/653 (GPU-bound, within noise).

## Fuse hyper-connection combine and next RMSNorm (2026-10-05)

Qwen4 hyper-connections used a combine kernel to write the updated residual streams, then
the next mix launched grouped RMSNorm to read and normalize them. `hc_combine_norm` now
performs both in one launch and writes the Q8_1 activation blocks alongside the normalized
output when the next packed GEMV can consume them. The decoder fuses attention-combine into
the MLP mix and carries MLP-combine normalization into the next layer's attention mix; it
leaves a PLE boundary unfused because PLE changes the residual before normalization. Set
`FT_HC_COMBINE_NORM=0` to restore the separate kernels.

On an RX 6800 (ROCm 7.1, hidden 2560, four residual streams, Q8_1 output, HIP-graph replay),
the 512-element / 4-warp flat-reduction kernel measured 12.2 us vs 15.1 us for separate
combine + RMSNorm at one row (1.24x), 12.9 vs 16.4 us at 32 rows (1.27x), and 114.8 vs
115.4 us at 1,024 rows (1.01x). A 256/512/1024 tile sweep favored 512 for decode and was
essentially tied at 32 and 1,024 rows; 4 warps was the balanced setting. The flat reduction
keeps the same Q8_1 bytes as the separate kernels across eight seeded correctness cases (see
[`bench_hc_combine_norm.py`](../../benchmarks/bench_hc_combine_norm.py)); the
two-axis reduction can vary by one Q8 code near rounding boundaries. The normalized FP16
output can differ by one ULP due to reduction order, while the combined residual is
bit-identical. The focused RX 6800 decoder tests passed, including prefill and decode.

Serving A/B was inconclusive. Flash-Next IQ3_XXS, TurboQuant 4-bit KV, bias 0.8, 8,192-token
prompt, 300 generated tokens: one control measured 17.77 tok/s; the fused arm measured 15.37
and 19.91 tok/s across two runs (mean 17.64). A prior pair varied in the opposite direction.
Repeated generations also differed within each arm, so these few runs establish neither a
TG gain nor output parity. Keep the change for its measured kernel launch/traffic reduction,
not as a serving-speed claim; repeat a longer interleaved A/B before claiming end-to-end gain.

### RX 7900 XTX native HIP launch probe

`benchmarks/windows_hip/bench_hc_combine_norm.hip` ports the two-kernel baseline
(combine, then RMSNorm with Q8_1 output) and fused path to HIP. It is not the production
Triton kernel. Combined FP16, normalized FP16, and Q8_1 bytes matched exactly. A fresh
repeat (1,500 graph replays x 15 trials, twice per shape) supersedes the earlier small-row
result: at one row, 512 threads measured 2.44 us separate vs 3.26 us fused in both runs;
at 32 rows, 3.15-3.17 us separate vs 4.49-4.55 us fused. The fused HIP port is therefore
about 25-30% slower at these shapes under the current run conditions.

At 1,024 rows, two 500-replay x 15-trial runs reproduced an approximately 11.6% fusion
win: the 256-thread mapping measured 180.9/162.0 us and 181.3/162.2 us (separate/fused),
while the 512-thread mapping measured 194.5/173.9 us and 194.6/174.0 us. Q8 bytes stayed
exact in every case. A row-256 sweep had previously reversed direction, so tuning remains
restricted to rows >=1,024. An opt-in production Triton configuration selects 512 elements
/ 8 warps only for `gfx1100`, Q8 output, hidden 2,560, four streams, and rows >=1,024
(`FT_HC_GFX1100_TUNING=1`). It remains off by default: the XTX lacks a local
PyTorch/Triton runtime, and HIP thread counts do not validate the production Triton launch
parameters. The RX 6800 path is unchanged.

## Hyper-connection gate/mix decode tile (2026-10-05)

`hc_gate_mix` previously used a 512-element, four-warp Triton tile at every batch size.
For Qwen4's 2,560-wide hidden state, an interleaved RX 6800 ROCm graph-replay sweep found
64 elements / one warp faster for Q8 decode rows: baseline vs candidate was 11.52 vs
10.96 us at one row (1.052x paired) and 11.56 vs 11.07 us at four rows (1.045x paired).
The 32-element tile was within measurement noise of 64 (10.92 vs 10.94 us at one row;
11.05 vs 11.05 us at four), so 64 is selected to halve the CTA count. All swept variants
matched both FP16 output and Q8_1 bytes exactly. The dispatch is limited to Q8, hidden
width 2,560, at most four rows, and ROCm gfx1030; other shapes and devices retain 512/4.

A native HIP probe on the RX 7900 XTX ranked the same tile family favorably (rows 1:
0.93 us at 64/1 vs 1.60 us at 512/4; rows 4: 0.96 vs 1.61 us). Candidate FP16 outputs
matched the native 512/4 reference exactly. It omits Q8_1 writing and is only a
cross-architecture directional check, not a production Triton measurement.
The reproducible probes are [`bench_hc_gate_mix.py`](../../benchmarks/bench_hc_gate_mix.py)
and [`run_hc_gate_mix.ps1`](../../benchmarks/windows_hip/run_hc_gate_mix.ps1).

## Hyper-connection SiLU/Q8 decode and prefill tiles (2026-10-05)

`hc_silu` had one 4,096-element program per row to compute SiLU and emit Q8_1 blocks
for a 2,560-wide hidden vector. The same RX 6800 graph-replay sweep shows the large CTA
costs latency in both decode and prefill. Paired medians (150-250 replays x 9 trials)
against the full-row 4096/4 kernel were:

| rows | old 4096/4 | selected tile | new | speedup |
|---:|---:|---:|---:|---:|
| 1 | 12.88 us | 64/1 | 10.89 us | 1.183x |
| 4 | 12.89 us | 64/1 | 10.91 us | 1.181x |
| 8 | 12.91 us | 256/1 | 11.18 us | 1.155x |
| 16 | 12.95 us | 256/1 | 11.22 us | 1.156x |
| 32 | 13.25 us | 256/1 | 11.66 us | 1.137x |
| 64 | 13.82 us | 256/1 | 12.12 us | 1.140x |
| 128 | 15.54 us | 256/1 | 13.29 us | 1.170x |
| 256 | 17.96 us | 256/1 | 14.76 us | 1.217x |
| 512 | 26.21 us | 256/1 | 20.46 us | 1.281x |
| 1,024 | 42.97 us | 512/1 | 35.17 us | 1.222x |

Every selected wrapper configuration matched the legacy kernel's FP16 output and Q8_1
bytes exactly, including the sixteen padded Q8 blocks. The gfx1030 dispatch is limited
to Q8 output with hidden width 2,560; all other devices, widths, and non-Q8 calls retain
the full-row launch. This is an isolated kernel result, not yet a served tok/s claim. The
reproducer is [`bench_hc_silu.py`](../../benchmarks/bench_hc_silu.py).

The separate `hc_combine` elementwise kernel also benefits from more work per wave on large
batches. RX 6800 paired graph replay at `BLOCK_SIZE=512`, `num_warps=8` versus the existing
512/4 gave 21.26 -> 18.57 us at 256 rows (1.145x), 35.54 -> 26.06 us at 512 rows
(1.364x), and 49.95 -> 45.49 us at 1,024 rows (1.098x). Output was bit-identical across
all swept tile/warp variants. The dispatch applies only to gfx1030, four HC streams, hidden
width 2,560, and batches >=256. Most decoder layers use fused `hc_combine_norm`; this
standalone combine is used at PLE boundaries and when `FT_HC_COMBINE_NORM=0`, so the kernel
win does not imply the same end-to-end gain. See [`bench_hc_combine.py`](../../benchmarks/bench_hc_combine.py).

A grouped Gemma RMSNorm warp sweep was not promoted. A fresh RX 6800 (ROCm 7.1) run used
500 graph replays x 9 paired trials and checked FP16 outputs plus Q8_1 bytes. With Q8_1
enabled, two warps improved 512/1,024-row latency from 46.84/79.97 us to 43.62/71.28 us
(1.07x/1.12x paired), but changed 105/232 FP16 outputs and 46/70 Q8_1 bytes; one warp was
similar in speed and changed more outputs. Four warps remained bit-exact. With Q8_1 disabled
(the large-prefill path), eight warps was 1.07x faster at 512 rows but tied within noise at
1,024 rows, changing 77/206 FP16 outputs by at most 0.00195/0.00391. Small-row warp changes
were within noise or slower. The older 20-29% speedup estimate is superseded by these
paired measurements.

An exact-output alternative split each group's stores over multiple CTAs while repeating
the original four-warp reduction. It matched FP16 and Q8_1 exactly, but was 20-40% slower
because of the repeated input reduction, so the prototype was removed. No grouped Qwen4
checkpoint is present on the test host for model-level quality validation; keep the current
four-warp dispatch. See [`bench_grouped_gemma_rmsnorm.py`](../../benchmarks/bench_grouped_gemma_rmsnorm.py)
for the paired warp sweep and `--no-q8` prefill-path mode.

## QSA sparse decode tile sweep (2026-10-05)

The earlier split sweep recorded here is withdrawn: the `gfx1030` wrapper applied its
TurboQuant split override after reading explicit benchmark tuning, so the claimed 32/64/128
comparisons actually all ran with 32 splits. The benchmark override now works, and the fixed
sweep below uses synthetic TurboQuant cache data, the Flash-Next shape (24 query heads, 2 KV
heads, head dim 256), 8,192 selected tokens, a 16-token tile, four warps, and one pipeline
stage:

| context | 32 splits | 64 splits | 128 splits |
|---:|---:|---:|---:|
| 32k | 198.6 us | 192.0 us | 205.2 us |
| 128k | 198.1 us | 192.9 us | 206.5 us |

The 128k 32/64/128 comparison was repeated at 500 graph replays x 9 trials; the 32k sweep
used 350 x 7. Split 64 is consistently about 2.7% faster than 32, while 128 regresses by
about 6-7%. Split 8 and 16 were also slower (467.4 and 265.9 us at 128k); the tested two/eight-
warp and 32-token-tile variants did not beat the narrow four-warp tile. Split-count variants
differed from split 32 by at most 2.45e-4 absolute / 1.5e-5 RMS in the output. The per-query-head
mapping prototype was nearly 3x slower at 128k, consistent with reloading the same K/V tile
for each of the 12 heads in a GQA group. The reproducible sweep is
[`bench_qsa_sparse_decode.py`](../../benchmarks/bench_qsa_sparse_decode.py), and the
decoded-reference TurboQuant sparse-attention test passed on RX 6800.

A separate software-pipeline sweep found an additional gain with the selected 16/64/4 tile:
`num_stages=1` vs the previous `num_stages=2`, with 8,192 selected tokens, measured:

| context | two stages | one stage | speedup | max output difference |
|---:|---:|---:|---:|---:|
| 32k | 267.3 us | 189.1 us | 1.41x | 0 |
| 128k | 270.1 us | 192.2 us | 1.41x | 0 |

Each row used 300 graph replays per sample and seven trials, with split count held at 64 in
both arms. The same setting also helped the model-dtype KV path:

| KV format | context | two stages | one stage | speedup | max output difference |
|---|---:|---:|---:|---:|---:|
| model FP16 | 32k | 190.0 us | 146.3 us | 1.30x | 3.1e-5 |
| model FP16 | 128k | 197.1 us | 147.7 us | 1.33x | 3.1e-5 |

The 32k FP16 pair was interleaved (200 replays x 9 trials); the 128k FP16 sweep used 100
replays x 7 trials. These synthetic-cache measurements use random selected indices, so they
isolate kernel geometry rather than model-selection locality.

## Expanded-index QSA decode width on RDNA2 (2026-10-06)

The on-disk Qwen3.8-Flash-Next IQ2_S GGUF metadata reports `indexer.top_k=2048` and
`compress_ratios=[4]`. FreeToken expands each selected block plus the open-block tail, so
the live sparse attention width is `2048 + 4 - 1 = 2051`. An earlier experiment used
`topk=8195`; that is a synthetic 8,192-budget case and does not match this checkpoint.

The benchmark expands randomly selected complete blocks into four consecutive token IDs
and includes a three-token open-block tail. It runs the production attention wrapper,
including query rotation, over synthetic TurboQuant cache data; it excludes model selection,
KV writes, and other decoder layers. On the RX 6800 (gfx1030, ROCm 7.1, PyTorch 2.11,
Triton 3.5.1), one-stage/two-warp dispatch improved the actual 2,051-wide shape relative
to the previous 4-warp/two-stage geometry:

| context | 4 warps / 2 stages | 2 warps / 2 stages | 2 warps / 1 stage | auto dispatch | speedup vs old |
|---:|---:|---:|---:|---:|---:|
| 32k | 146.6 us | 135.1 us | 109.0 us | 108.9 us | 1.35x |
| 128k | 146.9 us | 135.4 us | 109.1 us | 109.1 us | 1.35x |

Each arm used 150 graph replays x 9 trials with seed 20261006. Auto dispatch matched the
explicit 2-warp/one-stage output exactly. Against the old geometry, the candidate's maximum
absolute output difference was 2.44e-4 (RMS 3.11e-6) at 32k and exactly zero at 128k.
The new profile is limited to gfx1030, one-row TurboQuant, 24 query heads, two KV heads,
and head dimension 256 at width 2051. It applies to expanded and compressed index inputs;
the full QSA kernel test file passes (69 tests), including strict expanded/compressed parity.
A graph A/B at 4k context measured 109.0 us expanded and 112.3 us compressed with auto
dispatch, versus 135.3/135.5 us with the same two-warp geometry at two stages; their outputs
matched exactly. Model-dtype KV, other shapes, and gfx1100 retain their previous path. The
earlier 8,195 synthetic result remains applicable only to models with that larger index
budget.

A serving A/B on the same RX 6800 used Qwen3.8-Flash-Next-IQ2_S-Q2SYM, offload, TurboQuant
KV, disk PLE, bias 0, one request, graph decode, 65,536-token reservation, and a repeated
23,091-token AIME prompt. Each fresh server warmed once, then measured three greedy
128-token requests (127 completion tokens / 126 decode steps). The tuned path measured
20.91/23.05/23.88 tok/s (median 23.05); a temporary control hook restored the previous
2051-wide 16/1/8, two-stage launch and measured 21.10/22.59/23.56 tok/s (median 22.59).
That is a nominal 2.0% median difference, with heavily overlapping ranges, so this run does
not establish a serving TG gain. Greedy output hashes were stable within each arm but
different between arms; this is not a quality comparison. The harness stopped both servers.

Reproduce on the RX 6800 with:

```bash
PYTHONPATH=python:. python benchmarks/bench_qsa_sparse_decode.py \
  --context 131072 --topk 2051 --selection-pattern expanded --query-tail 3 \
  --baseline-config 16 64 4 --baseline-stages 2 --configs 16 64 2 --stages 1 2 \
  --repeats 150 --trials 9 --seed 20261006
```

The RX 6800 now selects one stage, 64 splits, and two warps for the measured Flash-Next
decode shape (one row, 24 query heads, two KV heads, head dim 256, top-k 8192) with
TurboQuant KV. The two-warp choice was remeasured on ROCm 7.1 / PyTorch 2.11.0 against the
four-warp setting, using 500 graph replays x 11 trials and the same synthetic cache setup:

| context | four warps | two warps | speedup |
|---:|---:|---:|---:|
| 32k | 284.14 us | 215.23 us | 1.32x |
| 128k | 284.93 us | 215.78 us | 1.32x |

These 8,192-wide timings are synthetic kernel measurements, not the on-disk checkpoint's
2,051-wide shape above. The 128k comparison was repeated with reversed config order. The two-warp output differed
from the four-warp output by at most 2.45e-4 (RMS 3.12e-6); the four-warp result matched
the two-stage reference exactly. The automatic dispatch is scoped to this exact one-row
TurboQuant shape on gfx1030. Explicit benchmark tuning, model-dtype KV, other row counts,
and other devices keep their requested or prior geometry. The existing one-stage setting
is still the larger gain over two stages; this warp reduction adds about 32% on top of the
four-warp one-stage path. A follow-up sweep found split counts 32/128 slower at two warps,
and one-warp plus 32/64-token tiles much slower; 16/64/2 was the clear winner. These are
synthetic-cache kernel measurements. A graph-enabled serving A/B then measured three warmed
generations per arm on the RX 6800 with Qwen3.8-Flash-Next-IQ2_S-Q2SYM, offload, TurboQuant
KV, no MTP, bias 0, disk PLE, and a 23,091-token repeated AIME prompt. The checkpoint's
GGUF budget is 2,048, so this serving run did not use the synthetic 8,192-width dispatch.
The candidate's
throughputs were 16.95/17.62/17.82 tok/s; the four-warp control was 16.62/17.61/18.06
tok/s. Median TG was 17.62 vs 17.61 tok/s (+0.06%), which is no measurable serving gain.
Greedy output hashes differed between arms (but were stable within each arm), so this is not
a model-quality comparison. The API reported 127 completion tokens for the 128-token request;
the throughput window covered 126 decode steps. No end-to-end TG gain is claimed. All 68
tests in `test_qsa_kernels.py` passed on the RX 6800.

Reproduce with `FREETOKEN_DISK_TIER_GRAPH=1`, `FT_ROUTE_BIAS=0`, and:

```bash
PYTHONPATH=python:. python benchmarks/bench_decode_moe.py \
  --model /home/ajkerchum/models/Qwen3.8-Flash-Next-IQ2_S-Q2SYM/Qwen3.8-Flash-Next-IQ2_S-Q2SYM-00001-of-00006.gguf \
  --backend offload --decode 128 --measure-runs 3 --max-seq-len 65536 \
  --kv-reserve-tokens 65536 --prompt-repeats 512 --kv-cache-dtype turboquant_4bit_nc \
  --ple-backend disk --moe-host-cache-size 2048 --mem-ratio 0.96 --greedy
```

## Decode route-weighted reduction geometry (2026-10-06)

The small-batch IQ3/Q4 decode path reduces `[tokens, top-k, hidden]` route outputs after
applying router weights. Its Triton kernel was fixed at `BLOCK_DIM=256`, four warps. A
graph-replay sweep on the RX 6800 (ROCm 7.0, Triton 3.8.0), with FP16 outputs, top-k 10,
hidden 2560, 300 graph replays per sample, and seven timing trials, found that one warp is
faster throughout the ungrouped range; `BLOCK_DIM=128` is best around 16-32 rows, while 256
is as fast or faster at smaller and larger batches.

| rows | old 256/4 | selected config | selected time | kernel speedup |
|---:|---:|---:|---:|---:|
| 1 | 11.00 us | 256/1 | 10.86 us | 1.01x |
| 8 | 11.19 us | 256/1 | 11.00 us | 1.02x |
| 16 | 11.52 us | 128/1 | 11.05 us | 1.04x |
| 32 | 11.91 us | 128/1 | 11.35 us | 1.05x |
| 63 | 12.92 us | 256/1 | 12.01 us | 1.08x |

The chosen geometry is within 0.6% of the fastest measured config at each size. The
production wrapper is gated to `gfx1030` and the measured Flash-Next shape (top-k 10,
hidden 2560); other architectures and shapes retain 256/4.
Outputs matched the existing torch multiply-and-sum reference within the existing
`1e-3` tolerance, and the graph-captured production wrapper passed the same check for all
five rows. This is a kernel-only result; route reduction is a small slice of each decode
layer, so it does not establish an end-to-end token-rate gain. Reproduce with
[`bench_moe_weighted_reduce.py`](../../benchmarks/bench_moe_weighted_reduce.py).

## IQ4_NL fused down-projection and route reduction (2026-10-06)

An opt-in GGUF kernel combines IQ4_NL down-projection, router weighting, and top-k reduction
to remove the separate route-reduction launch and intermediate route-output traffic. On the
RX 6800 (ROCm 7.1, FP16, Flash-Next hidden 2560/intermediate 640/top-k 10), graph replay
including Q8_1 input quantization measured:

| tokens | separate GEMV + reduction | fused GEMV + reduction | fused speedup |
|---:|---:|---:|---:|
| 1 | 48.51 us | 47.82 us | 1.014x |
| 4 | 114.47 us | 133.05 us | 0.860x |
| 32 | 844.39 us | 1,087.98 us | 0.776x |

Weights covered a 256-expert synthetic bank, with ten distinct route IDs per token selected
across the bank; each captured graph replays the same IDs. Outputs were bit-identical for
these seeded synthetic weights and activations. The fused CTA computes all routes for one
token/output row together; its batch scaling reduces GEMV throughput, outweighing the saved
reduction traffic. Keep `FT_GGUF_FUSED_DOWN_REDUCE` disabled by default and do not use this
kernel for grouped prefill. The decode result is within measurement noise and is not a
meaningful serving win. Reproduce with
[`bench_iq4_nl_weighted_sum.py`](../../benchmarks/bench_iq4_nl_weighted_sum.py).

A native HIP port on the RX 7900 XTX tested the same fused kernel with model-shaped synthetic
weights and activations. Q8 quantize + separate GEMV and a simple HIP route reduction measured
14.76 us at one token and 57.13 us at four; the fused kernel took 18.45/70.54 us (0.80x/0.81x).
Two-row CTAs reached 18.35/68.41 us and three-row CTAs regressed further. Outputs were
bit-identical. The native reduction differs from production Triton, so treat this as
directional architecture evidence; the RX 6800 production-wrapper results above remain the
authoritative A/B. No gfx1100 dispatch is justified.

## IQ4_NL VDR=4 decode dot (2026-10-06)

The separate IQ4_NL down-GEMV used two Q8 words per lane (`VDR_Q4_0_Q8_1_MMVQ=2`). A
benchmark-only VDR=4 dot processes one full 32-element IQ4_NL block per lane while
preserving the same table lookup and integer `dp4a` accumulation. Interleaved HIP graph
replay for hidden=2560, intermediate=640, top-k=10 measured:

| GPU | VDR=2, MMV_Y=1 | VDR=4, MMV_Y=1 | speedup |
|---|---:|---:|---:|
| RX 7900 XTX (gfx1100) | 13.72 us | 12.16 us | 1.13x |
| RX 6800 (gfx1030) | 38.39 us | 36.29 us | 1.06x |

VDR=4/MMV_Y=4 was 12.56/36.28 us respectively. Since VDR changes which blocks each
lane accumulates, it is not bit-identical: 21 of 25,600 outputs differed from VDR=2 by
at most 0.03125, within the kernel's `atol=0.05` parity check. The production extension
and graph-replay test passed on the RX 6800. An opt-in `FT_GGUF_IQ4NL_VDR4=1` dispatch is
limited to ROCm gfx1030/gfx1100 and the 640-to-2560, ten-route decode geometry. A full-model
RX 6800 A/B at 13,551 input tokens initially had disk-tier graph capture disabled and is
not used as production evidence. With `FREETOKEN_DISK_TIER_GRAPH=1`, matched settings
(126 decode steps, bias 2, TurboQuant 4-bit KV) measured 20.28/20.66/21.11 tok/s for
VDR=2 and 20.53/21.38/21.73 tok/s for VDR=4. The ranges overlap, and greedy output hashes
varied within each arm, so this does not establish an end-to-end gain; the dispatch remains
off by default. Reproduce the native kernel sweep with
[`run_iq4nl_moe_mmv_y.ps1`](../../benchmarks/windows_hip/run_iq4nl_moe_mmv_y.ps1).

## Resident-biased router top-k geometry (2026-10-06)

For the 256-expert Flash-Next router with top-k 10, repeated serial argmax reductions were
replaced by a packed-key bitonic top-k. Each key combines the FP16 score's sortable bit
representation with an inverted expert ID, preserving lowest-ID tie-breaking. The first
sort selects by resident-biased logits; a second, 16-element sort restores the existing raw-
logit output order for the selected experts. Since resident routing renormalizes the selected
probabilities, the kernel skips the full 256-expert softmax and normalizes only those ten
logits. On seeded synthetic FP16 logits with a 30% resident mask, an interleaved RX 6800
graph-replay A/B against the already tiled `BLOCK_M=2`/two-warp argmax kernel (500 replays
x 11 paired trials) found:

| rows | tiled argmax | bitonic packed-key | speedup |
|---:|---:|---:|---:|
| 1 | 14.03 us | 12.82 us | 1.095x |
| 4 | 14.04 us | 12.79 us | 1.097x |
| 32 | 14.05 us | 12.80 us | 1.097x |

Selected expert IDs matched exactly; weights were bit-identical in the fixed-seed graph
benchmark, and the test suite allows at most `2e-6` error against the PyTorch reference. A
separate test exercises signed-zero FP16 ties and confirms the lowest expert IDs win. The
2-warp argmax tile alone was 0.6-0.7% slower without resident bias, so the bitonic dispatch
is limited to ROCm gfx1030, FP16, 256 experts, top-k 10, positive resident bias, no padded-
row limit, and at most 32 rows. Other shapes and architectures retain the original kernel.
This is a kernel-only gain in routing, not an end-to-end TG claim. The focused router tests
passed on RX 6800 (26 passed); reproduce with
[`bench_router_topk.py`](../../benchmarks/route_bias_profile/bench_router_topk.py).

## Four-row Flash-Next router GEMV tile (2026-10-06)

The pruned model's router GEMV (`[4,2560] @ [256,2560].T`) was not covered by the earlier
single-row tuner. On the RX 6800, paired graph replay found `BLOCK_N=2`, `BLOCK_K=2048`,
four warps at 13.55 us versus 14.16 us for the current `1/2048/2` geometry (1.046x).
The output matched an FP32 `linear` reference within the existing small-GEMV tolerance.
The dispatch is limited to gfx1030, exactly four rows, 256 experts, and hidden size 2560;
other batch sizes and devices keep their existing configuration. Reproduce with
[`bench_small_gemv_tune.py`](../../benchmarks/route_bias_profile/bench_small_gemv_tune.py)
using `--only-shape 256 2560 --rows 4 --block-m 4`.

A 2026-10-06 re-sweep (500 graph replays x 9 paired trials) reconfirmed the four-row
dispatch at 13.54 us versus 14.29 us for its former tile. Sweeping all three single-row
decode GEMVs with `BLOCK_M=1/2/4` found no new robust tile: the current 2/2048/4 remained
best for 336x10240 (17.45 us; `BLOCK_K=4096` was 17.49), the current 2/1024/2 remained
best for 640x2560 (13.04 us), and 1/512/1 reached 12.66 us for 512x2560 versus 12.71 us
for 2/1024/2, within noise. No further dispatch change is justified.

## Gemma RMSNorm with Q8_1 output (2026-10-06)

Qwen3.5's attention and MLP input norms feed packed GGUF projections. For eligible
FP16 decode rows, the norm can now write the packed Q8_1 sidecar in the same Triton
launch, including the residual-add form; split GGUF projections are recognized so the
sidecar is available to each packed slot. Dispatch is limited to ROCm, contiguous rows,
MMVQ-supported row counts, and the HIP GGUF backend (the gfx1201 Triton fallback keeps
its existing path). Set `FT_Q8_NORM_FUSE=0` to A/B the old separate norm and quantizer;
the existing producer fusions remain controlled independently by `FT_Q8_FUSE`.

An RX 6800 (ROCm 7.1) graph-replay comparison against separate Triton norm and Q8_1
quantization used 1,000 replays x 9 paired trials. Exact Q8_1 bytes matched in every case:

| rows | norm + Q8_1 separate | fused | speedup | add + norm + Q8_1 separate | fused | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.09 us | 11.51 us | 1.14x | 13.17 us | 11.36 us | 1.16x |
| 4 | 13.08 us | 11.97 us | 1.09x | 13.17 us | 11.98 us | 1.10x |
| 32 | 13.50 us | 11.95 us | 1.13x | 13.60 us | 12.11 us | 1.12x |

The focused RX 6800 correctness suite passed (21 tests). These are kernel-path measurements,
not an end-to-end token-rate result. Reproduce with
[`bench_gemma_rmsnorm_q8.py`](../../benchmarks/bench_gemma_rmsnorm_q8.py).

A follow-up tested one CTA per Q8 block, each repeating the full-row reduction to expose
more parallelism at low row counts. On RX 6800, the eight-warp version (same reduction
geometry as the reference norm) was 10.61 us at one row and 11.96 us at four rows, versus
13.05 and 13.09 us for separate norm+quantization; Q8 bytes matched exactly. At 32 rows it
slowed to 22.25 us versus 13.55 us. Fewer warps were faster in some low-row trials, but
the one-warp version showed a Q8-byte mismatch at 32 rows; the eight-warp result is the
exact comparison. The focused Q8 tests passed on RX 6800 (7 passed).

A native HIP version on RX 7900 XTX confirmed the mapping's tradeoff: one CTA per row was
slow (5.58 us), while one CTA per Q8 block measured 1.56 us at one row with 512 threads and
2.35 us at four rows with 256 threads, versus 3.44/3.53 us for separate kernels. Selected
CTA shapes matched FP16 output and Q8 bytes exactly; every tested by-block shape lost at 32
rows. This is not dispatched in FreeToken: in Qwen3.5 the initial no-residual norm occurs
once, while later Q8-producing norms use the in-place residual-add path; this first
no-residual implementation does not cover that callsite. Prefill-sized batches also lose.

A separate native HIP probe covers the repeated-reduction residual-add case. It compares
the one-CTA-per-row fused add/norm/Q8 kernel to a CTA per 32-value Q8 block, with each CTA
writing only its own residual/output columns. On RX 7900 XTX, two 1-row runs measured
6.21-7.02 us for row-fused versus 1.71-2.52 us for the 512-thread block split; 2 rows
measured 6.92 vs 1.80 us, 3 rows 6.88 vs 2.43 us, and 4 rows 6.94 vs 2.57 us. At 32 rows,
block splitting regressed (6.94 vs 14.43 us). The selected small-row shapes matched
normalized FP16, updated residual, and Q8 bytes exactly. A Triton path is implemented behind
`FT_Q8_NORM_BLOCK_SPLIT=1`, selecting 16 warps/one Q8 block per CTA for 1-2 rows, 8/one for
3 rows, and 8/four for 4 rows; default dispatch is unchanged, and the opt-in is restricted
to gfx1100. The actual Triton HSACO was compiled and launched on the RX 7900 XTX from WSL
through Triton's HIP launcher; the WSL PyTorch build is CPU-only. Rows 1-4 matched the
production row-fused Triton kernel bit-for-bit for normalized output, residual, and Q8 bytes,
while leaving input buffers unchanged. Its fresh output allocations are required for
cross-CTA read safety, and are not represented in kernel-only graph timing. Keep the flag
opt-in until the allocation-inclusive layer/serving path is measured.

A native-HIP follow-up grouped two or four adjacent Q8 outputs into each CTA to reduce the
repeated row-reduction work. At row 1, grouped mappings did not beat the selected 512-thread
one-block/CTA path. At row 4, two 1,500-replay x 15-trial sweeps measured 2.420/2.431 us
for the 256-thread one-block path versus 2.071/2.094 us for 256 threads x 2 blocks and
2.025/2.027 us for 256 threads x 4 blocks, all exact. At row 3, group-4 improved only
2.7-4.6%, so the opt-in Triton dispatch uses grouping only at exactly four rows. A
256-thread/group-8 sweep measured 2.051 us at row 4, slightly slower than group-4. Two
additional 1,500-replay x 15-trial sweeps compared thread counts for group-4: 512 threads
measured 1.712/1.751 us, versus 1.996/2.063 us for 256 threads, with exact FP16, residual,
and Q8 outputs. Earlier direct Triton timings compared split shapes against another split
kernel, not production, and are superseded. A 128-thread/group-2 candidate differed by one
FP16 output and was discarded. The verifier uses Triton's HIP launcher because raw
`hipModuleLaunchKernel` omits hidden launch arguments.

The verifier now compares against the in-place row-fused production kernel, using distinct
input slices per replay; production inputs are restored before each graph replay outside the
event interval, so repeated launches never accumulate residual updates. In 300-replay x
9-trial interleaved measurements on RX 7900 XTX, production vs selected split measured
4.534/3.357 us at row 1, 4.904/3.922 us at row 2, and 5.799/3.690 us at row 3. A longer
1,000-replay x 15-trial row-4 sweep measured production at 5.202 us and split groups 1/2/4/8
at 3.507/3.584/3.410/3.473 us. Dispatch retains 8 warps x four Q8 blocks per CTA. These are
kernel-only results; output allocations remain unmeasured, and the flag stays opt-in.

Finally, the existing row-fused Triton path was measured in the Flash-Next server at a
30,397-token prompt, followed by three warmed 256-token generations with prefix-cache hits.
Median TG was 11.726 tok/s with norm fusion off and 11.769 tok/s on (+0.37%, within noise).
The generated-output hashes differed across process arms, so this is not a capability
comparison. No end-to-end TG win is claimed for norm fusion.

## IQ3_XXS paired-dot VDR sweep (2026-10-06)

Tested VDR=2, 4, and 8 mappings for the paired gate/up IQ3_XXS SwiGLU kernel against its
fixed-trip VDR=1 path, using 2560 hidden, 640 intermediate, top-k 10, and 200 launches x
9 interleaved trials. On RX 7900 XTX, fixed-trip VDR=1 took 19.25 us for the kernel and
19.95 us including Q8_1 activation quantization; VDR=2 took 24.50/24.44 us, VDR=4 took
24.03/23.82 us, and VDR=8 took 41.20/40.81 us. On RX 6800, VDR=1 took 35.85/39.86 us;
VDR=2 took 41.80/45.80 us, VDR=4 took 39.48/43.42 us, and VDR=8 took 69.29/73.24 us.
Thus the wider mappings did not beat fixed-trip VDR=1 on either architecture; VDR=8 was
substantially slower. The paired-dot VDR=1 path itself remains slower than the separate
fused baseline on RX 6800.

All variants compiled and produced outputs within 0.001 absolute error of VDR=1; at most
9 of 6,400 FP16 outputs differed bitwise. No VDR dispatch change is retained. These are
microbenchmark measurements, not end-to-end TG results.

A follow-up rewrote the two IQ3 lookup-index byte reads in the paired dot as one 16-bit
load. It was bit-identical, but measured 20.31 us versus 19.74 us for fixed-trip VDR=1 on
the RX 7900 XTX. On the RX 6800 it measured 35.88 us versus 36.00 us, a 0.3% difference
inside expected run noise; quantize-plus-kernel was likewise 39.85 versus 39.97 us. No
production or benchmark variant was retained because this did not establish a robust win.

## IQ2_S fused gate/up VDR sweep (2026-10-06)

The fused IQ2_S gate/up kernel was tested with wider per-thread quant-block grouping at
its best row tiles. The first attempt was rejected immediately because the IQ2_S dot helper
handles one 32-value slice per call; widening the lane map without summing each additional
slice produced incorrect outputs, so those faster timings are invalid. After adding the
missing slice accumulation, XTX timings were 15.67 us for `MMV_Y=8, VDR=1`, 22.87 us for
`VDR=2`, and 22.00 us for `VDR=4`. Outputs matched the separate matvec+SwiGLU reference
within 0.001 absolute error (8 and 7 FP16 bit mismatches, respectively). The corrected
VDR mappings are substantially slower and were discarded; no production code change
remains.

A further IQ2_S experiment packed each lane's four index bytes and sign nibbles into
32-bit metadata loads. The corrected implementation matched the existing fused kernel
bit-for-bit. In interleaved `MMV_Y=8` graph-style HIP timing it measured 16.11 vs 16.01 us
on RX 7900 XTX (about 0.6%, within noise) and 29.04 vs 29.87 us on RX 6800 (2.8% slower).
It was removed rather than adding a hardware-specific path for an XTX result that did not
replicate on the older GPU.

A paired IQ2_S gate/up kernel was also tested to reuse Q8 activation loads across the two
projections. It was output-bit-exact, but slower than the existing separate-dot fused kernel:
17.10 vs 15.63 us on the RX 7900 XTX and 32.98 vs 29.03 us on the RX 6800 at the best row
tiles. The prototype was removed on both architectures.

## IQ1_M fused gate/up SwiGLU (2026-10-06)

A HIP microbenchmark instantiating the existing generic fused gate/up kernel with
`vec_dot_iq1_m_q8_1` compared it with IQ1_M MMVQ followed by a separate SwiGLU launch.
Both paths produced bit-identical FP16 outputs. It uses Flash-Next's decode shape
(hidden 2560, intermediate 640, top-k 10), resident synthetic IQ1_M blocks with valid
shared scales, and prequantized Q8_1 activations; it isolates the gate/up and activation
kernels, not Q8 quantization, expert loading, down projection, or end-to-end TG.

The original timer repeated ordinary launches, but the baseline has two kernels while the
fused candidate has one. Host enqueue gaps therefore affected the arms differently. A
corrected timer captures each arm into a HIP graph and replays it, matching graph-backed
serving more closely. On RX 7900 XTX, two interleaved graph-replay runs (1,000x11 and
1,500x15 replays/trials) measured separate at 9.18-14.09 us, fused dynamic at
12.56-18.73 us, and static `MMV_Y=1/2/4/8` at 12.55-19.14 us; `MMV_Y=16` was slower.
Ratios were stable despite clock-dependent absolute times: dynamic fusion was about
1.32-1.37x slower than separate, and every output remained bit-identical. This supersedes
the earlier reported XTX fusion gain. The corrected graph timer has not yet been run on
RX 6800 for the fused-vs-separate comparison, so the earlier non-graph RX 6800 numbers
are also not authoritative. No production dispatch change is justified by this experiment;
the fused IQ1_M route remains opt-in.

An MMV_Y sweep of the separate IQ1_M matvec found a different, narrow result. On RX 6800,
graph replay measured 59.3 us at MMV_Y=1 versus 55.8-55.9 us at MMV_Y=16 (~6% faster),
with exact output parity. RX 7900 XTX was effectively flat/slightly slower at MMV_Y=16.
This motivated an opt-in `FT_GGUF_IQ1M_MMV_Y16=1` dispatch, limited to the exact
Flash-Next decode shape on gfx1030. The production wrapper, including internal Q8_1
quantization, was measured in two paired graph-replay runs on RX 6800: 52.55 vs 49.00
us/call (300x9) and 52.39 vs 48.98 us/call (500x13), about 7% faster with the opt-in.
The extension-backed selector test exercised the real gfx1030 dispatch and matched outputs
bit-for-bit. The full routed-layer parity test also passed after syncing the stale activation
and Q8 helper files in the scratch checkout; M1, M16, and fused IQ1_M routes matched exactly.
The benchmark script is [`bench_gguf_iq1m_mmv_y.py`](../../benchmarks/bench_gguf_iq1m_mmv_y.py).

After syncing the scratch source dependencies, the full synthetic IQ1_M-to-Q4_0 expert route
also ran through `fused_experts_gguf`, including activation, down projection, and route
reduction. Three paired graph-replay runs measured 100.04 vs 96.49 us/call (30x7), 99.86
vs 96.27 us/call (50x11), and 100.58 vs 96.88 us/call (40x9), a repeatable 3.7-3.8%
route-level win with bit-exact outputs. These remain synthetic weights and are not a
model-level TG result. Reproduce with
[`bench_gguf_iq1m_moe_route.py`](../../benchmarks/bench_gguf_iq1m_moe_route.py).

On RX 7900 XTX, the additional benchmark-only paired-dot helper did not beat separate
IQ1_M plus SwiGLU in two longer graph-replay runs (11.58 vs 15.89 us and 14.14 vs
18.50 us). The parallel gate/up candidate was slower as well. All outputs were exact;
neither candidate justifies a production dispatch. Absolute timings varied substantially
between runs, so only within-run ratios are meaningful.

A corrected RX 6800 graph-replay sweep (1,500 replays x 15 trials) favored the paired
gate/up dot instead: separate MMVQ+SwiGLU took 59.33 us, generic fused MMVQ+SwiGLU took
50.25 us, and the paired IQ1_M dot took 47.95 us. Paired `MMV_Y=2/4/8` was slower than
paired `MMV_Y=1` (49.20/49.64/49.72 us); all outputs matched exactly. The paired dot
reuses each Q8 activation block across gate and up and is implemented as
`ggml_moe_a8_vec_swiglu_iq1_m_paired`, opt-in via `FT_GGUF_IQ1M_PAIRED_SWIGLU=1` only for
the Flash-Next decode shape on gfx1030. The same graph sweep on RX 7900 XTX showed the
paired path slower than separate, so it is not enabled there.

The complete synthetic production route (Q8 quantization, gate/up + SwiGLU, Q4_0 down,
weighted reduction) measured 91.61 us for separate MMV_Y=1, 88.09 us for separate MMV_Y=16,
82.49 us for generic fused SwiGLU, and 80.50 us for the paired dot; each candidate was
bit-exact. A five-run model A/B on the 32,451-token prompt, with TurboQuant KV and
generation bias 0.8, measured medians of 15.63 tok/s baseline, 16.03 for MMV_Y=16, 15.77
for generic fusion, and 15.67 for paired IQ1_M. The ranges overlap (15.31-16.14 tok/s),
so none of these IQ1_M changes has a demonstrated end-to-end TG gain yet. Keep the paired
kernel opt-in; the route-level result is its current performance evidence.

The generic fused IQ1_M kernel is now exposed through `ggml_moe_a8_vec_swiglu_iq1_m`.
`fused_experts_gguf` only selects it for the Flash-Next decode geometry and when
`FT_GGUF_FUSED_IQ1M_SWIGLU=1`; it remains off by default because the model A/B did not show
a reliable gain. The paired kernel is independently selected by its gfx1030-only opt-in.
On RX 6800, the GGUF extension compiled and the selector, generic-fusion, paired-fusion,
and routed-layer parity tests passed; all production-route candidates were bit-exact.
The native HIP harness ran on both GPUs and reported 0/6400 output mismatches.

## IQ3_S paired gate/up SwiGLU (2026-10-06)

The mixed-quant DASLab Flash-Next checkpoint was checked by its tensor table rather than
the `IQ1_M` directory name. Its gate/up tensors include IQ3_S (10 of 48 layers), so the
paired IQ3_S dot kernel reuses each Q8 activation block across gate and up. The operation
is opt-in with `FT_GGUF_IQ3S_PAIRED_SWIGLU=1` and capability-gated to ROCm gfx1030/gfx1100.

An interleaved native-HIP microbenchmark of the production kernel at hidden=2560,
intermediate=640, top-k=10 measured 36.58 us separate versus 31.17 us paired on RX 7900
XTX (1.17x); on RX 6800 it measured 68.22 versus 61.05 us (1.12x). The paired kernel
matched all 6,400 FP16 outputs bit-for-bit on both devices. A synthetic full-route
benchmark on RX 6800, including Q8 activation quantization, down projection, route
reduction, and output allocation, measured 114.40 versus 104.02 us (1.10x), also with
exact output parity.

A graph-enabled full-model decode A/B on RX 6800 used the DASLab Flash-Next GGUF, TurboQuant
4-bit KV, generation bias 2, prefill bias 0, a 32,676-token cached prompt, and two warmed
256-token requests per arm. Control measured 20.99/21.17 tok/s (median 21.17); paired
measured 21.64/22.50 tok/s (median 22.50), a 6.3% median increase. The output hashes
differed between measurement runs and arms, so this is a speed result only, not a quality
comparison; standalone production-route parity checks are exact. A shorter 11,301-token
run without disk-tier graph capture measured 9.56/9.62 tok/s control and is not comparable
to the graph-enabled 32k result. A follow-up with five measured runs per arm found control
at 21.42 tok/s median and the updated static-paired path at 21.68 tok/s (+1.2%). This does
not reproduce the earlier 6.3% increase, so the model-level gain remains small and uncertain.
Greedy output hashes continued to vary across runs and arms; this is not a quality
comparison. Keep the path opt-in pending quality validation and more end-to-end data.

The paired kernel's ten-block input loop was then specialized for `ncols == 2560`, with a
compile-time trip count and unrolling. Interleaved 500-launch x 13-trial runs measured:

| Device | Dynamic paired | Static-10 paired | Kernel speedup | Output mismatches |
| --- | ---: | ---: | ---: | ---: |
| RX 7900 XTX | 31.04 us | 29.87 us | 1.039x | 0/6,400 |
| RX 6800 | 61.25 us | 59.03 us | 1.038x | 0/6,400 |

Grouping 2/4/8 output rows per CTA instead of one showed no meaningful improvement on
either GPU (within about 0.7% of one row/CTA), so the production launch geometry stays at
one row per CTA. The static-loop specialization is retained in the opt-in IQ3_S kernel.
With the updated extension, the RX 6800 full-route graph benchmark measured 114.72 us
separate versus 104.51 us static paired (1.098x), max output difference 0. A second
five-run full-model A/B on the same 32,676-token prompt measured 21.42 tok/s control and
21.68 tok/s static paired median; the isolated 3.8% gate/up kernel gain therefore shrinks
to around 1% end-to-end in this sample.

## Grouped-prefill SwiGLU tile A/B (2026-10-06)

The grouped-prefill SwiGLU layout kernel was swept on RX 6800 with the model-shaped
eight-expert, 640-wide intermediate at varying routed columns. Paired graph replay compared
the current input-layout 64x64/four-warp tile with output-layout tiles 128x32 and 128x64,
both four warps. All outputs matched bit-for-bit. The 128x64 tile was 3.8% faster at 512
columns and 8.8% slower at 2048; the 128x32 tile was 6.2% faster at 2048 but 2-5% slower
at 320-448 columns. At 128-1536 columns, differences were mostly within 3% and changed sign.
Since the real grouped-prefill column count is the per-group routed-row maximum rather than
the total prompt size, this narrow, shape-sensitive win is not enough to justify dispatch.
No production tile change was made. Reproduce with
[`bench_moe_prefill_silu_ab.py`](../../benchmarks/bench_moe_prefill_silu_ab.py).

## IQ3_XXS paired-dot counter probe (2026-10-06)

ROCm 7.2 `rocprofv3` PMC collection is available on the RX 6800 even though the Windows
SDK installation has no `rocprofv3` executable. With the model-shaped HIP microbenchmark,
the dynamic and static-10 paired kernels both fetched about 12,255 KiB and dispatched
8,533 waves per sample. Median `SQ_WAIT_ANY` was 160.1M for dynamic versus 46.3M for
static-10; `VALUInsts` was 979.8 versus 974.9. These counters were collected in separate
instrumented runs and `SQ_WAIT_ANY` is nondeterministic, so they are diagnostic evidence,
not a standalone latency claim. The unprofiled paired benchmark measured 45.34 us dynamic
versus 35.86 us static-10 on RX 6800, but static-10 only tied the regular fused kernel
(35.75 us). This is consistent with loop unrolling reducing waits without reducing weight
traffic; it does not justify enabling paired-dot on gfx1030. Counter capture used:
`rocprofv3 --pmc FETCH_SIZE SQ_WAVES VALUInsts SQ_WAIT_ANY --kernel-include-regex paired`.

## Grouped-prefill expert-count sweep (2026-10-06)

On the RX 6800, the grouped GGUF prefill batch cap was temporarily varied from the
production value of 8 to 4 and 16 using the DASLab pruned Flash-Next IQ1_M checkpoint,
TurboQuant 4-bit KV, 131k KV capacity, 8,192-token chunks, decode bias 0.8, and prefill
bias 0. Each run used the same deterministic prompt text and a fresh server. The 9.4k
prompt produced these median rates (three requests per arm): group 8, 422.6 tok/s; group
16, 405.2 tok/s. At 32.7k tokens (two requests per arm), group 8 measured 68.9/78.2 s,
group 16 measured 70.0/84.4 s, and group 4 measured 70.2/88.2 s. The 32k samples overlap
and vary more than the differences between groups; neither increasing nor decreasing the
batch cap showed a prefill gain. The temporary override was removed, and production stays
at eight experts per group. `bench_prefill.py --nonce-prefix` now allows exact prompt
reproduction across fresh-server A/B arms.

## SwiGLU plus down-projection Q8_1 reuse (2026-10-06)

The generic GGUF route previously materialized the FP16 SwiGLU result, then launched a
separate Q8_1 quantizer before the packed down projection. The Triton SwiGLU kernel can
write the identical Q8_1 sidecar while producing FP16, removing that extra launch. Since
`q8_1_store` deliberately rounds through FP16, dispatch is restricted to FP16 gate/up output.
The default selector is further limited to ROCm gfx1030, one token, hidden=2560,
intermediate=640, top-k=10, and no installed FlashInfer; set `FT_GGUF_SILU_Q8=0` to force
the original path. Fused down/reduce and fused activation routes do not use the sidecar.

On the RX 6800 (ROCm 7.1 / PyTorch 2.11), exact Q8_1 parity against the GGML quantizer and
exact route-output parity were verified by graph replay, including zero and large inputs.
An interleaved 500-replay x 15-trial synthetic Q4_0 route measured 77.208 us baseline and
73.730 us with reuse (4.5% faster). A repeat at 300 x 9 measured 77.244 vs 74.102 us for
Q4_0 and 79.778 vs 76.642 us for IQ4_NL. The staged checkout lacked the optional fused
route-reduction helper, so it was disabled for both arms; these are route-level results, not
a full-model TG result. The Python dispatch and Triton activation came from the current
tree, using the remote checkout's compatible prebuilt GGUF extension. No XTX result is
claimed: WSL PyTorch cannot access its ROCm device, and the production selector excludes
gfx1100.

## Indexed IQ3_S expert dequant for grouped prefill (2026-10-06)

The grouped prefill path previously copied each selected expert's packed gate/up bytes with
`index_select`, then dequantized that temporary. A new IQ3_S-only kernel indexes the packed
bank directly and writes the selected dense experts in the same order. It shares the same
per-block decode helper as the existing IQ3_S dequant kernel, preserving its arithmetic.
The grouped path is opt-in with `FT_MOE_INDEXED_IQ3S_DEQUANT=1`; other GGUF types and the
default path are unchanged.

On RX 6800 (ROCm 7.1 / PyTorch 2.11), the current source and GGUF extension were built and
tested with the real DASLab Flash-Next layer 17 IQ3_S gate/up weights and IQ4_NL down weights.
The live model's layer-specific bank view can have padding between expert slots, so the
kernel accepts contiguous packed rows with a byte-strided expert pitch rather than requiring
the whole bank to be contiguous. Exact parity tests cover padded expert slots, an aligned
nonzero storage offset, nonconsecutive/reordered/duplicate IDs, and both ID widths. A 2D launch
grid (block index x selected-expert slot) avoids per-CTA division and remainder. For groups
of 1/4/8 experts, gather+dequant measured 35.27/94.98/172.90 us versus 21.92/39.83/64.59 us
indexed (1.61x/2.38x/2.68x). The one-expert 2D kernel is slower than the earlier 1D index
mapping (21.92 vs 17.96 us), but remains faster than gather+dequant; grouped prefill mostly
forms eight-expert groups at these token counts. The complete one-layer grouped call,
including host planning, allocations, GEMMs and scatter, improved 33.327 to 29.821 ms at
2,048 tokens and 74.792 to 72.306 ms at 8,192 tokens. FP16 layer outputs differed by at most
3.1e-5 and passed
`rtol=1e-3, atol=1e-4`; the small residual variation is in the grouped GEMM path, while
dequant itself is exact.

A first full-model prompt A/B completed without errors but did not reproduce the layer win.
Using separate server starts and one request per prompt, the baseline/indexed times were
24.12/24.86 s for 10,312 prompt tokens and 94.10/115.15 s for 41,069 tokens. Since this was
not an interleaved, repeated A/B and the short case was nearly tied, it does not establish a
kernel regression; it does mean the local layer gain is not yet an end-to-end speed claim.
Keep the selector opt-in until a repeated, cache-matched full-model comparison confirms a
benefit. The synthetic parity test initially produced NaNs because its second IQ3_S block
had an uninitialized scale; the fixture now sets both block scales and passes on RX 6800.
