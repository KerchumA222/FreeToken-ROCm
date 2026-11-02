# Windows HIP microbenchmark

`bench_qsa_sparse_decode.py` launches FreeToken's production QSA TurboQuant partial and
split-merge Triton kernels through HIPLauncher, without requiring ROCm-enabled PyTorch. It
interleaves graph-timed comparisons of the gfx1100 default (4 warps/2 stages), 4 warps/1
stage, and 2 warps/1 stage at 32k and 128k contexts. The default expanded selection width
is 8195 (an 8192-token budget plus the ratio-4 tail). This is kernel-only evidence; a win
must still be checked on the RX 6800 and in model TG before adding architecture dispatch.
The harness uses the default expanded-index mode (`FT_QSA_COMPRESSED_INDICES=0`),
precomputed key scales, and FP32 TurboQuant centroids. Run from WSL when the local GPU is
idle. It checks a CPU oracle case with a permuted page table, page-boundary indices,
duplicates, and a `-1` slot; each GPU run also compares the default kernel with that oracle
and requires close output parity for the tuning variants:

```bash
uv run python benchmarks/windows_hip/bench_qsa_sparse_decode.py --contexts 32768 131072 --topk 8195
```

The variants can be compiled without initializing HIP or using the GPU with
`uv run python benchmarks/windows_hip/bench_qsa_sparse_decode.py --compile-only`.

`bench_gemma_rmsnorm_q8.hip` compares native HIP Gemma RMSNorm+Q8_1 mappings with separate
normalization and quantization kernels at hidden size 2560. On the RX 7900 XTX (gfx1100,
HIP SDK 7.2), one CTA per row was bit-exact but slow at 5.58 us. One CTA per Q8 block
repeats the row reduction, exposing more parallelism at low row counts. At one row, 512
threads measured 1.56 us versus 3.44 us separate; at four rows, 256 threads measured 2.35
us versus 3.53 us separate. Both selected shapes matched FP16 and Q8 bytes exactly. At 32
rows all block-CTA sizes lost to the separate path. This is a native-HIP architecture probe,
not the production Triton implementation; the corresponding RX 6800 Triton candidate helps
only at low rows and is not dispatched. A benchmark-only fused residual-add version uses one
CTA per Q8 block to own disjoint residual/output columns while repeating the row reduction.
On RX 7900 XTX it matched normalized FP16, residual, and Q8 bytes exactly; at rows 1/2 the
512-thread mapping measured 1.71/1.80 us, and at rows 3/4 the 256-thread mapping measured
2.43/2.57 us, versus 6.21-7.02 us for the row-fused path. At row 4, grouping four Q8
blocks per CTA further improved 256-thread timing from 2.420/2.431 us to 2.025/2.027 us in
two 1,500-replay x 15-trial runs, with exact outputs. A 512-thread/group-4 follow-up measured
1.712/1.751 us in two more runs, also exact, about 15% faster than 256-thread/group-4.
Grouping was not selected for rows 1-3:
it lost at row 1 and improved rows 3 by only 3-5%. It regressed at 32 rows, so the Triton
implementation is shape-gated to <=4 rows and opt-in with `FT_Q8_NORM_BLOCK_SPLIT=1` on
gfx1100 only. It selects 16 warps / one block per CTA at rows 1-2, 8 warps / one block at
row 3, and 8 warps / four blocks at row 4. The actual Triton HSACO was compiled and run on
the RX 7900 XTX from WSL through Triton's HIP launcher (the WSL PyTorch build is CPU-only).
Rows 1-4 matched the actual production row-fused Triton kernel bit-for-bit for normalized
FP16, residual, and Q8 bytes, with source inputs unchanged. An independent interleaved graph
A/B at 300 launches x 9 trials compared production against the selected split shape on
RX 7900 XTX: rows 1: 4.534 vs 3.357 us, rows 2: 4.904 vs 3.922 us, and rows 3: 5.799 vs
3.690 us. At row 4, a longer 1,000-launch x 15-trial sweep measured production at 5.202 us
and split groups 1/2/4/8 at 3.507/3.584/3.410/3.473 us; group-4 remains selected. Inputs
are restored before each graph replay outside the event interval, so repeated in-place
production launches never accumulate residual updates. These measurements compare the real
production implementation, unlike earlier timings that used group-1 as the reference.
An interleaved follow-up (500 launches x 11 trials) swept groups 1/2/4/8 together at rows
1-3 and rows 4 with both 8- and 16-warp CTAs. Group-1 remained fastest at rows 1-3:
3.237/3.483/3.308 us. At row 4, group-4/8-warps measured 3.450 us versus 3.565 us for
group-1 and 3.660 us for group-4/16-warps; this small delta leaves the existing config
unchanged. Every candidate matched normalized FP16, residual, and Q8 bytes exactly. Run
`--rows 1,2,3 --blocks-per-cta 1 2 4 8` and
`--rows 4 --blocks-per-cta 1 2 4 8` to reproduce.
The block-split dispatch writes fresh outputs to keep inputs immutable across CTAs; graph
timings exclude PyTorch allocation overhead, and there is no end-to-end serving/TG result
yet. Raw `hipModuleLaunchKernel` is not a valid Triton launcher here because it omits
Triton's hidden launch arguments; use the verifier below, which exercises the Triton HIP
launcher.
Reproduce with
`run_gemma_rmsnorm_q8.ps1 -Repeats 1000 -Trials 11` for native HIP and
`uv run python benchmarks/windows_hip/verify_triton_gemma_rmsnorm_q8.py --repeats 1000 --trials 15`
for Triton parity and interleaved graph timings.

`bench_iq3_moe.hip` A/B benchmarks FreeToken's IQ3_XXS gate/up + SwiGLU decode
kernel against an experimental paired-dot version that shares each Q8
activation load across the gate and up projections. It includes the repository
`moe_vec.cuh` and `vecdotq.cuh` directly, checks both outputs against separate
IQ3_XXS and SwiGLU kernels, then reports median HIP-event time and estimated
expert-weight read rate. The default shape matches Flash-Next: hidden 2560,
intermediate 640, top-k 10.

The paired-dot kernel measured 1.18x throughput (15.5% lower latency) on the
RX 7900 XTX, but only 0.79x throughput (26.9% higher latency) on the RX 6800.
FreeToken therefore keeps it opt-in with
`FT_GGUF_IQ3_PAIRED_DOT=1`, and the runtime only enables it on ROCm `gfx1100`.
The normal fused kernel remains the fallback elsewhere. Verify the full model
before enabling it in a production run.

An interleaved repeat on 2026-10-05 used 1,000 replays x 15 trials at the same
shape and seed. Paired-dot was 1.19x faster than fused on the RX 7900 XTX both
kernel-only and with Q8 activation quantization included. On the RX 6800 it was
0.79x kernel-only and 0.81x with quantization included. The Q8 quantizer in this
microbenchmark mirrors the production block layout and math. Compare fused vs
paired within each timing mode; absolute times across modes are affected by GPU
clock state.

For hidden size 2560, the paired-dot loop can use its known ten IQ3 blocks per row
as a compile-time bound. On the RX 7900 XTX this static-loop specialization measured
19.8 us versus 24.8 us for dynamic paired-dot (1.25x); quantize-plus-kernel measured
15.1 us versus 18.5 us (1.22x). It was bit-identical to dynamic paired-dot for all
6,400 outputs. On the RX 6800 it also sped up paired-dot by 1.26x, but only to 35.9 us,
essentially matching the existing fused kernel at 35.8 us. Since the paired kernel is
already capability-gated to gfx1100, the specialization stays inside that opt-in path;
other shapes retain the dynamic loop. This is a kernel microbenchmark result, not an
end-to-end tok/s claim. The RX 6800 ROCm 7.1 JIT extension build succeeded, and all
10 tests in `tests/kernels/test_gguf_mmq.py` passed, including exact fused/paired parity
through graph replay.

The static-loop path was re-swept at `MMV_Y` 1, 2, 4, 8, and 16 (400 replays x 9
trials, same seed). Times in microseconds, paired-dot only:

| `MMV_Y` | RX 7900 XTX | RX 6800 |
|---:|---:|---:|
| 1 | 19.24 | 35.89 |
| 2 | 19.42 | 35.96 |
| 4 | 19.48 | 36.03 |
| 8 | 19.92 | 36.43 |
| 16 | 20.38 | 37.82 |

The existing `MMV_Y=1` remains best. The `__expf` variant was also within 0.4% of
`expf` in the latest interleaved runs, while changing one fp16 output by one ULP
for the tested seed; it remains benchmark-only.

A shorter cross-check on 2026-10-05 used 100 replays x 7 trials at the model-shaped
SwiGLU dimensions. Static-loop paired-dot measured 20.34/21.28/21.19/21.01 us on the
RX 7900 XTX and 35.97/36.01/36.08/36.48 us on the RX 6800 for `MMV_Y=1/2/4/8`.
The paired kernel measured 25.86-26.25 us versus 30.48-30.84 us fused on the XTX;
on the RX 6800 paired-dot measured 45.4-45.5 us versus 35.8-36.1 us fused. This
reconfirms both the `MMV_Y=1` choice and the `gfx1100` capability gate.

`bench_hadamard_qrotate.hip` compares shared-memory and wave-shuffle FWHT rotations
with the same dense FP32 rocBLAS SGEMM used by the TurboQuant QSA prefill path. It
includes FP16-to-FP32 conversion and output casting in the dense timing. The
wave-shuffle variant is bit-identical to the shared-memory FWHT and improved its
kernel time on both cards:

| Query-head rows | RX 7900 XTX shared / wave / dense | RX 6800 shared / wave / dense |
|---:|---:|---:|
| 12,288 | 0.041 / 0.029 / 0.090 ms | 0.069 / 0.055 / 0.200 ms |
| 196,608 | 0.604 / 0.516 / 1.630 ms | 1.059 / 0.907 / 3.006 ms |

The standalone timings do not include PyTorch dispatch. A native HIP integration was
tested on the RX 6800 but discarded: repeated replay of the 512-row TurboQuant capture
was slower than dense rotation (about 2.32 ms vs 2.24 ms for the full TQ64 GEMM, and
0.279 ms vs 0.185 ms for the isolated PyTorch rotation call). No production HIP FWHT
dispatch remains. The earlier Triton FWHT is still separately opt-in and was slower
than dense rotation on the RX 6800.

`bench_moe_scatter.hip` compares the current 64x64 grouped-MoE output scatter tile
with wider/taller HIP atomic-scatter tiles. This is an architecture probe, not a
replacement for testing the production Triton kernel. On the RX 7900 XTX, 64x64 was
best among the tested shapes at 64/128/256 columns (48/94/208 us); the RX 6800's
production Triton sweep favored 16x256 (41/86/150 us). A follow-up production-wrapper
sweep measured 40.6/78.0/147.1 us at 64/128/256 rows versus the existing 56.1/100.6/183.5
us. FreeToken now uses shape-specific taller tiles only on gfx1030; gfx1100 retains 64x64.
Set `FT_MOE_RDNA2_SCATTER=0` to force the old geometry for A/B or rollback.
HIP outputs matched the 64x64 reference within 6e-8. A two-pair RX 6800 serving A/B at
7.7k input showed no consistent prefill or TG win: the tuned arm was faster in one pair and
slightly slower in the other, while mean TG was 17.06 vs 17.14 tok/s. The dispatch is kept
for its isolated kernel win, without claiming an end-to-end improvement. The XTX HIP
benchmark uses FP32 inputs while production scatter consumes FP16 expert outputs, so compare
tile rankings rather than absolute times.

`bench_hc_gate_mix.hip` probes the Qwen4 2,560-wide hyper-connection gate/mix decode
tile on Windows HIP. The RX 7900 XTX favored 64 elements / one warp over 512 / four
warps at one and four rows (0.93 vs 1.60 us; 0.96 vs 1.61 us), with exact FP16 output
parity against its 512/4 baseline. This native probe omits
the fused Q8_1 store; use the production Triton sweep
[`bench_hc_gate_mix.py`](../bench_hc_gate_mix.py) for correctness and RX 6800 performance.
Run it with `./run_hc_gate_mix.ps1 -Rows 1 -Repeats 1000` (also try `-Rows 4`).

A wider XTX sweep (HIP SDK 7.2, 1,500 launches x 11 trials) tested 32/64/128/256/512
elements per CTA at one and four rows. Configurations with one output per lane were all
within 0.92-0.94 us (32/1, 64/1, 64/2, 128/2, 256/4); larger tiles that looped over
multiple outputs per lane measured about 1.48 us (128/1, 256/2, 512/4). Every tested
configuration matched FP16 output exactly. This confirms the small-tile result but does not
identify a faster winner among one-output-per-lane mappings, and does not include Q8_1.

`bench_iq4nl_down_reduce.hip` compiles the production IQ4_NL down-projection and fused
down/reduce kernels into a native HIP A/B. On the RX 7900 XTX, Q8 quantize + separate GEMV
+ route reduction measured 14.76 us at one token and 57.13 us at four tokens. The fused
kernel measured 18.45/70.54 us (0.80x/0.81x); 2-row CTAs recovered only to 18.35/68.41 us
(0.80x/0.84x), while 3-row CTAs were slower. All outputs were bit-identical. The native
baseline's route reduction is a simple HIP port rather than FreeToken's Triton reduction,
so this is directional architecture evidence; the RX 6800 production-wrapper A/B remains
the authoritative comparison. Together, neither GPU supports enabling the fused path for
decode. Reproduce with `run_iq4nl_down_reduce.ps1 -Tokens 1 -Repeats 500 -Trials 11`.

`bench_iq3_swiglu_q8_fusion.hip` tests whether the paired IQ3_XXS gate/up + SwiGLU kernel
can also write the Q8_1 sidecar needed by the down projection, eliminating a follow-up
quantization launch. It matched both the FP16 intermediates and Q8 bytes exactly, but did
not improve the complete quantize + SwiGLU + output-quantize sequence. On the RX 7900 XTX,
separate kernels took 9.31 us vs 13.98 us fused with 32 warps per CTA; sweeping 4/8/16/32
warps left the fused path at 15.53/14.57/14.04/13.98 us. On the RX 6800, the best fused
tile (8 warps) was 51.81 us vs 51.49 us separate. This CTA grouping is rejected; the saved
launch does not offset the loss in GEMV throughput. Reproduce with
`run_iq3_swiglu_q8_fusion.ps1 -Repeats 1000 -Trials 15 -WarpsPerCta 8`.

`bench_iq4nl_compact_q8.hip` tests launching the Q8_1 quantizer only over the live
640-column IQ4_NL down-projection input while keeping the existing 1,024-column row
stride. The quantized blocks consumed by the GEMV and all outputs matched the full padded
quantizer exactly. However, quantize + down-GEMV replay was unchanged: 8.900 vs 8.911 us
on the RX 7900 XTX and 42.369 vs 42.348 us on the RX 6800 (full vs compact). The smaller
grid is not enough to matter beside the expert GEMV, so no production dispatch was added.
Reproduce with `run_iq4nl_compact_q8.ps1 -Repeats 1000 -Trials 15`.

`bench_iq4nl_moe_mmv_y.hip` additionally compares VDR widths for the separate IQ4_NL
decode GEMV at hidden=2560, intermediate=640, top-k=10. Interleaved HIP graph replay of
the current VDR=2/MMV_Y=1 against VDR=4/MMV_Y=1 measured 13.72 vs 12.16 us on the RX
7900 XTX (1.13x) and 38.39 vs 36.29 us on the RX 6800 (1.06x). VDR=4/MMV_Y=4 measured
12.56/36.28 us. Outputs differ from VDR=2 in 21/25,600 values, with max absolute error
0.03125 from changed FP32 reduction order; production parity and graph-replay checks pass
at `atol=0.05`. The opt-in `FT_GGUF_IQ4NL_VDR4=1` path is shape- and architecture-gated
to this decode case. A graph-enabled full-model A/B on the RX 6800 (13,551 prompt tokens,
126 decode steps, bias 2, TurboQuant 4-bit KV) measured 20.28/20.66/21.11 tok/s for
control and 20.53/21.38/21.73 tok/s for VDR4. The ranges overlap and greedy output hashes
varied within each arm, so this shows no reliable TG gain; VDR4 remains off by default.
The earlier eager-mode A/B was slower and is not used as production evidence. Reproduce with
`run_iq4nl_moe_mmv_y.ps1 -Repeats 1000 -Trials 15`.

A follow-up changed the VDR=4 helper's packed IQ4_NL lookup from two adjacent 16-bit loads
to one 32-bit load. The candidate was bit-identical to the existing VDR=4 helper over
25,600 outputs. Across three interleaved graph-replay runs on the RX 7900 XTX, it measured
12.07-12.14 us versus 12.24-12.32 us for the existing VDR=4 path (about 1.5-1.8% faster).
An expanded interleaved sweep (1,500 graph replays x 15 trials) measured 7.98 us for
VDR=4/MMV_Y=1 with the 32-bit load versus 8.10 us for the existing VDR=4 helper on the
RX 7900 XTX. The 32-bit-load MMV_Y=2/4/8 variants measured 8.18-8.28 us, so the gain was
specific to MMV_Y=1. On the RX 6800, the same sweep measured 36.31 us versus 36.30 us for
MMV_Y=1; MMV_Y=2/4/8 were also effectively tied. The lookup was bit-identical on both
GPUs, but this small XTX-only increment does not justify a production dispatch; the
benchmark keeps the explicit-load variant for future compiler/toolchain comparisons.

`bench_iq2xs_crossover.hip` is a native-HIP diagnostic for FreeToken's IQ2_XS MMVQ and
dequant kernels at the Flash-Next shapes. Its direct `rocblas_hgemm` call does not match
production `_dense_gemm` (PyTorch matmul plus Triton transpose), so its crossover timings
must not be used to set FreeToken dispatch thresholds. It uses synthetic packed weights and
is not a model-level test. Run `run_iq2xs_crossover.ps1 -Repeats 500 -Trials 11`.

`bench_iq2s_moe_mmv_y.hip` sweeps `MMV_Y` for the production `moe_vec_q` IQ2_S/Q8_1
expert matvec at Flash-Next's `2560 x 1280`, top-k 10, decode shape. The XTX favored 16
rows per CTA at 16.81-16.89 us versus 18.01-18.07 us at the current `MMV_Y=1` (about
6.6% faster); `MMV_Y=32` lost. The RX 6800 favored the existing geometry: 31.24 us at 1
versus 31.80 us at 16 (about 1.8% slower), and 32.89 us at 32. Every geometry was
bit-identical across 12,800 output rows on both cards. These timings start from already
quantized Q8_1 activations and omit launch-wrapper, activation-quantization, and model
effects. FreeToken therefore keeps `MMV_Y=16` opt-in via `FT_GGUF_IQ2S_MMV_Y16=1`, and
only for gfx1100 with IQ2_S, `input_cols=2560`, `row=1280`, and one token. This is an
isolated kernel result; no end-to-end tok/s gain is claimed. Reproduce on Windows with:

```powershell
.\run_iq2s_moe_mmv_y.ps1 -Repeats 500 -Trials 11
```

A follow-up XTX sweep added `MMV_Y=12/20/24` (400 replays x 9 trials). The plain matvec
measured 17.25 us at 16, 17.33 us at 20, and 17.54/17.58 us at 12/24, so none displaced
16. Fused matvec+SwiGLU measured 16.05 us at 1, 16.11 us at 8, 16.60 us at 12, and
16.67 us at 16/24; no new fused geometry won. All tested outputs remained bit-identical.
These additional settings remain benchmark-only.

Use `-HipArch gfx1030` when running on the RX 6800.

`bench_iq1m_swiglu.hip` compares IQ1_M gate/up MMVQ plus a separate SwiGLU launch with
the existing generic fused MMVQ/SwiGLU template at hidden 2560, intermediate 640, and
top-k 10. It uses resident synthetic blocks with valid IQ1_M scale fields and prequantized
Q8_1 activations and checks output bits. The timer captures each arm into a HIP graph so
the two-kernel baseline and one-kernel fused candidate are measured without per-launch
host enqueue gaps. Two graph-replay runs on the RX 7900 XTX (gfx1100; 1,000x11 and
1,500x15 replays/trials) found separate at 9.18-14.09 us, fused dynamic at 12.56-18.73 us,
and static `MMV_Y=1/2/4/8` at 12.55-19.14 us; static `MMV_Y=16` was slower still. Outputs
were bit-identical. These results supersede the earlier non-graph timing, which had
incorrectly suggested a fusion win. A benchmark-only paired-dot helper and a parallel
gate/up variant were added to the sweep. On RX 7900 XTX, paired-dot and generic fused
were both slower than separate in two longer follow-up runs (11.58 vs 15.89 us and
14.14 vs 18.50 us respectively); all candidates remained bit-identical. The paired helper
therefore has no XTX production case. On RX 6800, the existing separate IQ1_M matvec
measured 59.3 us at `MMV_Y=1` and 55.8-55.9 us at `MMV_Y=16` (~6% faster), while the
XTX separate path showed no `MMV_Y=16` gain. This supports only the opt-in, exact-shape
gfx1030 dispatch. The RX 6800 production wrapper was also timed with synthetic IQ1_M
weights, internal Q8_1 quantization, and graph replay: two paired runs measured
52.55 vs 49.00 us/call (300x9) and 52.39 vs 48.98 us/call (500x13), about 7% faster
with the opt-in. Its automatically selected M1/M16 outputs matched bit-for-bit. The
extension-backed selector and full routed-layer parity tests passed after syncing the
scratch checkout's activation and Q8 helper sources. These are not full-model tok/s
results. Reproduce with
`run_iq1m_swiglu.ps1 -Repeats 1500 -Trials 15` (use `-HipArch gfx1030` on RX 6800).
For the production-wrapper timing, run
`PYTHONPATH=python uv run python benchmarks/bench_gguf_iq1m_mmv_y.py --repeats 500 --trials 13`.

A newer 1,500x15 graph-replay sweep on RX 6800 compared more row tiles and gate/up kernels:
separate MMV_Y=1/2/4/8/16 measured 59.33/59.06/59.10/57.87/55.95 us; generic fused
SwiGLU measured 50.25 us; and the paired IQ1_M dot measured 47.95 us. The paired
MMV_Y=2/4/8 versions were slower at 49.20/49.64/49.72 us. Every result was bit-exact.
The production paired kernel is opt-in as `FT_GGUF_IQ1M_PAIRED_SWIGLU=1`, gated to the
matching gfx1030 shape; RX 7900 XTX did not benefit from the paired variant. The full
synthetic route measured 80.50 us paired versus 91.61 us separate (1.14x), but a five-run
32k-context model A/B showed no TG gain beyond run-to-run spread (15.67 vs 15.63 tok/s).
The kernel therefore remains opt-in pending a repeatable serving improvement.

The same harness compares the existing IQ2_S matvec plus SwiGLU against the generic fused
gate/up template. Fused output was bit-identical over 6,400 values. On the XTX, separate
was 17.61 us and fused `MMV_Y=8` was 16.07 us (1.10x); on the RX 6800, separate was 35.10
us and fused `MMV_Y=4` was 29.00 us (1.21x). The production Python/C++ route was then
measured on the RX 6800 with the synthetic-weight graph harness: 81.15 us/call separate
versus 72.07 us/call fused (1.126x), exact output parity. That measurement includes Q8_1
quantization, down projection, route reduction, and output allocation. FreeToken enables
the fused path only with `FT_GGUF_FUSED_IQ2S_SWIGLU=1`, for one-token IQ2_S Flash-Next
gate/up (`2560` hidden, `1280` gate/up rows, top-k 10). It is off by default because the
full-model A/B below showed no TG improvement.

On the RX 6800 with `Qwen3.8-Flash-Next-IQ2_S-Q2SYM`, separate versus fused three-run
medians were 10.03 vs 9.90 tok/s eager and 23.50 vs 23.32 tok/s with disk-tier graphs
enabled. All arms produced the same greedy output hash (`5eac3becf6e7`) over 94 measured
decode steps. These are ties within run-to-run variation, not a model-level win. Reproduce
the synthetic production-route timing with:
Reproduce the production route timing on RX 6800 with:

```bash
PYTHONPATH=python uv run python benchmarks/bench_gguf_iq2s_swiglu.py --repeats 40 --trials 9
```

`bench_moe_gather_transpose.hip` ports the grouped-MoE prefill gather+transpose to a
single shared-memory tile and compares it with separate gather and transpose kernels.
On the RX 7900 XTX (`gfx1100`, HIP SDK 7.2), all outputs were bit-identical. Times are
per logical operation, median HIP-graph replay; the two-pass column is the baseline and
the listed fused tile is the fastest among the tested shared-memory tile shapes:

| Experts x rows x hidden x cols | best fused tile / time | 64x64 tile | two-pass | speedup vs two-pass |
|---|---:|---:|---:|---:|
| 8 x 2048 x 2560 x 64 | 16x64 / 7.35 us | 7.85 us | 27.01 us | 3.68x |
| 8 x 2048 x 2560 x 128 | 64x16 / 14.85 us | 15.84 us | 56.49 us | 3.81x |
| 8 x 2048 x 2560 x 256 | 32x64 / 28.80 us | 30.58 us | 127.07 us | 4.41x |
| 8 x 2048 x 2560 x 512 | 64x32 / 55.34 us | 56.21 us | 296.79 us | 5.36x |
| 8 x 4096 x 2560 x 1024 | 64x64 / 114.12 us | 114.12 us | 853.29 us | 7.47x |

This confirms the value of fusing the two layout operations on gfx1100. It is not a
production Triton A/B: the HIP tile mapping differs from Triton's, and the production
kernel already performs the gather+transpose in one launch. Tile-shape gains over 64x64
are only about 5-6% for the smaller column groups and at most 1.6% at 512 columns, so no
FreeToken dispatch change is justified from this probe alone. The two-pass values and
speedups above are corrected logical-operation latencies. The original harness divided
by the two reference kernels and therefore reported per-kernel latency for that column;
the fused timings did not change. Reproduce with:

```powershell
.\run_moe_gather_transpose.ps1 -Experts 8 -Hidden 2560 -Cols 512 -Repeats 50 -Trials 7
```

`bench_moe_silu_transpose.hip` tests the other grouped-prefill layout transform:
FP16 SwiGLU (`silu(gate) * up`) from `[experts, 2 * intermediate, tokens]` to
`[experts, tokens, intermediate]`. It compares two kernels (SwiGLU then transpose)
with a shared-memory fused kernel and a direct-store fused kernel. On the RX 7900 XTX
(gfx1100, HIP SDK 7.2), using 8 experts and intermediate 640, all paths matched the
two-kernel reference bit-for-bit. Representative fastest shared tile, default 64x64
shared tile, direct-store 64x64, and two-kernel timings (microseconds per logical
operation, median HIP-graph replay) were:

| token rows per expert | best shared tile / time | shared 64x64 | direct 64x64 | two-kernel |
|---:|---:|---:|---:|---:|
| 64 | 16x32 / 3.02 | 5.03 | not recorded | 9.12 |
| 128 | 64x16 / 4.22 | 5.46 | 13.01 | 17.98 |
| 256 | 32x32 / 8.53 | 8.97 | not recorded | 37.82 |
| 512 | 32x64 / 16.26 | 17.21 | 54.24 | 75.77 |
| 1024 | 32x64 / 31.97 | 32.25 | not recorded | 148.74 |

The shared-memory path is 3.0-4.7x faster than the two-kernel reference at these
shapes, and tile shape matters most below 256 rows (64x64 shared is 66% slower than
the best tile at 64 rows). At 512 rows the best shared tile is only about 6% faster
than 64x64; at 1024 rows it is under 1%. The naive direct-store HIP port was much
slower than the shared tile, but it is not equivalent to Triton's compiler-selected
layout. A follow-up comparison reversed the direct-kernel thread mapping so lanes
write contiguous output elements. At 64 rows, `BC=64, BI=16` took 2.60 us versus
3.02 us for the best shared tile; at 128 rows it took 3.57 us versus 4.28 us. At 512
rows it measured 13.77-14.20 us versus 16.35-16.58 us. Outputs were bit-identical. A
256-row group showed no advantage
(8.44 us output-store versus 8.42 us shared); at 1024 rows output-store was 30.11 us
versus 32.97 us shared. For the shared-memory path, 256 threads were best at 128 rows;
128 or 256 threads were within about 2% at 512/1024 rows, and 512 threads consistently
lost. For the output-contiguous direct tile, 256 threads won the 512-row sweep: 128
threads took 21.87 us and 512 took 15.73 us versus 14.20 us at 256. This supported
trying a store-oriented Triton tile. The ROCm Triton parity test passed all five
non-divisible-shape cases on the RX 6800 (exactly equal to the existing Triton kernel).
A tile sweep used 8 experts, intermediate 640, 3 warmups, 20 replays per timing sample,
and the median of five HIP-event samples. Best kernel-only times for input-oriented vs
output-oriented stores were:

| token rows per expert | input-oriented | output-oriented |
|---:|---:|---:|
| 64 | 20.6 us (16x32, 8 warps) | 20.5 us (16x16, 4 warps) |
| 128 | 20.0 us (128x32, 4 warps) | 20.5 us (32x64, 4 warps) |
| 256 | 20.6 us (64x32, 8 warps) | 20.8 us (16x32, 4 warps) |
| 512 | 21.2 us (128x64, 4 warps) | 21.3 us (128x32, 4 warps) |
| 1024 | 30.8 us (128x32, 4 warps) | 30.6 us (128x32, 4 warps) |

The output-oriented mapping is effectively tied at 64/1024 rows and slower at 128-512;
the differences are small enough to be measurement noise, so this is not a production
win on gfx1030. Keep the candidate as a benchmark option only. The wrapper timing was
about 29-32 us because it includes output allocation; compare the kernel-only candidate
times above when judging tile geometry. No production dispatch change is justified.

The actual Triton kernels were also compared through Triton's HIP launcher on the RX
7900 XTX (gfx1100, HIP SDK 7.2), using 8 experts, intermediate 640, and 1,000 graph
replays x 11 interleaved trials. The current input-store 64x64 kernel versus the
output-store 128x32 tile measured 11.32/10.80 us at 128 columns, 12.23/11.84 us at 256,
19.80/20.44 us at 512, and 35.81/29.91 us at 1,024. The output-store 128x64 tile measured
22.81/23.68/26.01/44.23 us at those sizes. Outputs were bit-identical. The 128x32 win is
limited to the largest tested shape and saves about 6 us per logical call; routing-column
frequency and end-to-end impact are unknown, so no gfx1100 dispatch is justified yet.
Unlike the native HIP direct-store experiment above, this uses the production Triton
kernels and launcher. Reproduce with:

```bash
PYTHONPATH=python:. uv run python benchmarks/windows_hip/verify_triton_moe_silu.py \
  --cols 128 256 512 1024 --repeats 1000 --trials 11
```

Reproduce the RX 6800 sweep with:

```bash
uv run python benchmarks/bench_moe_prefill_layout.py --op silu \
  --experts 8 --intermediate 640 --cols 64 128 256 512 1024 --warmup 3 --repeats 20
uv run pytest tests/moe/test_moe_prefill_layout.py -q
```

Without a GPU, the parity test can still check indexing and masks using Triton's CPU
interpreter, but this does not test architecture-specific behavior:

```bash
TRITON_INTERPRET=1 uv run pytest tests/moe/test_moe_prefill_layout.py -q
```

Reproduce with:

```powershell
.\run_moe_silu_transpose.ps1 -Experts 8 -Intermediate 640 -Cols 512 -Repeats 30 -Trials 7
```

From Windows PowerShell at the repository path:

```powershell
.\run_windows_hip.ps1
```

Override the shape and repetitions positionally or by name, for example:

```powershell
.\run_windows_hip.ps1 -Hidden 2560 -Intermediate 640 -TopK 10 -Repeats 500
```

To test the query-rotation candidate on the RX 7900 XTX:

```powershell
.\run_hadamard_qrotate.ps1 -Repeats 100 -Trials 9 -HipArch gfx1100
```

To probe grouped-MoE scatter tiles:

```powershell
.\run_moe_scatter.ps1 -Experts 8 -Hidden 2560 -Cols 128 -Tokens 2048 -Repeats 200
```

The script defaults to the HIP SDK at `C:\PROGRA~1\AMD\ROCm\7.2`; pass
`-HipRoot` if it is installed elsewhere. It builds the executable under the
Windows temporary directory and compiles for `gfx1100`. Use `-HipArch gfx1030`
when running on the older RX 6800 instead.

`-MmvY` sweeps the kernel's warps-per-CTA setting (1, 2, 4, 8, or 16) without
changing the kernel math. This is intended for launch-geometry experiments;
the value used by FreeToken remains 1 unless a measured win is validated on
the target GPUs.

`bench_qsa_index_gather.hip` probes the QSA compressed-block index path on native
HIP. At context 131,072 and 8,192 selected tokens, it compares block expansion plus
FP16 K/V gathers against reconstructing token IDs during the gather. The RX 7900 XTX
measured 9.20/7.86 us for a 4-token tile, 9.89/8.82 us for 8 tokens, and 11.52/10.62 us
for 16 tokens (expanded/compressed); all outputs matched exactly. This is only an index
and gather proxy: it uses one KV head and omits TurboQuant unpack, QK/PV math, softmax,
and GQA sharing, so it does not establish an attention-kernel or serving gain. Reproduce
with `run_qsa_index_gather.ps1 -Repeats 300 -Trials 11`.

`bench_qsa_gemm_attention.hip` carries that comparison through the full sparse-attention
sequence: FP16 K/V gather, grouped QK GEMMs, softmax, and PV GEMMs for 24 query heads / 2
KV heads / head dimension 256. On the RX 7900 XTX at context 131,072 and top-k 8,192,
expanded vs compressed measured 122.880/122.494 us, 125.731/124.425 us, and
138.535/137.724 us for 4/8/16 tokens per gather CTA. Outputs were bit-identical. The
gather-only win mostly disappears once attention math is included; this does not support
an XTX production dispatch. The benchmark uses FP16 K/V rather than TurboQuant and a
rocBLAS attention implementation, so it is architecture evidence rather than a timing
comparison with FreeToken's Triton kernel. Reproduce with
`run_qsa_gemm_attention.ps1 -Repeats 100 -Trials 11`.
At top-k 2,048 the same 4/8/16-token layouts measured 37.039/36.137 us,
36.811/35.953 us, and 34.546/33.143 us; the absolute savings stayed below 1.5 us.

`bench_hc_combine_norm.hip` compares the Qwen4 combine + grouped RMSNorm + Q8_1 sequence
against one fused kernel. Its separate arm uses two kernels, with Q8_1 written by the
RMSNorm kernel, matching FreeToken's unfused sequence. On the RX 7900 XTX, both arms
matched combined FP16, normalized FP16, and Q8_1 bytes exactly. A fresh repeat (1,500 graph
replays x 15 trials, twice per shape) supersedes the earlier small-row result: at one row,
512 threads measured 2.44/3.26 us and 32 rows measured 3.15-3.17/4.49-4.55 us
(separate/fused); the fused HIP port was slower. At 1,024 rows, two runs (500 replays x 15
trials) showed about 1.116x fusion speedup with 256 threads (180.9/162.0 and 181.3/162.2
us) and 1.118x with 512 threads (194.5/173.9 and 194.6/174.0 us). At row 256, the ranking
reversed between runs, so it is not a tuning point. A `gfx1100`-only Triton launch option
selects 512 elements / 8 warps for 1,024+ Q8 rows, behind `FT_HC_GFX1100_TUNING=1`; it
remains off by default and has not been tested through PyTorch/Triton on XTX. The HIP port
guides that experiment but does not establish a FreeToken serving win. Reproduce with
`run_hc_combine_norm.ps1 -Rows 1024 -Repeats 500 -Trials 15` (or change `-Rows` to 1/32).

For an RGP capture, start the Radeon Developer Service and launch
`RadeonDeveloperPanelCLI.exe` with `--remote-host 127.0.0.1`,
`--process bench_iq3_moe.exe`, and `--rgp-auto-capture=dispatch:10:1`; run the
benchmark while the panel CLI is listening. When invoking the executable
directly, use its sixth positional argument (`startup_delay_ms`, e.g. `5000`)
to leave time for the profiler to attach before the first dispatch. A nonzero
dispatch index avoids a known RGP auto-capture issue with index zero. On the
current Windows HIP SDK 7.2 / RX 7900 XTX setup, RGP attached but failed to
collect the HIP trace (`result: -2`), so no profile was produced. Instruction
tracing can be enabled with `--rgp-instruction-tracing`, but it adds overhead
and should be used for shader diagnosis rather than timing.
