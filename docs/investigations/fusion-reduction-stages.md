# Automatic stages for different reduction axes

Measured 2026-11-14 on the RX 6800, using the same ROCm 7.14 environment as
[the softmax investigation](fusion-softmax.md). This pass extends compiler
coverage: the previously rejected 128-row pool followed by a width-wise norm
now compiles from its torch formula. No model-specific kernel or IR builder
was added, and no serving dispatch was changed.

## Inspection and implementation

`python/freetoken/models/deepseek_v41/compressor.py:Compressor.forward_decode`
runs `gated_pool` and then the latent norm. Its prefill path expresses the same
pure region as softmax, weighted sum, dtype conversion and norm. The compression
axis and the latent-width axis are both large for ratio 128 / width 512.

Previously `fusion/compile.py:partition` rejected pure graphs with more than one
large reduction axis. Simply allowing both axes into a row program is unsafe:
the existing row writer owns one full vector axis, not an arbitrary 2-D tile.

`fusion/analyze.py:opportunities` now reports `reduction_axis_boundary` from
the dependency graph, including the upstream axes. `_partition_rows` recursively
cuts incompatible reductions into producer stages and then builds their users.
Small axes still use the existing unrolled schedule. There are no architecture
names in this decision.

Cuts retain adjacent rounding casts and layouts. An immediately following fp32
cast stays in the consumer: loading the rounded temporary already widens it.
This lets the pooled fp16 output and its fp32 norm input share one temporary,
rather than storing a second, widened copy. Stage dependencies use the existing
buffer allocator and launch sequence; each stage is tuned independently by the
existing coordinate search. Kernel boundaries supply the ordering between
stages on the current stream.

The 128-row pool + norm + q8 formula now produces two kernels: a pool writing a
rounded latent, followed by a fused norm + packed-output kernel. The hand path
uses pool, norm and quantization as three kernels. The four-row compression
formula continues to fit into one generated kernel, as before.

## Comparison with the hand kernels

Width 512, fp32 scores/values, fp16 latent and norm. Times are microseconds per
call, from captured graphs of sixteen calls, 100 replays and three trials.
Inputs are synthetic and reused. The Flash-Next server remained resident and
its model endpoint was healthy after the run.

| Ratio 128 region | Rows | Hand | Generated | Speedup | Generated kernels | Selected |
|---|---:|---:|---:|---:|---:|---|
| pool | 1 | 20.637 | 12.587 | 1.64x | 1 | generated |
| pool + norm | 1 | 23.358 | 13.575 | 1.72x | 2 | generated |
| pool + norm + q8 | 1 | 26.252 | 13.899 | 1.89x | 2 | generated |
| pool | 4 | 21.053 | 33.651 | 0.63x | 1 | library |
| pool + norm | 4 | 23.669 | 36.422 | 0.65x | 2 | library |
| pool + norm + q8 | 4 | 26.526 | 36.624 | 0.72x | 2 | library |

The single-row pooling advantage was already present in the preceding pass;
this change makes the following norm and quantization compile automatically.
It does not establish that splitting itself makes the pooling kernel faster.
At the time whole-region measured selection retained the hand path for it; the stages did not fix its strided layout (column tiles,
below, do).

The expanded benchmark includes twenty cases, including the preceding small
pooling and LayerNorm cases. All eight packed-output cases had identical q8
codes to the hand path, with scale/sum headers checked separately. Float outputs
were checked against both torch and the existing kernels using the unchanged
rtol/atol 0.002. The generated candidates are checked even when they lose.

The hand implementations are `kernel/triton/dsv4/compress.py:gated_pool`,
`kernel/triton/norm.py:rmsnorm`, `kernel/fla/layernorm_gated.py:rms_norm_gated`,
and `kernel/ggml.py:quantize_q8_1` (paths relative to `python/freetoken`).

## Column tiles: the four-row large-group case (follow-up)

The losing four-row ratio-128 pool had one output column per program: the reduction walks the 128 pooled rows, so adjacent lanes
loaded values a full row (512 values) apart. The row writer now tiles several contiguous output columns into one program when a
reduction walks strided rows and every stored value keeps that column axis (`_KernelWriter.write_rows`, `tile_axis`); the reductions
run over the last axis of a `[BLOCK_M, BLOCK_N, BLOCK_K]` tile. The tuner searches the column width with the row grouping and warp
count. The rule reads only strides and dependencies.

Same harness, same twenty cases, rerun 2026-11-14 (`fusion-column-tiles-results.json`); microseconds per call:

| Ratio 128 region | Rows | Hand | Generated before | Generated now | Speedup now | Column tile |
|---|---:|---:|---:|---:|---:|---:|
| pool | 1 | 20.73 | 12.59 | 4.04 | 5.13x | 32 |
| pool + norm | 1 | 23.19 | 13.58 | 6.86 | 3.38x | 16 |
| pool + norm + q8 | 1 | 26.22 | 13.90 | 6.90 | 3.80x | 16 |
| pool | 4 | 20.91 | 33.65 | 5.53 | 3.78x | 64 |
| pool + norm | 4 | 23.56 | 36.42 | 8.49 | 2.78x | 16 |
| pool + norm + q8 | 4 | 26.41 | 36.62 | 8.56 | 3.09x | 16 |

All twenty regions now select the generated kernels; the measured fallback to the library no longer triggers. Ratio-4 pooling and
LayerNorm are unchanged (one program already covered the small axis): 1.01-1.09x without q8, 1.8-2.6x with it. Float outputs pass
rtol/atol 2e-3 against torch and the hand kernels, and every q8 case has identical codes. The 173 GPU tests pass; the softmax-pool
test covers column tiles of 8 and 32 over a 99-wide axis (a partial tile), a partial row tile and masked and NaN scores.

## Validation and limits

The combined fusion/Qwen3 GPU suite passed **173 tests**. CPU validation passed
52 and skipped 121 GPU cases. New cases in the existing fusion test file guard
two silent failure modes: losing a shared fp16 boundary when splitting a pool
and norm, and misaddressing stored intermediates across three different
reduction axes. Both compare with torch, including partial two-row tiles for
three input rows, retained intermediate outputs and a masked pooling row.

This is a conservative feasibility partitioner, not a global schedule optimizer.
It does not search monolithic multi-axis tiles, choose between recomputation
and materialization by cost, or mix library and generated kernels within a
region. The fallback remains a whole-region choice. Stage-level library selection is a useful next experiment, not a measured fix.
State-ring updates remain outside the pure region. No end-to-end model speedup
or main-versus-branch serving A/B is claimed by these kernel measurements.

Reproduce in an environment with the GPU dependencies installed:

```bash
python -m pytest tests/fusion tests/models/qwen3 -q
python benchmarks/fusion_softmax.py --json /tmp/fusion-reduction-stages-results.json
```

Raw measurements, per-stage configurations, diagnostics and backend choices:
[fusion-reduction-stages-results.json](fusion-reduction-stages-results.json).
