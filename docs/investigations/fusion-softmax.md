# Stable softmax pooling, LayerNorm, and automatic row scheduling

Follow-up: [automatic reduction stages](fusion-reduction-stages.md) removes the
multi-axis compilation restriction described below by generating separate stages.

Measured 2026-11-14 on the RX 6800 with ROCm 7.14, PyTorch 2.11 and Triton 3.8.
These are captured-graph kernel comparisons on synthetic tensors. Flash-Next
remained resident; no new serving default was enabled.

## Areas found by code inspection

- `models/deepseek_v41/compressor.py` forms a softmax over compression rows,
  multiplies values by its weights, sums, rounds the pooled latent, and normalizes
  it. The decode baseline is `kernel/triton/dsv4/compress.py:gated_pool` followed
  by the existing RMSNorm. The DeepSeek configuration includes compression ratios
  4 and 128 and a 512-wide latent, so both layouts were measured.
- `models/gemma4/vision.py` and `models/muse_glimmer/vision.py` contain ordinary
  LayerNorms. The generated version is compared with the existing hand-written
  FLA LayerNorm kernel, using `rms_norm_gated(is_rms_norm=False, z=None)`.
  A packed-output variant is useful only when the actual next projection already
  accepts q8 activations; float projections should retain their float interface.
- The first generated large-group pooling schedule lost badly at batch four.
  Inspecting the generated program showed that every batch row was packed into
  one program. Making row grouping tunable is reusable across all row kernels.

## What the compiler now does

`trace.py` lowers static-axis `softmax` to max subtraction, exp, sum, and division.
The max subtraction remains present for stability on large negative scores.
It also lowers a one-dimensional trailing `F.layer_norm`, including weight,
bias and epsilon, to centered mean/variance and affine expressions. Existing
`parameters` declarations allow tracing an original `nn.LayerNorm` module.

`analyze.py` recognizes stable softmax, softmax-weighted reductions, and centered
variance from the live DAG. No model names are matched. The row generator fuses
the supported pure region and keeps intermediates in registers. Small compression
axes are unrolled over a column tile; large reduction axes use a complete
reduction tile per output column. Nested reductions now get their own static
coordinate context, rather than inheriting the outer sum's current coordinate.

`KernelConfig.block_m` controls the number of batch rows per program. The row
grid has a second dimension for row groups, and the tuner searches power-of-two
row tiles along with columns and warps. `None` preserves the prior behavior of
packing all rows together. Partial final groups are masked. The field applies to
row kernels; contractions retain their previous row scheduling.

Tuning records now support four configuration fields; existing three-field
records still load. The generated source changed, so previous source-keyed
tuning entries no longer match these row kernels and need retuning.

`tune.choose_with_fallback` is a generic offline comparison with a same-contract
library callable. It returns a callable selecting the generated implementation
when it is within 0.5% of the library time, otherwise the library implementation.
This is measured selection, not a shape-specific exception. Keep one choice per
graph shape, row count and GPU, and validate both candidates. It does not tune
while serving, persist a fallback callable, or automatically replace existing
model dispatch.

```python
graph = trace(torch_function, sizes=sizes, inputs=input_specs)
compiled = compile_graph(graph)
print(compiled.plan.describe())
choice = tune.choose_with_fallback(compiled, feeds, library_function)
outputs = choice(inputs)
```

Both callables take dictionaries of inputs and return the graph's named outputs.
For a packed sink, declare `graph.output_q8(...)` before compilation. The compiler
does not infer a native projection's packed-input contract from an opaque call.

## Generated versus hand-tuned

All times are microseconds per call. Captured graphs contain sixteen calls,
timing uses 100 replays and three trials, and the selected schedule is checked
against both torch and the hand implementation. Pooling uses fp32 values/scores
and rounds the latent to fp16; norms and packed outputs use fp16.

| Region | Ratio | Width | Rows | Hand | Generated | Speedup | Selected |
|---|---:|---:|---:|---:|---:|---:|---|
| softmax pool | 4 | 512 | 1 | 3.196 | 2.948 | 1.08x | generated |
| pool + RMSNorm | 4 | 512 | 1 | 5.885 | 3.053 | 1.93x | generated |
| pool + RMSNorm + q8 | 4 | 512 | 1 | 8.610 | 3.299 | 2.61x | generated |
| softmax pool | 4 | 512 | 4 | 3.206 | 2.950 | 1.09x | generated |
| pool + RMSNorm | 4 | 512 | 4 | 5.904 | 3.068 | 1.92x | generated |
| pool + RMSNorm + q8 | 4 | 512 | 4 | 8.631 | 3.308 | 2.61x | generated |
| softmax pool | 128 | 512 | 1 | 20.709 | 12.672 | 1.63x | generated |
| softmax pool | 128 | 512 | 4 | 21.007 | 33.686 | 0.62x | library |
| LayerNorm | - | 512 | 1 | 2.977 | 2.953 | 1.01x | generated |
| LayerNorm + q8 | - | 512 | 1 | 5.702 | 3.036 | 1.88x | generated |
| LayerNorm | - | 512 | 4 | 2.984 | 2.960 | 1.01x | generated |
| LayerNorm + q8 | - | 512 | 4 | 5.720 | 3.047 | 1.88x | generated |
| LayerNorm | - | 1024 | 1 | 2.984 | 2.958 | 1.01x | generated |
| LayerNorm + q8 | - | 1024 | 1 | 5.710 | 3.176 | 1.80x | generated |
| LayerNorm | - | 1024 | 4 | 2.996 | 2.964 | 1.01x | generated |
| LayerNorm + q8 | - | 1024 | 4 | 5.743 | 3.189 | 1.80x | generated |

Row tiling reduced four-row pool+norm+q8 from 4.832 to 3.308 us by choosing one
row per program. It reduced the losing large-group case from 44.769 to 33.686 us,
but that remains slower than the 21.007 us hand kernel. The generic selector
therefore retains the hand kernel. The large-group generated layout still has
strided row-axis loads; improving that layout is a future experiment, not a
measured fix in this change.

The main wins come from eliminating intermediate buffers and launches. The
small-group pool+norm chain goes from two kernels to one, the packed variant
from three to one, and LayerNorm+q8 from two to one. Standalone LayerNorm reaches
parity rather than demonstrating a meaningful improvement over the hand kernel.

## Numerical checks and limits

Tests cover negative scores around -1000, masked scores, non-power-of-two tails,
all-masked/NaN rows, small and large pooling groups, and partial row groups. The
maximum-reduction pre-pass before a contraction is also checked on negative data
so a zero-initialized or incorrectly padded maximum cannot silently pass.

A bf16 LayerNorm test initially disagreed with the native torch GPU result at two
elements when inputs had a large offset. Isolating LayerNorm and sigmoid showed
the difference was in the norm. At both points the generated value matched the
float64 oracle rounded to bf16; the native bf16 result rounded the other way:

| Element | Generated | Native GPU | Float64 oracle | Oracle rounded to bf16 |
|---|---:|---:|---:|---:|
| `(0, 89)` | -2.859375 | -2.875 | -2.8671620315 | -2.859375 |
| `(1, 38)` | 1.3984375 | 1.390625 | 1.3945875212 | 1.3984375 |

That boundary test now uses the float64 norm rounded at the original dtype
boundary, with the original tolerances unchanged. The benchmark still checks
ordinary fp16 cases against the native and hand-tuned paths. Float comparisons
use rtol/atol 0.002; q8 checks include codes and scale/sum headers. All six packed
benchmark cases had identical codes in this run.

The final combined fusion/Qwen3 regression run passed 169 GPU tests. Local CPU
validation passed 50 tests and skipped 119 GPU cases. These counts include the
existing HC, GDN, clamp and gate regions as well as the new patterns.

Fusion of the 128-row pool followed by a 512-wide norm still requires a more
general multi-axis reduction schedule. It is not included in the matrix. No
carry-ring operations, offload handshakes or state updates were fused across.
These kernel results do not establish an end-to-end model throughput change.

Raw evidence: `fusion-softmax-initial-results.json` preserves the first schedule,
including its regression; `fusion-softmax-results.json` contains the final
configurations, recognized opportunities and automatic backend choices.

```bash
python -m pytest tests/fusion tests/models/qwen3 -q
python benchmarks/fusion_softmax.py --json /tmp/fusion-softmax-results.json
```
