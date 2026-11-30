# More automatically generated fusion regions

Measured on 2026-11-14, RX 6800, ROCm 7.14, PyTorch 2.11, Triton 3.8. The
Flash-Next LAN server remained resident during these small kernel comparisons.
These are captured-graph microbenchmarks on synthetic tensors, not end-to-end
model throughput measurements.

## Manual inspection

1. `models/qwen3_5_moe/moe.py` and `models/qwen4_exp/moe.py` implement gated shared
   experts. The pure expression is a dot-product reduction, sigmoid, then a
   broadcast multiply/add. `kernel/triton/moe_shared_gate.py` already provides
   hand-tuned reduction and epilogue kernels, giving a useful performance baseline.
   However, routed experts may mutate the gate's input, so the real model computes
   the gate before routing and applies the epilogue afterward. A fusion across
   that mutation is illegal unless the model changes ownership/scheduling first.
2. `models/glm5_next/mlp.py` and `models/deepseek_v41/moe.py` use clamped SwiGLU.
   The compiler previously rejected clamp, although the remaining expression was
   ordinary supported glue. `kernel/triton/activation.py:swiglu_clamp_and_mul`
   provides the hand-tuned baseline. A q8-consuming projection creates a further
   opportunity to emit packed activations directly, eliminating the float buffer
   between the activation and its quantizer.
3. `models/deepseek_v41/compressor.py` pools projected values with softmax weights,
   then normalizes the pooled result. This is another attractive expression region,
   but stable softmax and its reduction layout are not yet supported. Carry-ring
   reads/writes must remain explicit boundaries. It was inspected, not implemented
   or benchmarked in this change.

The following iteration implements that pooling opportunity and LayerNorm, adds
automatic row tiling and a measured library fallback, and records its results in
[fusion-softmax.md](fusion-softmax.md).

## Generic compiler changes

- `fusion/analyze.py:opportunities` recognizes reductions with pure epilogues,
  scalar row reductions, scalar-bounded pointwise operations, and quantized output
  epilogues from the live tensor DAG. No model names or kernel-name sequences are
  matched. `compiled.plan.describe()` includes these diagnostics. Detection reports
  candidates; the existing partitioner still determines whether a region is legal.
- The tracer lowers `clamp`/`clip` and method `clamp_min`/`clamp_max` to generic
  minimum/maximum expressions, preserving the torch rounding boundary. Triton
  minimum/maximum explicitly propagate NaNs, as torch does.
- Row scheduling now accepts a scalar output from a reduction and keeps the
  selected reduction axis whole, including small dimensions. A gate and its pure
  broadcast epilogue become one row kernel. The reduction remains in registers.
- Bounded pointwise expressions automatically become a tiled kernel. If the caller
  declares a q8 output, the existing quantization epilogue writes blocks directly;
  there is no intermediate float activation allocation. The q8 consumer contract
  still needs to be declared with `Graph.output_q8`; native library calls are not
  automatically imported into FX.
- Tests exposed a previous code-generation bug for `gu.float().chunk(...)`:
  collecting grid dimensions from every intermediate introduced the unsplit input
  axis into the grid, making the slices read the wrong coordinates. Grid dimensions
  now come from each kernel's stored values; slice emitters reconstruct source
  offsets. This also preserves the dimensions of a split norm pre-pass's temporary
  stores. The new independent torch comparison failed on the GPU before this fix
  and passed afterward, without changing tolerances.

Use the same workflow for another pure function:

```python
graph = trace(function, sizes=sizes, inputs=specifications)
compiled = compile_graph(graph)
print(compiled.plan.describe())
configs, microseconds = tune.tune_variant(compiled, [inputs] * 16)
outputs = compiled(inputs, configs)
```

Pure functions must be chosen within effect boundaries. The compiler does not
currently import an entire model, prove an external kernel's alias contract, or
move computation across offload handshakes and mutable expert execution.

## Generated versus hand-tuned

fp16, microseconds per call. The hand implementations are the existing kernels,
not newly written baselines. Tile configurations are selected by the existing
offline tuner; each winner is checked against torch and the hand implementation.
Each timed captured graph contains sixteen calls; timing uses 100 replays and
three trials. Width 2560 is the Flash-Next hidden width; 4096 is a second test
width, not a claim about a specific GLM checkpoint.

| Region | Width | Rows | Hand us | Generated us | Speedup |
|---|---:|---:|---:|---:|---:|
| scalar gate | 2560 | 1 | 2.946 | 2.949 | 1.00x |
| scalar gate | 2560 | 4 | 2.947 | 3.040 | 0.97x |
| gate + broadcast epilogue | 2560 | 1 | 5.641 | 2.955 | 1.91x |
| gate + broadcast epilogue | 2560 | 4 | 5.646 | 3.286 | 1.72x |
| clamped SwiGLU | 2560 | 1 | 2.948 | 2.946 | 1.00x |
| clamped SwiGLU | 2560 | 4 | 2.948 | 2.948 | 1.00x |
| clamped SwiGLU + q8 | 2560 | 1 | 5.674 | 2.950 | 1.92x |
| clamped SwiGLU + q8 | 2560 | 4 | 5.731 | 3.032 | 1.89x |
| scalar gate | 4096 | 1 | 2.950 | 2.950 | 1.00x |
| scalar gate | 4096 | 4 | 2.949 | 3.070 | 0.96x |
| gate + broadcast epilogue | 4096 | 1 | 5.640 | 2.967 | 1.90x |
| gate + broadcast epilogue | 4096 | 4 | 5.647 | 3.546 | 1.59x |
| clamped SwiGLU | 4096 | 1 | 2.944 | 2.945 | 1.00x |
| clamped SwiGLU | 4096 | 4 | 2.948 | 2.948 | 1.00x |
| clamped SwiGLU + q8 | 4096 | 1 | 5.687 | 2.960 | 1.92x |
| clamped SwiGLU + q8 | 4096 | 4 | 5.825 | 3.124 | 1.86x |

The gains come from two launches becoming one and eliminating an intermediate
buffer. The individual hand-fused operations are already close to the launch
floor. The compiler reaches parity on those rather than outperforming them.

All sixteen comparisons passed their parity checks. Float comparisons used
rtol/atol 0.002; q8 comparisons checked codes within one step in fewer than 1% of
positions and scale/sum headers at rtol/atol 0.002. The full fusion suite
passed 137 GPU tests, including fp16/bf16 clamp saturation and NaNs, padded widths,
small/large scalar reductions, broadcast epilogues, existing HC and GDN cases.
The final combined fusion and Qwen3 regression run passed 149 GPU tests (CPU:
40 passed, 109 skipped). All four quantized comparison cases had identical int8
codes in the saved-config recheck; the largest fp16 header difference was 0.0625.
Raw measurements, selected configurations, and recognized opportunities are in
`fusion-opportunities-results.json`.

Reproduce with the current source on `PYTHONPATH` and the RX 6800 runtime active:

```bash
python -m pytest tests/fusion -q
python benchmarks/fusion_opportunities.py --json /tmp/fusion-opportunities-results.json
python benchmarks/fusion_opportunities.py --json /tmp/fusion-opportunities-results.json --verify-only
```

The next production integration to evaluate is clamped activation-to-q8 at a
compatible projection seam. The gate/epilogue result demonstrates a legal pure
region but does not justify crossing the live MoE mutation boundary. No new model
defaults or live serving integration were enabled by these measurements.
