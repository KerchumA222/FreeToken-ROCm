# Qwen3-0.6B bring-up through the fusion front end

Measured 2026-11-14 on RX 6800 16 GiB, Linux KVM guest, ROCm 7.14.60850,
PyTorch 2.11.0+rocm7.14.1, Triton 3.8.0, Transformers 5.18.0, Python 3.12.14.

Checkpoint: `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`.
This is a new architecture for the fusion compiler integration. FreeToken already
supported loading and serving Qwen3; no new loader or attention implementation
was needed. The checkpoint fits entirely on this GPU.

## Implementation

`FT_QWEN3_FUSE=1` selects generated decoder/final RMSNorm boundaries and SwiGLU
activations in `python/freetoken/models/qwen3/fusion.py`. The existing library
handles embedding, dense projections, q/k normalization, rotary embedding,
attention, KV storage, and the output head. No custom GPU kernel or manually
constructed IR graph was added for Qwen3.

The norm graph traces the installed Transformers `Qwen3RMSNorm.forward` directly.
The tracer's `parameters` declarations turn the module's direct weight attributes
into runtime inputs. A small subclass adds the decoder's residual boundary and
exposes the rounded residual as a second output. SwiGLU uses the reference
`silu(gate) * up` expression; tracing inserts the rounding after SiLU before
multiplication. Both norm and activation preserve the reference's dtype semantics.

The generated path applies to 1-4 rows, fp16/bf16, with unit inner stride. Other
shapes use the existing library kernels. Unsupported tracing/compilation also
keeps the library implementation. The flag defaults to off: this experiment
establishes correctness and performance proximity on one GPU, not a default
change for every architecture and batch size.

## Correctness evidence

- The final fusion and Qwen3 suite passed 137 tests on the RX 6800. CPU-only
  validation passed 34 and skipped 103 GPU cases.
- Real decoder and query norm checkpoint weights passed reference/GPU comparisons
  for fp16/bf16 and 1/4/16 rows. The residual boundary and rounded SiLU expression
  have independent torch comparisons in `tests/models/qwen3/test_fusion.py`.
- `qwen3_fusion_logits.py` built a real FreeToken engine, captured decode graphs,
  and compared last-token logits with Transformers using the same token history.
  Four prompts each covered prefill plus 16 cached decode positions. Baseline and
  generated each matched all 68 reference next-token choices. The largest per-step
  vocabulary RMS error was 0.01429 baseline and 0.01488 generated. They are not
  bitwise logit matches; attention, linear kernels, and reduction order also differ.
- A separate full Transformers model with replaced norms matched the original
  model's greedy 32-token continuations on four prompts. Replaying 16 reference
  decode tokens per prompt also preserved every top-1 choice.
- Serving A/B used three chat prompts (arithmetic, factual QA, Python), two repeats
  per arm, and baseline/generated/generated/baseline order. All 12 generated
  64-token responses had matching baseline hashes. `ignore_eos=True` forces the
  measurement length, so text after an EOS is benchmark continuation, not a claim
  about normal chat stopping behavior.

These are bounded numerical and generation checks, not a broad language-quality
benchmark or a guarantee that every future greedy continuation is identical.

## Performance evidence

Serving used fp16, ordinary decode without speculation, Triton attention, graph
batch size 1, memory ratio 0.4, max sequence length 2048, and max prefill length
512. Each arm warmed all prompts before measuring. The GPU was exclusive during
the A/B; Flash-Next was restored afterward.

| Arm | Implementation | Mean decode tok/s |
|---|---|---:|
| A1 | existing kernels | 88.737 |
| G1 | generated glue | 88.807 |
| G2 | generated glue | 88.451 |
| A2 | existing kernels | 88.187 |

Pooled means: 88.462 baseline and 88.629 generated (+0.19%). This demonstrates
performance parity for these requests; it does not establish a throughput win.
The complete single-command workflow was then run successfully from scratch.
Its independent A/G/G/A repeat measured 88.415 baseline and 88.372 generated
tok/s (-0.05%), again with matching output hashes and all numerical gates passing.
The repeat's raw records and passing `summary.json` are under
`qwen3-fusion-results/reproduced/`; its full console log is `reproduced-run.txt`.
Warm TTFT was 23.56 vs 24.08 ms, with repeated prefixes, so this is not a cold
prefill benchmark. Prefill batches above four rows retain the baseline kernels.

Captured-graph region timings, fp16, microseconds per call, after offline tile
search with `bench_qwen3_fusion.py`:

| Region | Rows | Hand kernel | Generated |
|---|---:|---:|---:|
| RMSNorm, width 1024 | 1 | 2.950 | 2.949 |
| RMSNorm, width 1024 | 4 | 2.949 | 2.952 |
| residual + RMSNorm | 1 | 2.949 | 2.948 |
| residual + RMSNorm | 4 | 2.949 | 2.990 |
| SwiGLU, width 3072 | 1 | 2.948 | 2.950 |
| SwiGLU, width 3072 | 4 | 2.952 | 2.953 |

All selected decode regions meet the within-10% proximity target. The norm's
16-row path misses it, which is why that shape remains on the library path.
The serving integration uses fixed conservative configurations; the standalone
region benchmark searches configurations and records its choices in the JSON
artifact. It does not modify the production tuning table.

## Reproduce

Use the RX 6800 runtime (`source ~/ft-env.sh` on the test host), with the current
source tree first on `PYTHONPATH`. Set `QWEN3_CHECKPOINT` to the pinned snapshot
directory. The scripts require exclusive GPU availability for reliable timings.

The single-command workflow runs tests, region tuning, reference/engine checks,
the serving A/B, and the numerical/performance gates, then writes `summary.json`:

```bash
python benchmarks/qwen3_fusion_bringup.py "$QWEN3_CHECKPOINT" --output /tmp/qwen3-bringup
```

Use `--audit-only --output docs/investigations/qwen3-fusion-results` to recheck
the preserved evidence without GPU jobs. Individual stages can also be run directly:

```bash
python -m pytest tests/fusion tests/models/qwen3 -q
python benchmarks/bench_qwen3_fusion.py "$QWEN3_CHECKPOINT" --json /tmp/qwen3-regions.json
FT_QWEN3_FUSE=0 python benchmarks/qwen3_fusion_logits.py "$QWEN3_CHECKPOINT" --json /tmp/qwen3-logits-base.json
FT_QWEN3_FUSE=1 python benchmarks/qwen3_fusion_logits.py "$QWEN3_CHECKPOINT" --json /tmp/qwen3-logits-generated.json
python benchmarks/qwen3_fusion_model.py "$QWEN3_CHECKPOINT" --json /tmp/qwen3-reference-model.json
python benchmarks/qwen3_fusion_serve.py "$QWEN3_CHECKPOINT" --json /tmp/qwen3-serving.json
```

To serve directly:

```bash
FT_QWEN3_FUSE=1 python -m freetoken.cli serve --model "$QWEN3_CHECKPOINT" \
  --dtype float16 --attention-backend triton --memory-ratio 0.4 \
  --max-running-requests 1 --max-seq-len-override 2048 --cuda-graph-max-bs 1
```

Raw evidence is in `qwen3-fusion-results/`: `qwen3-regions-final.json`,
`qwen3-engine-logits-0.json`, `qwen3-engine-logits-1.json`,
`qwen3-full-model-v2.json`, and `qwen3-serving-v2.json`.

## What transfers to the next model

1. Identify pure glue regions in the model's original torch code; keep library
   attention, state updates, quantized operators, and large linears at the boundary.
2. Trace the original module with explicit input and parameter axes, or a short
   tensor function when the reference expresses its glue inline.
3. Check the traced graph against the original code before comparing generated
   GPU output. A graph's own evaluator alone cannot validate a mistranscription.
4. Run the existing offline tile search, measure against the hand kernel, and set
   a shape guard around the validated range. Keep a library fallback.
5. Validate real engine logits on fixed histories, then interleave warmed serving
   arms and compare output hashes and throughput.

This bring-up required tracing/adapter code and tests, plus generic support for
declared module parameters and chunked activations. It required no model-specific
Triton or HIP kernel. Whole-model automatic import and automatic partitioning
around unsupported operations remain future compiler capabilities.
