# Fixed-point grouped MoE accumulation

Experimental, disabled by default. `FT_MOE_INT_ACCUM=1` replaces only the grouped
GGUF prefill expert-output accumulation with INT32 atomics. Expert GEMMs, router
selection, activation functions, KV storage, and the decode vector path are unchanged.
`FT_MOE_INT_SCALE_BITS=14` is the default; powers 14 through 24 are accepted.
This does not quantize expert outputs to INT8 or INT4.

## Algorithm and bounds

Each contribution is computed as FP32 `fp16_expert_output * routing_weight`, rounded
to nearest even after multiplication by `2^scale_bits`, and atomically added to one
INT32 accumulator shared by all expert groups. Only after all groups finish is the
sum converted to FP32, divided by the scale, and cast to the model's FP16 dtype.
Integer accumulation is independent of addition order when contributions match and
the accepted sum cannot overflow. Upstream operations need their own determinism.

For scale `2^14`, finite FP16 expert outputs have absolute value at most 65504.
Nonnegative routing weights with sum <= 1.5 give an absolute contribution sum
<= 98256, comfortably below the accumulator's approximately 131072 real-valued
range. The 1.5 check is a safety bound, not a change to the router's normalization.
At most 1024 routes are supported, leaving room for rounding and FP32 multiplication
error. Flash-next IQ3's GGUF metadata specifies 10 routes per token.

Finer scales require an additional bound on every weighted contribution:
`abs(contribution) <= 2^30 / (total_routes * scale)`. The total routes come from the
original top-k tensor, not the number of experts in the current group. Consequently
every partial sum of accepted rounded contributions stays below the INT32 limit,
even under cancellation. Scale `2^20` permits magnitudes up to 102.4 with 10 routes.
The finer-scale path rejects outliers; it does not automatically rescale or clip them.

Both paths check active expert outputs for nonfinite values and routing weights for
invalid signs, nonfinite values, and excessive sums. Zero-weight padding does not
read or contribute its expert outputs. A device flag is checked on the host once per
grouped MoE call; invalid results raise an error rather than silently wrapping or
masking NaN/Inf. This synchronization is included in performance measurements.
The grouped path already excludes CUDA graph capture.

The quantization rounding error before final conversion is at most
`total_routes / (2 * scale)` relative to the FP32 weighted contributions. For 10 routes
this is approximately 0.000305 at `2^14`, or 0.00000477 at `2^20`. This excludes the
FP32 multiply, INT32-to-FP32 conversion, and final FP16 cast. Cancellation can make
relative error large, and downstream nonlinear selection can amplify small errors.

## Reproduction

GPU tests cover both down-projection layouts, tail tiles, multiple expert groups,
reversed expert visitation order, ties-to-even, FP16 extremes, zero-weight padding,
nonfinite values, and finer-scale outlier rejection:

```bash
PYTHONPATH=python uv run pytest tests/moe/test_grouped_down_flip.py -q
PYTHONPATH=python uv run python benchmarks/bench_moe_fixed_scatter.py \
  --tokens 512 --hidden 2048 --experts 10 --scale-bits 14
PYTHONPATH=python uv run python benchmarks/bench_moe_fixed_scatter.py \
  --tokens 512 --hidden 2048 --experts 10 --scale-bits 20
```

The frozen-input benchmark compares the current floating path with integer scatter
alone and with full checked integer accumulation. It is not an end-to-end benchmark.

Full-model experiments use the remote RX 6800 (gfx1030), Torch 2.11 / ROCm 7.1,
and the IQ3_XXS checkpoint at
`/home/ajkerchum/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf`.
The same saved 32,752-token code prompt and reversed 8k warm-up are replayed through
fresh servers at port 8135, with 128k capacity, 8192-token chunks, offload experts,
auto-sized GPU expert cache, host cache 2048, disk PLE, radix cache, and graph batch 1.
The runner uses the same serving command documented in the QSA investigation,
substituting the KV format and opt-in flags as specified per experiment.

The finer-scale TurboQuant serving command, with diagnostic instrumentation:

```bash
PYTHONPATH=/tmp/freetoken-turboquant-test/python FREETOKEN_DISK_TIER_GRAPH=1 \
FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0 FT_QSA_GEMM=1 \
FT_QSA_TURBOQUANT_GEMM=1 FT_LOGPROB_DUMP= FT_MOE_INT_ACCUM=1 \
FT_MOE_INT_SCALE_BITS=20 MOE_KL_MODE=integer MOE_KL_UID=1 \
MOE_KL_LABEL=/tmp/moe-kl-integer-tq-int20-a \
/home/ajkerchum/.venvs/ft/bin/python /tmp/moe_kl_probe_cli.py serve \
  --model /home/ajkerchum/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf \
  --host 127.0.0.1 --port 8135 --moe-backend offload --moe-cache-auto \
  --moe-host-cache-size 2048 --ple-backend disk --max-running-requests 1 \
  --cuda-graph-max-bs 1 --memory-ratio 0.96 --max-seq-len-override 131072 \
  --kv-reserve-tokens 131072 --cache-type radix --kv-cache-dtype turboquant_4bit_nc
```

Temporary remote launchers `/tmp/run_moe_kl_probe.py` and `/tmp/moe_kl_probe_cli.py`
capture full-vocabulary logits and SHA-256 fingerprints of MoE inputs, expert IDs,
routing weights and outputs. `/tmp/analyze_moe_kl_probe.py` computes KL using FP64
log-softmax without truncation. Timing-only runs set `MOE_KL_TRACE=0` to remove layer
fingerprinting, while retaining the final logit capture.

## Initial scale-14 results

With FP16 KV, sparse attention and zero expert bias, two fresh integer runs produce
bit-identical full logits (KL 0 in both directions), and all 192 MoE calls match on
every recorded field. Hash-instrumented prompt times are 92.61 and 96.24 seconds;
these are not production speed measurements.

Relative to the previously captured fixed-order FP32 run on identical inputs and
settings, integer run A has KL 0.09734649 (integer || fixed-order) and 0.05796763 in
reverse. Both select end-of-turn. This drift is substantially larger than the earlier
atomic-versus-fixed-order comparison of about 0.003; determinism does not demonstrate
better model quality. This motivates the finer-scale experiment.

Artifacts: `/tmp/moe-kl-integer-int14-{a,b}.{log,trace.jsonl,logits.pt}` and the prior
`/tmp/moe-kl-stable-a.*` reference on the test host.

With TurboQuant KV, QSA GEMM enabled and decode bias 0.8, the scale-14 pair does not
match: KL is 1.71105851 and 1.23371473 in reverse, with max logit difference 3.515625.
The first differing MoE call is call 3, at the first 8192-token chunk. Its input and
routing weights already differ; calls 0 through 2 match completely. Across 192 calls,
177 inputs/weights/outputs and 176 expert-ID tensors differ. This localizes an
additional upstream source of variation but does not establish its root cause or
implicate a particular attention kernel. It also shows why the integer sum's
determinism must not be presented as an end-to-end guarantee.

The floating TurboQuant baseline takes 106.30 seconds, and the hash-instrumented
integer pair takes 103.91 and 100.75 seconds. These are diagnostic timings, not a
production speed comparison. Integer versus floating run A has KL 0.31015275
(reverse 0.34754371); the nondeterministic upstream path prevents treating that
single comparison as an isolated measure of integer rounding error.

Artifacts: `/tmp/moe-kl-{atomic,integer}-tq-int14-a.*` and
`/tmp/moe-kl-integer-tq-int14-b.*`.

## RX 6800 scatter throughput probe

The full checked integer path was benchmarked against the FP32 scatter with hidden size
2560, scale `2^24`, and synthetic groups of ten experts. At 512 rows, the checked integer
path took 0.346 ms vs 0.644 ms for the ordinary layout (1.86x), and 0.284 ms vs 0.531 ms
for the transposed layout (1.87x). These timings include accumulator initialization,
weight validation, scatter, host-side error checking, and final conversion. At 128 rows,
the ordinary layout was 1.23x faster, but the transposed path regressed to 0.62x; do not
apply the integer path indiscriminately to small groups.

At 512 rows the integer output differed from the FP16 floating output at 1,593/1,310,720
elements (ordinary) and 1,611/1,310,720 (transposed); max absolute deltas were one FP16
step, 0.000488281, and relative L2 error against a double-precision weighted reference
was 0.0002075. This is a synthetic scatter result, not evidence of model-level quality or
end-to-end prefill speed. The benchmark's ten experts all contribute to every row, unlike
the model's 512-expert top-k routing distribution.

A fixed-scatter tile sweep did not improve on its existing 64x64/4-warp transposed tile
at 512 rows. Reusing the ordinary gfx1030 transposed-scatter geometry (32x256/8 there)
was slower, so no launch-geometry dispatch change was kept. Reproduce the output-difference
and tile sweep with:

```bash
PYTHONPATH=python uv run python benchmarks/bench_moe_fixed_scatter.py \
  --tokens 512 --hidden 2560 --experts 10 --scale-bits 24 --sweep-transposed-tiles
```

The fixed-point path remains opt-in. The scale-20 TurboQuant run showed that upstream
attention nondeterminism can dominate a single-arm logit comparison.

## Scale-24 32k serving A/B

Two fresh-server pairs used the 32,752-token prompt, IQ3_XXS Flash-Next, TurboQuant 4-bit
KV with QSA GEMM, generation bias 0.8, and `max_tokens=1`. With per-layer hash tracing
enabled, FP32 scatter took 103.60 s and integer scale 24 took 94.55 s. This apparent 8.7%
prefill gain did not reproduce with tracing disabled: the control took 81.74 s and integer
scale 24 took 83.59 s. Treat the traced result as instrumentation-sensitive noise, not a
serving win.

The untraced full-logit comparison had KL 1.048 / 0.726, max logit delta 3.188, and different
top tokens (271 vs end-of-turn 248046). In the traced pair the top tokens matched, but the
first MoE call already differed at its output with identical input, expert IDs and routing
weights. These results do not isolate the rounding path from the TurboQuant run-to-run
variation, and they do not demonstrate capability parity. Keep integer accumulation
experimental and opt-in; the isolated large-scatter timing is not sufficient reason to
enable it automatically.
