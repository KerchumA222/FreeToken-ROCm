# Optimizations set aside for not being bit-exact, re-measured

Several kernel variants in the Flash-Next notes were dropped, or left opt-in, because
their output was not bit-identical to the kernel they replaced. This pass re-measures
them at kernel level on the RX 6800 (gfx1030, torch 2.11 + ROCm 7.14) and classifies
every output difference with `freetoken.fusion.verify`: how many representable fp16
values apart the two results are.

Two trees are involved, and they do not share kernels:

- **flash-next (archived).** Most of these variants exist only there. The packaged
  tree was restored from `~/archive/host-trees-20261101.tar.gz` on the bench host into
  `~/verify/ft-pack` and run with `~/verify/env.sh`. Its GGUF extension needed the ROCm
  math-library headers the host lost in its OS upgrade; the Ubuntu `-dev` packages were
  downloaded and unpacked into `~/verify/inc` (nothing installed system-wide), and
  `LIBRARY_PATH` points at the SDK's `libamdhip64`.
- **unified (current).** The hand hyper-connection kernels and the generated kernels.

All timings are captured-graph replays, paired and interleaved. They are kernel times,
not tok/s.

## Results on the archived flash-next tree

| finding | notes said | measured now | differences |
|---|---|---|---|
| Grouped RMSNorm with Q8 output, fewer warps | 2 warps 1.07x / 1.12x at 512 / 1,024 rows | 1 warp 1.14x / 1.23x / 1.31x at 256 / 512 / 1,024 rows; 2 warps 1.06x / 1.19x / 1.25x. Slower below 32 rows | 104 of 5.2 M fp16 values at 512 rows, largest 0.0039 (one step at that magnitude); 47 Q8 bytes |
| Combine + norm fused, 2 warps at 512 rows | not swept | 1.157x over separate kernels, against 1.08x for the exact 4-warp flat variant | 27 Q8 bytes, at most one code |
| Fixed-point expert accumulation, 512 rows | 1.86x / 1.87x | 1.88x ordinary layout (0.642 to 0.342 ms), 1.83x transposed (0.529 to 0.289 ms) | 1,590 of 1.31 M, largest one fp16 step |
| Fixed-point accumulation, 128 rows | 1.23x, transposed 0.62x | 1.22x, transposed 0.65x | one fp16 step |
| IQ4_NL down GEMV, VDR=4 | 1.06x | 1.025x (36.3 to 35.4 us) | 5,164 of 7.68 M; 4,801 by one step. See below |
| IQ4_NL fused down-projection + reduce | slower | 0.98x / 0.82x / 0.75x at 1 / 4 / 32 tokens | bit-identical |
| Plain RMSNorm warp count, prefill | not promoted | within 2% at 512 to 8,192 rows | up to 0.0039 |
| Norm + Q8 by-block variants | exact | 1.39x / 1.34x at 1 / 4 rows against 1.28x for the row-fused kernel; loses from 32 rows | bit-identical |
| QSA sparse decode tile sweep | 2 warps +32% | not completed: the sweep hit a GPU memory fault in `_qsa_sparse_paged_gqa_splitk_kernel` after its first rows | first rows: 2.4e-4 between tiles |

The 128-thread/group-2 norm variant and the native-HIP launch probes were measured on
the RX 7900 XTX, which was not available.

**IQ4_NL VDR=4 differences.** 363 of the 5,164 differing outputs are more than one step
apart, up to 384 steps. Every one of them is an output smaller than 0.028 in rows whose
RMS is 10 to 104: a sum that cancels to under 0.3% of its row's scale, where
regrouping the fp32 partial sums moves the result by many of its own (tiny) steps. The
largest absolute difference anywhere is 0.25, one fp16 step at the largest outputs.
This is accumulation order, not a wrong lookup.

`bench_hc_silu` and `bench_hc_combine` disagree with themselves at 512 rows (the swept
tile is 1.34x and 1.13x faster unpaired, but the paired check of the dispatch that was
shipped measures 1.02x and 0.46x), so their large-batch dispatch claims should not be
relied on. Neither dispatch exists in the unified tree.

## The same question on the unified tree

The unified grouped norm has no Q8 output, and the large win above does not carry over
(`verify_hc_warps.py`, against the default four warps):

| kernel | rows | 1 warp | 2 warps | 8 warps |
|---|---:|---:|---:|---:|
| grouped norm | 256 | 1.00x | 0.99x | 1.11x |
| | 512 | 0.91x | 0.98x | 1.09x |
| | 1,024 | 0.95x | 0.99x | 1.05x |
| | 2,048 | 0.97x | 0.98x | 1.03x |
| combine + norm | 256 | 0.98x | 1.14x | 1.01x |
| | 512 | 1.05x | 1.07x | 1.05x |
| | 1,024 | 1.03x | 1.07x | 1.04x |
| | 2,048 | 1.01x | 0.97x | 1.01x |

Every difference is exactly one fp16 step, in 20 to 25 values per million. Against
fp64 arithmetic rounded once, each warp count is the correctly rounded one about half
the time (for example 62 against 66 at 512 rows): neither is "the right answer". The
combined residual is identical in every variant.

## Generated kernels at prefill row counts

`benchmarks/fusion_tune.py --no-save` over the same glue, tuned per row count
(`generated-prefill-rows.log`). The last column is new: the generated output against
the hand path on one input.

| case | 256 rows | 512 rows | 1,024 rows | against the hand path |
|---|---:|---:|---:|---|
| grouped norm | 1.02x | 0.98x | 0.99x | at most one step |
| combine + norm | 1.27x | 1.45x | 1.38x | residual identical; norm at most one step |
| RMSNorm + Q8 | 1.28x | 1.21x | 1.21x | at most one step, at most one code |
| gate mix | 1.16x | 1.34x | 1.01x | at most one step |
| SwiGLU + Q8 | 2.09x | 2.32x | 2.56x | at most one code |

At 1 to 32 rows these cases are between parity and 1.85x, as measured before.

## What this is worth

Kernel times are reliable enough to see these effects, but most are small against a
step. Rough per-step arithmetic, taking 48 layers:

- Fixed-point accumulation: about 0.3 ms a layer at 512 rows, about 14 ms per
  512-token prefill chunk. This is the only one near 1% of prefill, and it applies to
  the flash-next grouped-expert path, which the unified tree does not have.
- Grouped norm with Q8 (flash-next): 20 us a call at 1,024 rows, under 0.1% of a chunk.
- Generated combine + norm at prefill: 24 us a layer at 512 rows, about 1.1 ms a chunk.
- IQ4_NL VDR=4: 0.9 us a layer, about 0.04 ms of a 50 ms decode step.

## How this fits the compiler

- **Rounding check (done).** `freetoken/fusion/verify.py` gives the step histogram, the
  "which side rounded correctly" count against an fp64 reference, and an operand-step
  bound for outputs that cancel (rotary, or a sum of dot products). The tuning
  scoreboard prints it for every case, so "differs from the hand kernel" now comes
  with "by one step in N per million" instead of a changed greedy hash.
- **Warp and tile per row count (already covered).** This is what the tuner searches.
  The warp findings need no hand dispatch tables: a graph tuned at 256, 512 and 1,024
  rows gets its own launch configuration, and `tune.select` keeps the library where it
  measured faster. What is missing is call sites: the hyper-connection boundary uses
  generated kernels only up to 8 rows (`_GRAPH_MAX_ROWS`), and its prefill path still
  runs the hand combine + norm and gate mix. Wiring the glue-only graphs there, with
  saved entries at prefill rows, would pick up the 1.3 to 1.45x above.
- **Fixed-point accumulation (new IR op).** The IR scatters into state but does not
  accumulate. An order-independent accumulate (INT32 atomics, scaled, converted once)
  would be a lowering choice for a scatter-add, selected by the tuner like any other
  variant. It only pays where many groups write the same rows, which today is the
  flash-next grouped prefill path.
- **IQ4_NL blocks per lane (schedule knob).** The packed-weight loaders cover Q8_0,
  Q4_0/1 and Q5_0/1. IQ4_NL would be one more loader, and blocks per lane one more
  tuned parameter of the native backend. At 2.5% on gfx1030 it is the lowest priority.

## Prefill wiring (follow-up)

The hyper-connection boundary now runs generated glue past decode sizes: combine +
norm ahead of the down GEMM and the gate mix after the up GEMM
(`fusion.hc.combine_norm_kernel`, `gate_mix_kernel`). `tune.select` decides per row
count, so a generated kernel runs only where `tuned.json` holds a measurement near that
batch size that beat the hand kernel. `FT_HC_FUSE=norm` keeps the hand kernels.

The Q/K preparation kernel needed no model change, only tuning at prefill row counts,
but that exposed a mistake: the tuning case used 16 query heads and int64 positions,
while Flash-Next calls it with 24 heads and int32 positions. That is a different
kernel, so its entries were never looked up and decode had been running the default
launch configuration. The case now uses the model's shape, and the stale entries are
removed.

RX 6800, hand against generated (`prefill-glue-tuning.log`):

| rows | combine + norm | gate mix | Q/K prep |
|---:|---:|---:|---:|
| 16 | 1.02x | 1.00x | 3.49x |
| 64 | 1.04x | 0.97x (hand kept) | 3.26x |
| 128 | 1.10x | 1.27x | 2.69x |
| 256 | 1.59x | 1.16x | 2.32x |
| 512 | 1.46x | 1.32x | 2.75x |
| 1,024 | 1.40x | 1.01x | 2.96x |
| 2,048 | 1.41x (311 to 220 us) | 1.00x | 2.39x (197 to 82 us) |

Combine + norm leaves the residual identical and the norm at most one fp16 step apart.
Gate mix is at most one step apart. Q/K prep is at most one step apart outside the
rotary columns and up to 14 steps inside them, the cancellation effect measured in
`fusion-four-targets`.

Serving check (`prefill-serving.json`, `prefill_serve.py`): fresh servers in the order
hand, generated, generated, hand, with 3.9k and 10.6k-token prompts that cannot hit
the prefix cache. The trace shows all three kernels running at up to 2,048 rows. Time to first token
for the 10.6k prompt was 18.08 to 18.32 s with the hand kernels and 18.06 to 18.31 s
with the generated ones: no measurable change, as expected from savings of about
0.2 ms a layer on a 2,048-token chunk. Every arm answered the four ledger lookups
correctly and scored 20/20 on the QA set.

`tests/models/qwen4_exp/test_ple.py::test_track_snapshot_equals_a_prefill_stopped_at_the_boundary`
fails on the RX 6800 with and without this change (it also fails on the tree as of
the previous commits), so it is not caused by it and was not investigated here.
