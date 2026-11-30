# Guarded native HIP shared-expert integration

The source-table measurements select native at one, two and three fp16 rows,
with fallback at four. New [automatic backend decisions](fusion-backend-preparation.md)
supersede that table when available and may retain additional fallback rows.
Multi-row native calls use a separate HIP activation pass followed by the
projection. The feature remains opt-in.

`_SharedExpert.forward` in `models/qwen3_5_moe/moe.py` now tries
`fusion.glue.native_shared_down` before the existing generated q8 activation
or library path. Its dense subclass inherits the same optional hook.

Enable with `FT_NATIVE_SHARED_DOWN=1`. `FT_GLUE_FUSE=0` and disabling the `act`
region also disable it. It accepts only ROCm, contiguous fp16/bf16 gate/up
inputs, one to four rows, TP=1, and one bias-free, unscaled IQ4_NL segment.
The native compiler supports SiLU, multiplication, the activation dtype cast,
and packed projection; slice lowering reads both halves without copies.

The first uncaptured warmup call prepares the native kernel. An unprepared
call during capture falls back. Selection requires an exact architecture,
graph/dtype and row-count entry with finite generated and library times,
and at least a 5% recorded win. No nearest-row extrapolation is used.
Tuning does not run in serving. The default flag is off.

## Measurement

`benchmarks/fusion_packed.py --shared-down` benchmarks a real GGUF linear
through the same dispatcher against its existing generated activation/q8 path
(or library activation if the generated path declines). It rotates eight
weight/activation copies and times captured graphs. Native keeps floating
activations where ggml uses q8_1, so both use the same weights and inputs but
have different rounding contracts. Each native output is checked against its
graph reference and the existing implementation before timing.

RX 7900 XTX, actual `blk.0.ffn_down_shexp.weight` from the Flash-Next Coder
IQ1_M checkpoint, N=2560, K=640, float16:

| rows | native us | existing us | native selected |
|---:|---:|---:|---|
| 1 | 20.12 | 17.28 | no |
| 4 | 37.16 | 15.93 | no |

Raw results: `native-shared-down-7900.json`. The initial 256-thread schedule loses on
this real shape. The subgroup schedule below supersedes it. Small-N synthetic wins did
not transfer. This is region timing, not serving throughput. No native
serving quality claim is made, because the real measured entries decline it.

Reproduction with an extracted packed weight payload (`w`, `n`, `k`, `tensor`):

```bash
HSA_ENABLE_DXG_DETECTION=1 PYTHONPATH=python FT_NATIVE_SHARED_DOWN=1 FT_FUSION_TUNED=/tmp/native-tuned.json python benchmarks/fusion_packed.py --shared-down --weights /path/to/weight.pt --rows 1 4 --json results.json
```

Without `--weights`, `--n 2560 --k 640` uses synthetic IQ4_NL weights.
The benchmark writes tuning records to `FT_FUSION_TUNED`; these measured
losses are deliberately not installed into the repository tuning table.

## Validation

The regression in `tests/fusion/test_fusion_glue.py` uses a real GGUF linear
and checks that missing library times, missing row counts, bias and an off
flag retain fallback. With a qualifying record it checks the native result
against the graph reference and verifies capture/replay. Its artificial
timings test selection logic only; they are not performance evidence.

RX 7900 XTX: full fusion plus Qwen4 MTP regression, **328 passed**.

RX 6800: native shared-dispatch/capture regression also passed (1 selected test).


## Useful subgroup schedule

The default native schedule now assigns a 32-lane subgroup to each output
column and four columns to a block. Reduction uses subgroup shuffles instead
of a 256-thread shared-memory tree with repeated block barriers. Row counts
1 through 4 are separate compile-time template specializations, so row loops
can unroll and sums remain in registers. Decoded weights still serve all rows.
The compiler rejects subgroup widths that exceed the hardware wave size.

Three independent captured-graph measurements on the XTX, same real matrix
and eight rotating copies, microseconds per region call:

| run | rows | native | existing | selected |
|---|---:|---:|---:|---|
| 1 | 1 | 15.10 | 17.47 | native |
| 2 | 1 | 16.62 | 18.32 | native |
| 3 | 1 | 15.61 | 19.03 | native |
| 1 | 4 | 29.05 | 17.19 | fallback |
| 2 | 4 | 28.51 | 16.38 | fallback |
| 3 | 4 | 28.41 | 16.93 | fallback |

The two-row measurement also retained fallback (18.95 versus 16.18 us).
Raw measurements are in `native-shared-wave-7900.json`. Exact gfx1100
records for this fp16 graph at rows 1, 2 and 4 are installed in `tuned.json`,
using medians across available repeats. Other dtypes, architectures and row
counts require their own measurements. The global opt-in flag stays off.
These synthetic activation / actual weight region results support a useful
single-row candidate, not a model-level throughput or quality claim.

RX 6800 correctness/capture coverage: five native IQ4/shared tests passed,
including padded column groups and bf16. Performance was not measured there.

With the subgroup schedule, the full XTX fusion/MTP regression again passed
**328 tests**. The installed repository records were exercised with the actual
weight tensor: one row selected native, four rows declined it, and native
capture/replay was bit-identical to its eager result.


## Extension to more row counts

The retained multi-row schedule computes the rounded activation once over the
whole grid in a native HIP preparation kernel, then projects it in a second
native HIP kernel. This replaces repeated activation work per output column.
The one-row specialization still inlines its prologue in the projection and
uses one launch. Two rows use one output column per subgroup; three/four use
two. Decoded weights serve all token rows within that subgroup. Accumulation
uses two explicit float32 FMAs per decoded pair. The IQ4_NL codebook uses
constant integer byte packs instead of indexed table loads.

This deliberately trades a launch for reuse. It has the same contraction-input
dtype boundary as the compiler graph, with numerical reference checks before
timing. It retains floating activations, while the existing ggml path rounds
them through q8_1; serving quality and throughput have not been established.

Measurements use actual Flash-Next weights and eight rotating copies as above.
The benchmark now alternates native/existing timing order over five pairs per
row count. Three independent runs are saved in
`native-shared-multi-7900.json`. Exploratory variants and rejected layouts are
saved separately in `native-shared-multi-exploration.json`.

For selection, the installed record is the least favorable native/existing
ratio among the three run medians. This avoids promoting four rows from a
pooled median that barely clears the threshold. The 5% margin is unchanged.

| rows | native us | existing us | installed selection |
|---:|---:|---:|---|
| 1 | 15.52 | 17.56 | native |
| 2 | 13.80 | 14.97 | native |
| 3 | 14.82 | 15.74 | native |
| 4 | 15.82 | 16.57 | fallback |

The exact gfx1100/fp16 records supersede the earlier single-row schedule.
No bf16 or RX 6800 performance entries are installed without measurements.

Larger output tiles, 16-lane subgroups, block-local activation staging and
row tiling were explored. None produced a stronger multi-row result here.
The block-local staging and row-tiling code were removed; explicit schedule
knobs retain the smaller bounded column/subgroup search space for other shapes.

Regression coverage now exercises all four row templates in fp16 and bf16,
with padded columns, capture/replay, and changed inputs between replays to
check scratch refresh. RX 6800: **12 selected tests passed**.

Final validation of the multi-row schedule: **335 XTX tests passed** across
the full fusion and Qwen4 MTP suites. Installed records were checked with
the actual matrix: native at rows 1/2/3, fallback at 4, and captured results
matched fresh eager native results after changing inputs between replays.
The all-row fp16/bf16/capture regression is included in those tests.
