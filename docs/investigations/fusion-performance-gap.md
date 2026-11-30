# Generated-kernel performance gap

The work targets three independently measured sources of overhead: graph
dispatch on the CPU, insufficient row parallelism in reductions, and repeated
activation/codebook work in packed projections. These are compiler/runtime
changes; model arithmetic and quantization formats are preserved.

## Changes

- `fusion/compile.py` computes buffer sizes, required inputs, allocation
  specifications and accumulating-scatter metadata when constructing the
  compiled graph. Calls still validate shapes/strides and caller-provided
  output aliases. A bounded cache stores grids, launch wrappers and options
  by exact row count and configuration values. It retains neither tensors
  nor streams; changed inputs, row strides and mutable configurations remain
  live arguments.
- Untuned whole-row reductions assign independent rows to separate blocks.
  Explicit tuned row tiles still override this default. Tiled pointwise
  kernels retain their existing row-packing policy. The default-schedule
  policy enters the compiled key, invalidating older measurements that left
  the row tile implicit even when GPU source is unchanged.
- IQ4-NL Triton decoding packs the exact 16 signed codebook bytes into four
  integer constants. Three selections plus a byte shift/sign extension replace
  the 15-comparison lookup. It uses the same codebook and scale arithmetic.
- `split_prologue=True` materializes the rounded contraction activation once
  before projection. Pointwise prologues use tiled row kernels; statistics
  over K use a whole-row kernel. `PreparedRegion` discovers this additional
  Triton candidate for packed projections with prologues. Offline validation
  and measurement decide whether the extra launch is worthwhile.
- Automatic offline timing batches approximately 64 region calls per graph,
  rotating the supplied feeds. This amortizes WSL graph-submission overhead.
  Both candidate and fallback use the same batch. `time_us` and `tune_variant`
  retain a default batch of one for existing callers; stateful callers are
  not silently repeated. The manifest records the number of captured calls.

## Measurement contract

RX 7900 XTX, gfx1100, Torch 2.11.0+rocm7.2, Triton 3.7.1, WSL.
The generated norm source is identical before/after; its dispatch and default
row scheduling change. The norm dispatch benchmark checks the graph reference,
alternates arm order over five pairs, and measures eager calls separately
from captured graphs containing 64 calls and eight rotating input copies.
It uses real Qwen3-0.6B norm weights in fp16/bf16 at 1/4/16 rows.

`qwen3_fusion_model.py` compares the same four prompts and 32 fixed reference
tokens per prompt. One warmup and two timed trials per prompt exclude prefill,
JIT, token allocation and argmax. Hand, generated-before and generated arms
repeat to expose drift. The optional baseline compiler is extracted from
`5125d09`; its norm runtime and generated norm source match the pre-change
runtime. Both generated adapters prepare their graph/configuration up front.

The previous four-flat-row adapter guard declined Q/K norms with eight or
16 heads and ran the multi-kernel Torch reference there. The new comparison
allows 16 flat rows, including those decode norms. This coverage change is
reported separately from the runtime change. The benchmark does not broaden
the production model's guards or claim whole-model fusion: attention, dense
projections and other operations remain shared library implementations.

Packed experiments use `blk.0.ffn_down_shexp.weight`, IQ4-NL, N=2560/K=640,
from the Flash-Next Coder IQ1_M checkpoint, eight rotating copies, fp16.
Each old/new/split/native candidate is independently checked against the graph
reference after tuning. Alternating paired graph timing contains 64 calls.
The existing ggml path additionally rounds activations through q8_1; native
and Triton preserve the floating activation boundary in the traced graph.
These measurements do not establish Flash-Next serving quality or throughput.

## Results

Two independent fixed-token model runs, median ms/token. Before/now each pool
16 measured samples; hand pools 24 samples from its three interleaved arms.

| run | generated before | generated now | hand | now vs before | now vs hand |
|---|---:|---:|---:|---:|---:|
| 1 | 15.027 | 13.512 | 13.646 | -10.1% | -1.0% |
| 2 | 15.423 | 13.993 | 14.082 | -9.3% | -0.6% |

The generated path reached hand-tuned parity in this bounded comparison;
sub-percent differences are not a demonstrated win over hand. All arms in
both runs matched all 128 reference greedy tokens, and all 64 checked
teacher-forced decode positions retained top-1 agreement.

The isolated norm comparison uses identical old/new generated GPU source.
For the 1024-wide fp16 norm, eager calls changed from 18.13 to 14.26 us at
one row, versus 15.88 us for hand. At 16 rows, captured calls changed from
5.89 to 2.96 us, versus 2.83 us for hand. Some bf16 captured norm cases remain
slower; rounding boundaries were preserved rather than relaxed for speed.

Packed region comparison, median of five alternating pairs, us/call:

| rows | old Triton | packed lookup | packed lookup + split prologue | generated HIP | existing ggml |
|---:|---:|---:|---:|---:|---:|
| 1 | 14.65 | 12.15 | 12.15 | 9.35 | 11.51 |
| 2 | 20.92 | 18.07 | 12.96 | 7.55 | 8.71 |
| 3 | 22.66 | 21.02 | 14.56 | 8.79 | 9.51 |
| 4 | 22.86 | 21.06 | 15.04 | 9.11 | 10.13 |

The split Triton path closes part of its gap, but HIP remains the better
generated backend here. HIP GPU source was unchanged during this work.
Earlier native timings used eight calls per graph; their absolute numbers
must not be compared with these 64-call timings as a kernel speedup.

Automatic selection with the final compiler identity independently validated
all four candidates and measured three runs of five alternating pairs per
row count. The least favorable run for each selected candidate was:

| rows | generated HIP us | existing us | selected recipe |
|---:|---:|---:|---|
| 1 | 9.268 | 11.374 | inline |
| 2 | 7.576 | 8.796 | split activation |
| 3 | 8.911 | 9.620 | split activation |
| 4 | 9.218 | 10.800 | split activation |

All four selections clear the unchanged 5% margin in each run. A fresh
process loaded identical choices, compiled only the two selected recipes,
and matched the actual model helper's dispatch/output without timing.
These records use the final cache identity, including the default-schedule
policy version; older source-table/manifest choices are not substituted.

Validation: the final full fusion/Qwen4-MTP regression passed **339 tests**
on the RX 7900 XTX. The low-bit/cache/stride/alias subset passed **26 tests**
on the RX 6800. Existing tests were extended to vary live row strides and
mutable configuration values, and check split-prologue arithmetic against
independently decoded weights in fp16/bf16, including negative scales.

Artifacts: `fusion-performance-model-7900-run1.json`,
`fusion-performance-model-7900-run2.json`,
`fusion-performance-dispatch-7900.json`,
`fusion-performance-packed-7900-run1.json`, and
`fusion-performance-summary-7900.json`. The summary records compiler hashes;
`fusion-performance-7900.html` plots these results. Automatic decisions and
reload checks are in `fusion-performance-auto-7900.json` and
`fusion-performance-reload-7900.json`.

The Triton packed path still trails native HIP/ggml at multiple rows. More
aggressive contraction row tiling is a future experiment, not an implemented
or measured improvement here. The result establishes near-hand-tuned decode
for this small model's norm substitution and useful generated HIP regions;
whole-model Flash-Next serving performance and quality remain unmeasured.

## Reproduction

```bash
git show 5125d09:python/freetoken/fusion/compile.py > /tmp/before-compile.py
export HSA_ENABLE_DXG_DETECTION=1
export PYTHONPATH=python
python benchmarks/bench_qwen3_fusion.py /path/to/Qwen3-0.6B --dispatch --baseline-compiler /tmp/before-compile.py --json norm-dispatch.json
python benchmarks/qwen3_fusion_model.py /path/to/Qwen3-0.6B --baseline-compiler /tmp/before-compile.py --json model.json
FT_NATIVE_SHARED_DOWN=1 python benchmarks/fusion_packed.py --shared-down --auto-select --weights /path/to/weight.pt --rows 1 2 3 4 --json selected.json
FT_NATIVE_SHARED_DOWN=1 python benchmarks/fusion_packed.py --shared-down --auto-select --prepare-only --weights /path/to/weight.pt --rows 1 2 3 4 --json reloaded.json
```

For a codebook-only A/B, the packed benchmark's `--baseline-compiler` accepts
the compiler snapshot before the lookup change; that mode independently tunes
old Triton, new Triton, split Triton and native HIP, then measures the existing
implementation under the same capture batch. It does not install tuning-table
entries or make a serving selection.

The saved `fusion-performance-before-codebook.patch` reconstructs the packed
comparison's older compiler snapshot from the baseline compiler above:

```bash
cp /tmp/before-compile.py /tmp/before-codebook.py
patch /tmp/before-codebook.py < docs/investigations/fusion-performance-before-codebook.patch
FT_NATIVE_SHARED_DOWN=1 python benchmarks/fusion_packed.py --shared-down --baseline-compiler /tmp/before-codebook.py --weights /path/to/weight.pt --rows 1 2 3 4 --json packed-comparison.json
```

## Review on the RX 6800 (2026-11-15)

The changes above were measured on the RX 7900 XTX. Checked against the RX 6800, where the Flash-Next server runs:

**Tuning was orphaned, now fixed.** Putting the default row schedule into a kernel's identity changed the key of every graph
with a whole-row kernel. On gfx1030 that left the Q/K preparation kernel (12 row counts), the MTP prologue and the prefill
combine + norm kernel without a matching entry, so they would have gone back to default tiles or to the library path while
still looking enabled. A compiled graph now also carries the key it had before (`legacy_key`), and `tune.tuned_rows` accepts
an entry recorded under it when the entry names its row tile explicitly: only an implicit tile meant the old default. All three
kernels resolve to their existing entries again.

**Untuned kernels now say so.** `tune` logs one warning per kernel and outcome when a generated kernel has no measurement for
the GPU ("default tiles run" or "the library path runs"), and keeps the list in `tune.untuned`. This is the third time a
changed identity silently disabled or untuned a kernel (a float32 epsilon, a head count, now a schedule policy). On the live
model it immediately listed the hyper-connection boundary graphs, the GDN tail and the activation kernel as running untuned,
and the MTP head's packed Q8_0 boundaries as falling back for lack of any entry.

**Those kernels are now tuned at 1 to 4 rows** (`tuned.json`): boundary 39.6 to 50.5 us against 51 to 70 us for the hand
sequence, GDN tail 3.2 to 3.6 us against 9.6 to 10.4, MTP prologue 4.5 to 4.6 against 13 to 17. At four rows the boundary
differs from the hand path by more than one fp16 step in a few elements; those are results under 9% of the largest term of the
four-stream mean, and no difference exceeds one fp16 step of that term (cancellation, as with rotary).

**A tiled q8 kernel writes its own padding.** The activation kernel at the model's width (640 values, padded to 1,024) only
tied the hand path, 5.9 us against 5.9, because its padded output was zero filled in a launch of its own. Its programs now
walk the padded length and write those blocks: 3.2 us (1.85x), bit-identical codes.

**Tok/s is not a like-for-like metric when an arm changes arithmetic.** `fusion-performance-tuning-ab-rx6800.json`, same code,
old against new tuning table, each twice:

| arm | greedy tok/s | drafts accepted | tokens per step | ms per step |
|---|---:|---:|---:|---:|
| old table | 57.5, 57.8 | 0.644 | 2.93 | 51.0, 50.7 |
| new table | 55.2, 55.2 | 0.611 | 2.82 | 51.1, 51.1 |

The new table looks 4% slower and is not: a step takes the same time. Different tiles round differently, the greedy text
diverges, and draft acceptance on that text happens to be lower. Acceptance moved by 0.03 here from rounding alone, which is
the size of every acceptance "effect" seen in earlier arms that changed the model's arithmetic. `benchmarks/mtp_draft_serve.py`
now reports milliseconds per verify step; arms that change numerics should be compared on that. So the tuned boundary kernels
are faster in isolation and make no measurable difference to a 51 ms step, where they are about 5 ms in total.

Validation: 606 tests pass on the RX 6800 with these changes (fusion, speculative, requantization and Qwen4 model suites).
