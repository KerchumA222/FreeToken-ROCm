# Four-target implementation and validation

This report separates implemented capabilities from what was validated on the
RX 6800. The RX 7900 XTX was not tested (ROCm under WSL was broken at the time),
and no end-to-end speedup is claimed. Subsequent RX 7900 XTX validation is
recorded in [7900-validation.md](7900-validation.md).

## Reusable model wiring

- Shared-expert and dense MLP activation plus q8 output use `fusion.glue`.
- Flash-Next Q/K preparation supports interleaved gates and partial NeoX rotary.
- DeepSeek compressor pool plus norm remains opt-in with `FT_DSV41_FUSE_POOL=1`.
- `FT_DSV41_GENERATED_NORM=1`, together with the existing norm-cast/packed-output
  flags, enables generated norm outputs while retaining the downstream `_ft_q8`
  contract. It supports fp32 inputs and fp16 or bf16 norm weights.
- `FT_GLUE_REGIONS=act,mtp,qk` selects individual regions for controlled
  isolation. `FT_GLUE_FUSE=0` retains the library paths.

The first Flash-Next A/B (`serving-initial.json`) ran off/on/on/off with fixed
greedy prompts and restored the original server afterward. Outputs repeated
within each mode but differed between modes. This has not been accepted as
model parity; a second experiment isolates the three regions. The first run
predates the MTP affine-order correction described below.

## Packed GEMV compilation

`Graph.with_packed_weights` specializes the weight metadata of a graph traced
from ordinary torch `F.linear`, retaining its rounding boundaries. It rejects
weights used as ordinary elementwise tensors. Q8_0, Q4_0, Q4_1, Q5_0 and Q5_1
storage have generated loaders; tests use gguf's independent dequantizer for
the low-bit formats in fp16 and bf16, including padded output tiles.

`fusion.hip.compile_hip` is an experimental native HIP backend for one packed
contraction with supported pointwise prologue and epilogue expressions. It
imports the selected vendored ggml dequantizer and block declarations into its
generated source. Decoded pairs are outside the token-row loop, allowing reuse
across up to four verify rows. It preserves explicit casts, uses the current
stream and allocates a distinct output. It currently requires contiguous
inputs and does not lower reductions, gathers or multi-contraction graphs.

Compilation is explicit before capture. Source, vendored code and architecture
participate in the build identity. SDK header discovery and runtime link flags
support the installed ROCm Python SDK without requiring BLAS/Thrust headers
for the dequantizer-only device translation unit. Native candidates can join
the existing offline variant selector; no native schedule is enabled by default.

`benchmarks/fusion_packed.py` compares default native and Triton schedules with
a short library sequence. All generated candidates are checked against the
graph reference. The ggml arm quantizes activations, while generated arms keep
floating activations, so timing alone does not establish model quality parity.

## MTP scheduling

The slow MTP prototype incorrectly put the virtual concatenation width into the
launch grid. Its packed writer already emits those pieces at fixed offsets;
the redundant axis caused thousands of programs to write the same blocks.
Grid inference and free-axis handling now exclude that virtual coordinate.
An existing test asserts one writer per stream and checks the packed output.

The corrected microbenchmark passed 288 fusion/Qwen3/MTP tests and measured
4.56/4.66 us for one/four rows versus 13.09/14.80 us for the library sequence.
These are kernel measurements, not a draft-chain throughput result. MTP still
requires tuning data before selection. Its grouped plus-one affine expression
now follows the hand kernel's `t + t * w` order rather than `t * (1 + w)`.

## Coverage and search cost

Earlier committed work provides GELU/tanh/sqrt/abs/log, top-k/argmax, scatter,
alias checks and prefill row tiling. This pass adds explicit benchmark dtype
selection and preserves dtype boundaries instead of hardcoded fp16 casts.
The MTP and Flash-QK benchmark fixtures still require float16.

`FT_FUSION_TUNE_LANE_BUDGET` (default 128) bounds candidate tile elements per
lane during offline search. It prevents spending minutes compiling very large
tiles; it is a tunable search policy, not a legality rule for explicit launch
configurations. Invalid/infinite measurements are not persisted.

## Tuning identity

The first live audit (`trace-before-canonical.jsonl`) showed the MTP region
requested but never used. GGUF stores the norm epsilon as a float32 value while
the tuning benchmark used the Python literal `1e-6`; the arithmetic is the same
but the graph keys differed, so the tuned entry was never found and the earlier
"MTP matches the baseline hashes" isolation result was the library path. The IR
now canonicalizes float32 constants, with a test. After retuning
(`ft-four-canonical.log`, 337 passed and 1 skipped) the live server selects the
generated MTP kernel at one and two tokens (`trace-after-canonical.jsonl`).
At three and four tokens `eh_proj` has 12 and 16 rows, where ggml does not run
its vector kernel and cannot take pre-quantized input, so the library path is
kept. Prefill-sized calls also keep the library path.

`tuned.json` carries the four new gfx1030 entries (MTP prologue and Flash-Next
Q/K preparation, one and four rows, with library times).

## Serving results (Flash-Next IQ1_M, RX 6800)

Three fixed greedy prompts of 128 tokens each, plus 20 QA and 8 forced
tool-call probes. Every arm restored the original server afterwards.

| run | arm | tok/s per prompt | QA | tools |
|---|---|---|---|---|
| `serving-quality-first.json` | off | 55.3, 57.6, 55.5 | 20/20 | 8/8 |
| | on | 56.4, 50.9, 53.9 | 20/20 | 8/8 |
| | on | 56.3, 51.1, 54.9 | 20/20 | 8/8 |
| | off | 55.4, 57.2, 55.3 | 20/20 | 8/8 |
| `serving-live-audit.json` (MTP in use) | off | 55.5, 57.1, 55.8 | 20/20 | 8/8 |
| | on | 56.0, 51.0, 53.5 | 20/20 | 8/8 |
| `serving-isolation.json` | qk only | 58.4, 67.5, 55.3 | not run | not run |
| | act only | 61.8, 63.2, 57.9 | not run | not run |

Outputs repeat exactly within a mode and differ between modes, so the arms
generate different text and their speculative acceptance differs. The tok/s
columns are therefore not a like-for-like speed comparison, in either
direction. MTP drafts are verified by the target, so the MTP region cannot
change the text; its use left the on-arm hashes unchanged.

## Why greedy text differs

It is rounding, not a wiring or arithmetic bug. Three checks establish that.

**Both paths on the live activations** (`serving-shadow.json`, made with
`ft-four-shadow.patch` and `ft-four-shadow.py`). The server ran the generated
and library paths side by side on the same inputs, continued with the library
result, and counted differences on the GPU. Its text matched the off arm
exactly. Over the three prompts:

| compared | elements | differing | largest difference |
|---|---:|---:|---|
| activation q8_1 bytes | 38.3 M | 303 | one code |
| down GEMV output, generated blocks | 85.1 M | 212,921 | 0.016 (values up to 39.8) |
| down GEMV output, library blocks through the same entry | 85.1 M | 0 | 0 |
| q after norm and rotary | 55.7 M | 2,103 | 0.031 (values up to 93) |
| k after norm and rotary | 4.6 M | 164 | 0.008 (values up to 93) |

The pre-quantized GEMV entry is exact, so the wiring is not the cause. All of
the GEMV output difference comes from the few differing input codes: one code
changes every output that reads it.

**Size of each difference** (`ft-four-steps.py`, random inputs at the live
shapes). Over 30.7 M activation values, 904 differ, every one by exactly one
fp16 step. Against fp64 arithmetic rounded once, the generated result is the
correctly rounded one in 351 cases and the library's in 553, never neither:
the library evaluates the sigmoid through `exp2`, the generated kernel through
`exp`, and they land on opposite sides of a rounding boundary. The q8_1 blocks
then differ by at most one code.

**The Q/K tail** (`ft-four-rope.py`). Over 55.3 M values, 1,882 differ; 81 of
those by more than one fp16 step (up to 52 steps in the earlier run). All 81
are in the rotary columns, where `x * cos + rot * sin` can cancel to a small
result, so one step in an operand is many steps of the result. Every
difference is within one rounding step of each operand (worst case 0.89 of
that bound). Outside the rotary columns no difference exceeds one step.

Earlier small-sample checks reported the activation path as bit-identical;
the rate is about 8 per million bytes, below what a few thousand elements show.

An IQ1_M model decoding greedily amplifies such differences into different
wording within a few dozen tokens. The QA and tool probes pass in every arm.
`FT_GLUE_FUSE=0`, or dropping a region from `FT_GLUE_REGIONS`, restores the
library arithmetic exactly.

## Not done

- RX 7900 XTX model-level serving validation and tuning. Compiler and draft-head
  correctness validation now passes; see [7900-validation.md](7900-validation.md).
- A like-for-like end-to-end speed measurement (fixed text, e.g. teacher-forced
  or sampled over many prompts).
- The DeepSeek generated-norm and compressor paths were checked on a tiny
  reference model only (`ft-deepseek-generated.log`), not in serving.
- Whole-model serving validation for the guarded native/shared-expert path.
  Model wiring and automatic backend preparation/selection are implemented;
  see [backend preparation](../fusion-backend-preparation.md) and
  [native schedules](../native-shared-down.md).

The separate [performance-gap investigation](../fusion-performance-gap.md)
now includes two fixed-token Qwen3-0.6B norm-substitution comparisons, runtime
and row-scheduling improvements, and automatic packed-backend selection.
Those bounded results do not close the Flash-Next serving checks above.
