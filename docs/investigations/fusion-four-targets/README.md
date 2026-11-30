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
- Whole-model serving validation for the guarded native/shared-expert path.
  Model wiring and automatic backend preparation/selection are implemented;
  see [backend preparation](../fusion-backend-preparation.md) and
  [native schedules](../native-shared-down.md).

The separate [performance-gap investigation](../fusion-performance-gap.md)
now includes two fixed-token Qwen3-0.6B norm-substitution comparisons, runtime
and row-scheduling improvements, and automatic packed-backend selection.
Those bounded results do not close the Flash-Next serving checks above.
