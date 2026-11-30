# Split-K contractions in the fusion compiler

RX 6800 (gfx1030). Motivated by DeepSeek V4.1's mHC boundary (`fusion-deepseek/`), whose gate GEMV is 24 outputs over 20,480
inputs: a contraction the generated GEMV can only tile along its 24 outputs.

## What it is

`Graph.with_split_k(S)` rewrites every contraction over at least 2,048 elements into `S` partial sums along a new axis `ksplit`, and
their sum. The partitioner then makes two kernels of it: the contraction kernel, whose programs are output tiles times splits, each
looping over its own whole-`BLOCK_K` slice of K and writing one partial; and a row kernel after it that adds the partials in a fixed
order (deterministic, no atomics) and runs everything the epilogue held. `compile_graph(..., split_k=S)` and
`CompiledGraph.split(S)` build it from the same graph and options.

The tuner treats it as a variant. `tune.tune` times each variant plain and split 4, 8 and 16 ways (`FT_FUSION_SPLIT_K`, `0` to
skip) and records the fastest of that family under the plain variant's key with `"split_k"`; `tune.best`, `select` and
`select_measured` return the split derivative for such an entry. A model's code does not change: it asks for its variants as before
and gets split-K where it was measured faster on that GPU and row count.

A side effect: the finish kernel holds the whole output row, so an epilogue may now reduce over a GEMV's own output axis (a softmax
or max over the outputs), which the plain GEMV cannot compile.

## Where it pays

`benchmarks/fusion_splitk.py`, one fp16 GEMV, eight cold weight copies, both sides tuned:

| N x K | 1 row: plain | 1 row: split | 4 rows: plain | 4 rows: split |
|---|---:|---:|---:|---:|
| 8 x 8,192 | 3.9 us | (plain) | 5.6 us | (plain) |
| 24 x 20,480 | 6.8 us | (plain) | 12.7 us | 9.2 us, 16 splits, 1.37x |
| 64 x 16,384 | 7.0 us | (plain) | 13.5 us | 10.4 us, 16 splits, 1.29x |
| 128 x 8,192 | 6.2 us | (plain) | 10.1 us | (plain) |
| 256 x 16,384 | 11.0 us | (plain) | 27.5 us | 18.2 us, 16 splits, 1.51x |
| 1,024 x 4,096 | 10.1 us | (plain) | 17.3 us | (plain) |
| 4,096 x 4,096 | 75.2 us | (plain) | 76.5 us | (plain) |

At one row the plain GEMV already streams at the memory limit and the extra launch only costs. At four rows (an MTP depth-3
verify) a deep contraction wins 1.3 to 1.5x: the plain kernel's per-program tile of 4 rows x K is what holds it back, not the
output count. (Above 512 GB/s at one row is the 128 MB Infinity Cache holding the eight copies.)

On whole models:

- **Flash-Next**, tuned at 4 rows: the top-level mixer (`hc_top`, 50 to 45 us), the MTP head's mixer (`hc_head`, 50 to 45 us) and
  the MoE-tail top mixer (`hc_tail_top`, 51 to 46 us) pick split-K 4 by themselves; the layer boundaries (with the inject slice)
  stay plain. Outputs equal the plain kernels' to rounding (0 to 36 values in 10,240, at most 10 steps, the same as the two plain
  schedules differ from each other).
- **DeepSeek**, 1 row: the boundary is 15.6 us plain and 16.8 us at best split. The generated boundary loses to the hand kernels
  (20.7 against 19.4 us) on its third kernel, the gate math (5.1 us), which the hand stage 2+3 does in the same launch.

Serving check (Flash-Next, `benchmarks/mtp_draft_serve.py`, fresh servers): 50.8 and 51.0 ms a step on the previous table,
50.7 with the split entries; QA 20/20 and the same acceptance in all three. The split kernels run where they were chosen (once a
verify step for the top-level mixer, the MTP head's mixer), a few microseconds a step: this checks the runtime path, not a gain.

## The gate math in the finish kernel

With split-K, the whole DeepSeek boundary (gates included) compiles as one graph: row kernel, partials, and a finish kernel that
adds them and runs the softmax and 20 Sinkhorn steps on windows of the 24 logits. Two fixes made that possible:

- the finish kernel's program axis is an axis of what it writes when the contraction's own axis is not (gate outputs are `[4]`,
  `[4]` and `[16]`, read from the partials at their offsets);
- a reduction over a small axis is unrolled whatever an enclosing expression bound that axis to, unless it is the program's own
  lanes (it used to refuse any bound axis).

It was correct (gates within 2e-7 of the hand kernels, norm bit-identical) and slow at first, 60 us: every lane recomputes the whole Sinkhorn
chain through window re-indexing instead of sharing it, where the separate gates graph, working on a real `[4, 4]`, takes 5 us. Sharing
work across a program's lanes (compute once, broadcast) is the code-generation feature that would make it pay.

## Fixed on the way

The slice shortcut kept in the DeepSeek pass ("the source axis is already the right index for windows of the blocked axis") also
applied in row kernels, which have a blocked axis too; there it read whole vectors where a window element was meant. It now applies
only to the windows the GEMV epilogue binds. Flash-Next's kernel keys are unchanged by this and by everything above.

## Tests

`tests/fusion/test_fusion_splitk.py`: the rewrite against the reference, the kernel layout, shallow contractions refused, a reduction
over the outputs needing the finish kernel, a recorded split entry selecting the derivative, split against plain on the GPU (2 to 16
splits, f32 and packed Q8_0 weights, 1 and 3 rows, tiles that leave some splits empty) and on both models' boundaries.

**Follow-up:** with an `unflatten` op (the comb window read as a `[4, 4]`), the finish kernel tiling its largest store's innermost
axis, and deterministic axis choice, the single graph is 18.9 us against 19.4 us for the hand kernels (`levers-round-2.md`, item 6).
