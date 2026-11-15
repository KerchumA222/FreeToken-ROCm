# An order-independent scatter-add in the fusion compiler

`state.index_add(0, rows, x)` now traces to an accumulating scatter: every row of `x` is added to the row of the caller's buffer
its index names, and rows that share an index sum. This is the shape of a MoE output when the routes arrive in expert order (a
grouped expert GEMM), where one output row collects contributions from all over the input.

## Why not atomics on floats

That is what `torch.index_add_` does on the GPU. It is correct to within rounding, but the order the contributions land in is
not fixed, so two runs of the same input can differ in the last bit, and with a half-precision buffer every partial sum is
rounded. The generated kernel instead:

1. rounds each contribution to fixed point and adds it with integer atomics into a scratch accumulator laid out like the state
   (integer addition does not care about order);
2. adds the accumulator to the state once, in fp64, and rounds to the state's dtype (a second launch);
3. clears the accumulator (a third).

The contributions are not rounded to the state's dtype first: an fp32 product of fp16 inputs is summed as it is. The default is
32 fractional bits in an INT64 accumulator, which rounds contributions to multiples of 2**-32. This is a fixed-point approximation, not a general exact sum of arbitrary
fp32 inputs. Every scaled contribution and every partial sum must fit the signed accumulator; the INT64 default requires
absolute partial sums below 2**31 in real units. Nonfinite contributions are unsupported. `Graph.output_scatter(..., accumulate=bits)` (or `FT_FUSION_ACCUMULATE_BITS`) takes
8 to 40; up to 24 the accumulator is INT32, which is faster and bounds the sum at `2**(31 - bits)`.

## Measurements

RX 6800, `benchmarks/fusion_accumulate.py`: 10 routes per token, hidden 2560, routes in random order, captured-graph replay.
"Off" is the share of output elements that are not the correctly rounded fp64 sum.

| tokens | method | time | repeat runs identical | off |
|---:|---|---:|---|---:|
| 512 | torch `index_add_` on the fp16 buffer | 547 us | no | 62% |
| 512 | torch `index_add_` in fp32, rounded once | 434 us | no | 0.02% |
| 512 | generated, INT64, 32 bits (default) | 201 us | yes | 0 |
| 512 | generated, INT32, 24 bits (sums below 128) | 109 us | yes | 0.05% |
| 512 | generated, INT32, 18 bits (sums below 8192) | 109 us | yes | 2.1% |
| 2,048 | torch `index_add_` in fp32, rounded once | 2,979 us | no | 0.02% |
| 2,048 | generated, INT64, 32 bits (default) | 874 us | yes | 0 |
| 2,048 | generated, INT32, 24 bits | 468 us | yes | 0.04% |

For these measured inputs, the default is the only variant that is both exact and order independent, and it is 2.2 to 3.4 times faster than the accurate
torch version. The GPU result equals the torch reference evaluator bit for bit, for any permutation of the rows and any launch
configuration (`tests/fusion/test_fusion_coverage.py`).

## A backend hazard found on the way

The first finishing kernel also stored zeros back into the accumulator it had just loaded. On Triton 3.8 / gfx1030 that gave
wrong sums that varied from run to run whenever a thread held more than one element (BLOCK above 64 * num_warps); with one
element per thread, or without the zero store, it was exact. The integer accumulation itself was never wrong. The clear is now
its own launch. Loading a buffer and storing the *same* computed value back (the compiler's verified in-place outputs) did not
show the problem, but a kernel that loads a buffer and then writes something else into it should be treated with suspicion on
this backend.

## Where it applies

Nothing in the unified tree needs it today: decode sums routes per token with a plain reduction, and the two `index_add_` loops
in the DeepSeek and CPU draft heads add one expert at a time with distinct rows, which is already deterministic. It is there for
a grouped-by-expert prefill path, which is where the flash-next branch measured the same idea at 1.9 times a float scatter.
