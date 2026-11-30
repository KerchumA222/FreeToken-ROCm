# Quantized matrix-vector products in Flash-Next: where the headroom is

Qwen3.8 Flash-Next Coder "IQ1_M" (a mixed-format file), RX 6800, MTP draft depth 3, so a verify step runs four rows.
Kernel times are captured-graph replays over twelve copies of the weights, so they stream from memory as in a decode step.

## What a step spends on them

From a profiled decode step (`~/fn-prof/hcG2.json` on the bench host, 45 ms of GPU kernels per step):

| kernel | format | calls | ms per step |
|---|---|---:|---:|
| dense GEMV, 4 rows | Q6_K | 102 | 6.67 |
| expert GEMV | IQ2_S gate/up | 20 | 2.77 |
| expert GEMV | IQ4_NL down | 40 | 2.69 |
| expert GEMV | IQ3_XXS gate/up | 17 | 2.21 |
| dense GEMV, 1 row (the draft chain's LM head, 521 MB) | Q6_K | 1.7 | 1.80 |
| expert GEMV | IQ3_S gate/up | 10 | 1.46 |
| dense GEMV, 4 rows | Q5_K | 31 | 1.17 |
| dense GEMV, 4 rows | Q4_K | 40 | 0.84 |
| dense GEMV, 4 rows | IQ4_XS | 38 | 0.64 |
| separate activation quantize launches | | 325 | 0.63 |

The dense projections are Q6_K for most layers (`attn_qkv` 21.5 MB, `ssm_out` and `attn_gate` 12.9 MB), not a 1-bit format.

## The kernels are at the memory limit

`gemv_roofline.py`: ggml's vector kernel, packed bytes divided by time. A plain device copy on this card moves 431 GB/s.

| shape | format | 1 row | 2 rows | 4 rows | 8 rows |
|---|---|---:|---:|---:|---:|
| 2560 to 10240 | Q6_K | 53.7 us (400 GB/s) | 54.4 | 66.9 (1.24x) | 114.5 |
| | Q5_K | 45.6 | 47.0 | 64.1 (1.41x) | 109.7 |
| | Q4_K | 39.0 | 41.2 | 60.5 (1.55x) | 106.3 |
| | IQ4_XS | 37.6 | 37.7 | 45.0 (1.20x) | 69.1 |
| | IQ4_NL | 38.5 | 38.6 | 45.0 (1.17x) | 80.4 |
| | Q8_0 | 65.2 | 65.2 | 66.2 (1.01x) | 104.9 |
| 6144 to 2560 | Q6_K | 36.9 | 37.7 | 48.3 (1.31x) | 80.8 |
| | IQ4_XS | 11.5 | 12.2 | 18.8 (1.64x) | 33.9 |

At one and two rows every format runs at 350 to 430 GB/s: the kernel is waiting on memory and no code change makes it faster.
At four rows the K-quant formats cost 1.2 to 1.55 times as much. That extra is the only compute headroom, and it bounds the
possible gain at about 1.9 ms of a 66 ms step if a four-row call could be made to cost what a one-row call does.

## Three attempts at that headroom

**Decode each weight once, in floating point** (`q6k_proto.py`, first version): one generated-style kernel that unpacks a weight
and applies it to every row's float activation. 0.55 to 0.90 times ggml's speed at every row count. It is about 25 times more
accurate (relative error 2e-4 against 5e-3, because ggml quantizes the activation to 8 bits), which is worth knowing but does not
pay for the time.

**Decode each weight word once, in integers** (`q6k_proto.py` as committed): ggml's own arithmetic (q8_1 activations, `sdot4`),
with the unpack hoisted out of the row loop. It matches ggml at one and two rows (0.97 to 1.01x, 99.9% of outputs bit-identical)
and is no faster at four (0.87 to 1.03x on the large shapes, 1.10 to 1.14x on the 1.3 MB shared-expert shape). So the four-row
cost is not repeated unpacking: it is the per-row loads and dot products, which are real work. ggml's kernel is already as good as
a hoisted one.

**Fold the activation quantize into its producer** (`hc_xq_bench.py`): the compiler can now write q8_1 blocks from a GEMV
kernel's epilogue, so the hyper-connection boundary could hand its block input to the next quantized GEMV already quantized and
save that launch. The blocks are bit-identical to the library quantizer. But a kernel that writes them needs an output tile of
whole 32-value blocks, and the boundary's up GEMV is fastest with tiles of 4:

| rows | boundary + quantize launch | boundary writing the blocks | |
|---:|---:|---:|---|
| 1 | 43.2 us | 42.0 us | 1.2 us saved |
| 2 | 43.6 us | 52.5 us | 8.9 us lost |
| 4 | 45.9 us | 59.3 us | 13.5 us lost |

With depth-3 drafts a verify step is four rows, so this is a loss where it matters. The compiler support stays (tested, off): it
is the right tool for a producer whose natural tile is already 32 or more.

## The MTP prologue fallback at three and four draft tokens

At depth 3 the head sees four tokens once per step. Its projection then has 16 rows (four streams per token), past the eight
rows ggml's vector kernel takes, so the generated prologue (which writes q8_1 blocks) cannot feed it and the library path runs:
about 15 us of norms and concat, then one 76 us matrix kernel. Options measured:

- A generated prologue with float output for the matrix kernel was 100 to 220 us against 10 to 11 us for the library (the
  schedule is wrong for that shape). Not kept.
- Splitting the 16 rows into vector-kernel calls would cost more than the one matrix kernel (two eight-row calls of about 58 us
  each for a 13.9 MB Q8_0 weight).

The fallback therefore costs at most the 10 us the prologue would have saved, once per 66 ms step. It does not bite.

## What would move it

The step is bandwidth-bound on packed weight bytes, so the levers are bytes, not kernels:

- **Format of the dense projections.** At four rows IQ4_XS costs 45 us where Q6_K costs 67 us for the same matrix. Moving the
  102 Q6_K dense calls to IQ4_XS would save about 2.2 ms a step (3%), at a quality cost that would need the usual QA and
  tool-call checks. This is a quantization-recipe choice, not a compiler change.
- **The draft chain's LM head.** Each draft step reads all 521 MB of the Q6_K output matrix to pick one token: 1.8 ms a step.
  A smaller draft-only head (a lower-bit copy, or a vocabulary shortlist) attacks that directly; a wrong draft only costs
  acceptance, not correctness.
- **Expert bytes.** Already the target of route skip and the residency work.
**Correction (same day).** Tok/s is the wrong comparison for these arms. Requantizing changes the greedy text, and a later
test showed draft acceptance moves by about 0.03 from a rounding-level change alone (`fusion-performance-gap.md`), which is the
size of the drop here. On time per verify step the arms read: baseline 52.4 and 51.6 ms, Q6_K to IQ4_NL 50.0 ms, Q6_K and Q5_K
to IQ4_NL 50.8 ms. So the step is 2 to 4% shorter, and whether acceptance really falls is not established by these runs. The
fidelity drop stands. The points below were written before that and overstate the acceptance cost.

