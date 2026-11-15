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


## A cheaper head for drafts (2026-11-15)

A draft only has to guess the target's next token, and the target's LM head is the most expensive kernel of a draft step:
1,053 us to read 521 MB of Q6_K and pick one token, about three times per step at depth 3. `speculative/draft_head.py` gives
drafts their own head, selected by `FT_MTP_DRAFT_HEAD`. Verification still uses the target's head, so only acceptance can
change, never the output distribution. Everything is off by default.

### What a draft head costs (RX 6800, one row)

| head | size | time |
|---|---:|---:|
| target, Q6_K, full vocabulary | 521 MB | 1,053 us |
| requantized Q4_0 | 358 MB | 724 us |
| requantized Q2_0 (symmetric) | 179 MB | 436 us |
| shortlist of 65,536 tokens, Q6_K rows | 138 MB | 163 us |
| shortlist of 32,768 | 69 MB | 80 us |
| shortlist of 16,384 | 34 MB | 46 us |

A shortlist is a row gather of the packed matrix, so it needs no requantization and its logits are exact for the tokens it
keeps. Past about 138 MB the time jumps (131,072 rows: 562 us), so the useful sizes are below that.

### How often a cheaper head drafts the same token

Shadow runs: the server drafts with the target's head while candidates run beside it on the same hidden states
(`FT_MTP_DRAFT_SHADOW`), about 7,000 drafts over 16 generations and the QA set.

| head | same draft as the target's head |
|---|---:|
| Q4_0 | 95.8% |
| Q2_0 | 82.6% |
| first 32,768 token ids | 93.5% |
| first 65,536 token ids | 97.4% |
| 4,096 fixed + 4,096 learned | 93.4% |
| 16,384 fixed + 4,096 learned | 96.6% |
| 32,768 fixed + 8,192 learned | 98.4% |
| 32,768 fixed + 32,768 learned | 99.3% |
| 65,536 fixed + 16,384 learned | 99.6% |
| 98,304 fixed + 8,192 learned | 99.8% |

Three things came out of this:

- **Token id order is as good a starting shortlist as a corpus ranking.** A ranking built from 40 MB of code and docs
  (`benchmarks/mtp_draft_rank.py`) covered 93.4% at 32,768 tokens; the first 32,768 ids covered 92.4% to 93.5%. BPE ids are
  roughly frequency ordered, so no ranking file is needed (`FT_MTP_DRAFT_RANK` still accepts one).
- **The misses are topic words** (`debounce`, `market`, `Vec`): rare in general, frequent in this conversation. So the
  shortlist learns: `top<N>+<D>` keeps N fixed tokens and D slots refilled, oldest first, with every token the draft head is
  fed, which is every prompt token and every generated one. One single-program kernel does the update per call.
- **A miss cannot be predicted from the shortlist's own confidence.** Falling back to the full head on the least confident
  10% of drafts would catch only about 40% of the misses (by lead over the runner-up or by the best logit), so there is no
  cheap two-stage scheme; a larger shortlist is the way to raise agreement.

### Serving results

`benchmarks/mtp_draft_serve.py`: a fresh server per arm, 16 prompts of 200 tokens greedy and again at temperature 0.7, then
20 QA checks; MTP depth 3. Tok/s is the mean over the prompts.

RX 6800 (`draft-confirm-rx6800.json`):

| arm | greedy | sampled | drafts accepted | tokens per step | QA |
|---|---:|---:|---:|---:|---|
| baseline | 54.6 | 50.7 | 0.640 | 2.91 | 20/20 |
| 65,536 + 16,384 learned | 58.5 | 53.5 | 0.653 | 2.95 | 20/20 |
| Q4_0 | 54.1 | 51.1 | 0.622 | 2.86 | 20/20 |
| baseline again | 54.6 | 50.6 | 0.640 | 2.91 | 20/20 |
| 65,536 + 16,384 learned again | 58.5 | 53.4 | 0.653 | 2.95 | 20/20 |

The shortlist is +7.1% greedy and +5.5% sampled, and both repeats agree to 0.1 tok/s. Acceptance did not fall; it rose
slightly, which a shortlist can do when the full head's draft would have been a rare token the target does not pick.

RX 7900 XTX under WSL (`draft-confirm-rx7900xtx.json`; this box is disk bound, host-tier miss rate about 0.3, so a step is
longer and the head is a smaller share of it):

| arm | greedy | sampled | drafts accepted | QA |
|---|---:|---:|---:|---|
| baseline | 38.6 | 37.1 | 0.649 | 20/20 |
| 65,536 + 16,384 learned | 40.0 | 39.3 | 0.646 | 20/20 |
| Q4_0 | 38.1 | 36.8 | 0.645 | 20/20 |
| baseline again | 38.8 | 36.8 | 0.649 | 20/20 |
| 65,536 + 16,384 learned again | 38.7 | 37.9 | 0.646 | 20/20 |

Here the two shortlist arms disagree with each other by more than the effect (+3.6% and -0.3% greedy, +6% and +3% sampled),
so on this machine the result is "no loss, probably a small gain".

Earlier, smaller runs on the RX 6800 (`draft-head-ab.json`, `draft-shortlist-ab.json`, 8 prompts) show the trade-off across
sizes: 32,768 + 8,192 gave 56.3 greedy with acceptance down to 0.610, and Q2_0 lost on both (52.1 / 48.6, acceptance 0.552).
Those shortlist arms predate the fix to bulk slot updates described below.

### Requantizing at load

`q4_0` and `q2_0` are made from the model's own head at load, on the GPU, a chunk of rows at a time, and kept on disk
(`FT_MTP_DRAFT_CACHE`, default `~/.cache/freetoken/draft_head`, keyed by the tensor's shape, types and sampled bytes). For this
head the first load takes 0.8 s (Q4_0) or 2.0 s (Q2_0, which searches a scale per block) and later loads 0.1 s. So the
mechanism is cheap and works with any GGUF, but for a draft head it does not pay: Q4_0 saves 0.3 ms a call and gives back the
same in rejected drafts, and Q2_0 loses more acceptance than it saves. The bandwidth saved by fewer bits is much smaller than
the bandwidth saved by fewer rows.

### Correctness of the learned slots

A review found that the first, tensor-based bulk update could give one token two slots and leave stale reverse mappings when
evictions collided. Updates are now ordered: one single-program kernel per 64 tokens on the GPU, the same sequential rule on
the CPU. The invariant, checked by the tests after every update, is distinct shortlist ids, reciprocal slot mappings, and
packed rows identical to the source rows. `tests/speculative/test_draft_head.py` passes on the RX 6800 (11 tests) and the
RX 7900 XTX.

### Not done

- It is not on by default. `FT_MTP_DRAFT_HEAD=top65536+16384` is the setting measured above.
- The shortlist was measured on coding and English prose. Other languages spread their tokens over higher ids and would
  lean harder on the learned slots.
- Drafts that need a confidence (`FREETOKEN_SPEC_DRAFT_MIN_P`) still use the target's head.
- A tied LM head, or one split into several packed segments, keeps the target's head.

## Requantizing the dense projections at load (2026-11-15)

`FT_GGUF_REQUANT=q6_k:iq4_nl` serves every packed linear of the first format from a copy in the second, made on the GPU when
the model loads and kept on disk (`layers/quantization/requant.py`, `FT_REQUANT_CACHE`). `FT_GGUF_REQUANT_MIN_MB` (default 4)
skips small matrices and `FT_GGUF_REQUANT_HEAD=1` includes the output head. Targets are `iq4_nl`, `q4_0` and `q2_0`; the IQ4_NL
quantizer searches a scale of either sign per block and refines it by least squares (7.3% relative error on Gaussian weights
against 8.6% for Q4_0 at the same 4.5 bits). For this model the first load requantizes 76 tensors into 857 MB of cache.

It works, and it is not worth turning on for this model (`dense-requant-rx6800.json`; draft head on in every arm, 16 prompts,
fidelity is how much of the baseline's next characters a greedy window reproduces, 160 windows):

| arm | greedy | sampled | drafts accepted | tokens per step | fidelity | exact windows | QA |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 57.7 | 53.4 | 0.683 | 3.02 | 0.793 | 0.681 | 20/20 |
| Q6_K to IQ4_NL | 58.0 | 52.7 | 0.650 | 2.90 | 0.771 | 0.619 | 20/20 |
| Q6_K and Q5_K to IQ4_NL | 56.3 | 52.0 | 0.631 | 2.86 | 0.756 | 0.606 | 20/20 |
| baseline again | 57.1 | 53.3 | 0.660 | 2.95 | 0.781 | 0.662 | 20/20 |

An earlier pass of the first two arms gave the same picture (58.5 / 53.5 against 57.3 / 52.1, fidelity 0.823 against 0.746).

**Correction (same day).** Tok/s is the wrong comparison for these arms. Requantizing changes the greedy text, and a later
test showed draft acceptance moves by about 0.03 from a rounding-level change alone (`fusion-performance-gap.md`), which is the
size of the drop here. On time per verify step the arms read: baseline 52.4 and 51.6 ms, Q6_K to IQ4_NL 50.0 ms, Q6_K and Q5_K
to IQ4_NL 50.8 ms. So the step is 2 to 4% shorter, and whether acceptance really falls is not established by these runs. The
fidelity drop stands. The points below were written before that and overstate the acceptance cost.

- The step does get shorter, by about 1 ms of 51: the bandwidth saving is real.
- Draft acceptance falls by three to five points, because the MTP head was trained against the original weights and the
  requantized model's choices drift from what it predicts. That gives the saving back.
- Fidelity moves from the baseline's own 0.78 to 0.82 down to 0.75 to 0.77: small, but outside the baseline's repeat range, and
  in the wrong direction for no speed.

The file's own quantizer already spent 6 bits where it judged them needed. A blunt requantization undoes that for a 2% shorter
step. The mechanism stays, off by default, for a model whose dense weights are stored wider than they need to be (Q8_0, F16).
