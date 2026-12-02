# Two expert banks: the Coder's experts at Q2_0, the other 256 at 1-bit (2026-12-02)

The live Flash-Next is the Coder: the full 512-expert model with 256 experts per layer removed. It answers general questions
worse (a broken cat pun, an invented account of the fall of Rome). This experiment puts the removed experts back at a lower
quant, so general knowledge returns without the full model's bytes.

## Is the knowledge in the removed experts?

`benchmarks/general_knowledge_eval.py`: 14 MMLU subjects x 30 questions (12 non-coding, 2 computer science), greedy, thinking
off, two concurrent streams, RX 6800, route skip 0.1.

| Model | Non-coding (360) | CS (60) | Expert bytes |
|---|---|---|---|
| Coder hybrid (live: Coder dense + Q2_0 experts) | 283 | 50 | 17.6 GiB |
| Full Q2_0 (512 experts) | 334 | 49 | 35 GiB |
| Full Q2_0, routing biased to the Coder's experts (`FT_ROUTE_PREFER_MAP`, margin 1.5) | 330 | 47 | 35 GiB |
| **Two banks: Coder experts Q2_0 + the rest IQ1_M gate/up, Q2_0 down** | **333** | **49** | **29.3 GiB** |

On general text only about half the routes go to the Coder's experts (prefill routing of the calibration text); on code about
three quarters. The 1-bit bank costs nothing measurable on this probe.

## Building it

1. `FT_MOE_CAPTURE` (`moe/capture.py`): 24,576 prefill rows of expert input per layer from the full IQ3_S build, on general text
   (wikitext, MMLU subjects outside the probe) with some code.
2. `benchmarks/requant_experts.py imatrix`: per expert, the mean `x**2` of the rows routed to it.
3. `requant_experts.py build`: the live hybrid's tensors, the full router (512 rows), and bank 1 as
   `blk.N.ffn_{gate,up,down}_exps.b1`: gate/up requantized from IQ3_S to IQ1_M with the importance matrix through
   `ggml-quants.c` (a small ctypes library), down sliced from the released Q2_0 (K = 640 has no 256-wide blocks, so no IQ1 there).
   Metadata `freetoken.expert_bank0/1` lists each bank's experts. 8 minutes, 33.5 GiB.

Requantization error (relative output error against the IQ3_S source on captured inputs): IQ1_M with the importance matrix
0.31-0.45, without it 0.44-0.59; IQ1_S 0.37-0.48; the released Q2_0 0.23-0.42. Bank 1 is ~20% smaller than Q2_0.

## Serving it

Each bank is an ordinary offloaded MoE layer (`layers/moe_banks.py`, cache layers 2L and 2L + 1), so the cache, the disk tier
and the kernels need no new type. One router scores all 512 experts; each route goes to its bank. The other bank sees the route
as inactive: at decode a repeat of one of the token's routes that `ensure_experts` fetches anyway and that turns -1 before the
kernel, at prefill a -1. The grouped MoE GEMV assumes an expert at most once per token; repeats reaching it gave garbage.

## Speed

Single stream (bdec seq, tok/s, MTP depth 3 unless noted):

| | tok/s |
|---|---|
| Coder hybrid (live) | 51-74 |
| Full Q2_0 (MTP lowered to depth 1 by a small head pool) | 48-53 |
| Two banks | 32-37 |
| Two banks, `FT_BANK0_MARGIN=1.5` | 34-41 |
| Two banks, margin 1.5 + GPU pools split 77/23 toward bank 0 (`--moe-cache-split profile:` with `"normalize": "global"`) | 36-45 |

Batch of two, combined: 47-54 against 80-97 live. Profile (6 decode steps): GPU 334 ms against 179 for full Q2_0, of which
expert copies (`fast_index_copy_multi`) 72 ms against 10: the cache churns. Running a layer as two MoE layers also doubles the
routing, cache and launch work per step.

## Speed, second pass (2026-12-02)

Profiling the two banks against the live Coder (same dense weights) showed 330-630 disk reads per 40 decode steps (18% of the
experts were on disk) and host round trips: the disk tier admits each MoE layer's misses through a host thread, and two banks
make 96 layers of it. Steps, each on top of the last (bdec seq / batch-2 combined, tok/s):

| | Single | Batch 2 |
|---|---|---|
| Two banks as built | 32-37 | 47-54 |
| all 29.3 GiB of experts pinned (`HOSTMEM=29.6GiB`; 2-3 GiB of RAM left) | 40-45 | 61 |
| plain offload, no disk tier (all experts in pinned host banks) | 43-49 | 65 |
| bank split in one Triton launch, no input copy for the ggml kernel, `FT_BANK0_MARGIN=1.5` | **47-54** | **71** |
| *live Coder, plain offload* | *49-83* | *92-100* |
| *live Coder, disk tier (today's live config)* | *51-74* | *80-97* |

Knowledge at margin 1.5: non-coding 326/360, CS 53/60 (Coder 283 / 50, full Q2_0 334 / 49). Margin 3 gives no speed and costs
the knowledge (290/360). Without a margin: 36-43 / 55.

The live Coder itself is faster without the disk tier: all its experts fit in pinned RAM, so the tier only adds a host round
trip per layer.

## One MoE call per block? (2026-12-02)

A decode profile (6 steps, both on plain offload) against the live Coder: 57.5 ms wall / 38.4 ms GPU per step against
52.9 / 33.5. Of the extra 30 ms of GPU time over the 6 steps: expert copies (`fast_index_copy_multi`, bank 1's misses) 15 ms,
dtype casts and a bool OR merging the inactive mask with route skip's 6.5 ms, each bank summing its own routes instead of
handing them to the next block's fused boundary (the Coder's `MoeTail`) 2 ms, and the inherent rest: the IQ1 gate/up GEMV
2.4 ms, a 512-row router 1.3 ms, a second ensure 2.5 ms.

The removable part needed no merged call. The masks now meet as int8 (one OR), and the two banks hand over one
`RouteSum`: each route is active in one bank only, and an inactive route is a zero row with weight 0, so the two banks'
routes and weights add into the token's k routes. A 2k-wide tail crashed the boundary kernel, which has a tuned schedule
for 10 routes only. That cut 2,300 of 19,900 kernels and 8 ms of GPU time from the 6 steps, but the wall time did not move:
57.4 ms per step, 48-53 tok/s single, 72 batch-2 (before: 47-54 / 71); QA 43/44 on both streams. The copies vary more than
that from run to run (39 and 56 ms over the 6 steps).

A merged call (one ensure kernel over both banks' pools, one copy launch) would save at most the second ensure, about
0.4 ms per step. The gap is bank 1's miss traffic, a cache-policy question (bank 1's GPU slots), not launch count.

## Bank 1's GPU slots from decode routing (2026-12-02)

`FT_BANK_ROUTE_PROFILE=path` (graphs off) counts each expert's decode routes after the margin and writes a pool profile
over the cache layers. Twelve coding prompts (none of the speed probe's), two streams, 900 tokens each: with margin 1.5
bank 1 takes 3.1% of the decode routes on code, not the 23% of the prefill profile on general text. The profile
(`~/hetero/twobank-profile-decode.json`) gives bank 1 67 slots and bank 0 2961 (the Coder has 2889), and changes nothing:
45-50 tok/s single, 70 batch-2, QA 43/44 on both streams. Per-layer pools need 6432 slots at their minimum and do not fit.

Eager miss counts (`FT_MOE_STATS_EVERY=32`, one speed probe each): the Coder misses 1.35 experts per layer and decode step
(20.4 active), the two banks 1.18 per block (0.59 per bank, 7.0 active per bank). The copies cost about 50 us per Q2_0 expert
and 45 per bank-1 expert, so the two banks do not move more bytes than the Coder; the profiles' 6-step copy totals swing
with the prompt and the window (24-56 ms). What is left of the ~10% single-stream gap is the second MoE layer's fixed work
per block, the 512-row router and the 1-bit GEMV.

## Open

- Quality with the bank-0 margin (1.5 cost the full model 4 of 360).
