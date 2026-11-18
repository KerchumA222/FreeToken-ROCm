# Flash-Next: the full 512-expert model, the Coder's kept experts, and routing toward them

RX 6800, MTP depth 3, route skip 0.12, the live LAN configuration. Full model: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` IQ3_S
(3.50 bpw, 83.6 GB; the second shard is byte-identical to the Coder's and hard-linked). Coder: the live `IQ1_M` file.

## What the Coder is

The two repos' tensor-allocation files assign the same quant type to every tensor (same type counts, no tensor differs), so the Coder is
the IQ3_S build with 256 of each layer's 512 experts removed; "1.89 bpw" is its file size over the unpruned parameter count. The kept
experts are exactly recoverable: all 12,288 BF16 router rows of the Coder (256 x 48) are bit-identical to rows of the full model's
router, with no duplicates. The list is `flash-next-coder-experts.json` (expert ids 0-511 per layer; only about half of each layer's
kept ids are below 256).

## Speed

Full model against the Coder, same six requests (two coding prompts and a B-tree prompt at temperature 0 and 0.7, 400 tokens, low
effort): Coder 47.9-53.3 greedy / 45.3-48.3 sampled tok/s; full IQ3_S unbiased 38-40 / 34-39. 46.8 GiB of experts against 23.4: 12,261 of
24,576 fit the host pool, the rest are read from disk.

## Routing toward the Coder's experts

`FT_ROUTE_PREFER_MAP=<json>` + `FT_ROUTE_BIAS_PREFER=<margin>` add the margin to the router's selection scores of the listed experts
(weights stay unbiased; decode-sized batches; `FT_ROUTE_BIAS_PREFER_PREFILL` for larger). `FT_ROUTE_PREFER_STATS=1` adds the share of
selected routes outside the set to the `FT_MOE_STATS_EVERY` line. The host pool is sized to hold the favoured experts first and prewarmed
with them.

| margin | decode routes outside the Coder's experts | long-request tok/s (counters off) |
|---:|---:|---:|
| 0 (full model) | 22.9% | 39.6 |
| 0.75 | 8.0% | 38.9 |
| 1.5 | 2.2% | 41.0 |
| 3 | 0.04% | |
| 100 (Coder-only routing) | 0% | 40.6 |

So about a quarter of the full model's decode routes on coding prompts go to experts the Coder dropped, and a margin of 1.5 removes
most of them. Speed does not follow the margin (37-41 tok/s at every setting) even though host-pool disk reads fall from 262 to 16
per 40 steps: the full model with Coder-only routing is still about 16% slower than the Coder.

## Where the time goes

Profiled decode steps (6 steps, eager): GPU kernel work other than the admission wait is the same as the Coder's (about 43 ms). In the
full model the disk tier's admission op (`BatchStreamOp`) waited 17-20 ms a step before two fixes and 1.6 ms after (Coder 0.8 ms);
step wall time at margin 100 is then 62.2 ms against the Coder's 59.5. The serving gap is larger than that profile shows; it is not
explained yet (acceptance, GPU-cache behaviour and the extra `fast_index_copy_multi` bytes at 141 against 115 us a call are
candidates).

## Two bugs found on the way

- Host pools are per quant layout and sized by an equal share of bytes per layer, so with the full model a pool of wide experts could not
  hold its layers' favoured experts. `split_host_capacity(..., wanted=)` now fills the wanted counts first.
- `prewarm` let the first layer of a shared pool claim every free slot, so later layers started empty (it affects any multi-layer pool;
  the Coder's pool had exactly enough slots for it not to show). Each layer now takes an equal share.

Also: hard-linking a shard changes its ctime, which is part of the durable-prefix fingerprint (see `pi-prefix-warm.md`).

## Prefill, MTP acceptance, the hybrid, and MTP depth 4

Hybrid = the Coder's dense and shared-expert weights with the Q2_0 routed experts (`slice_coder_experts.py --experts-from`, 20.0 GiB).
Each arm is a fresh server (`fn-lan-serve.sh`, skip 0.12, durable prefixes off): the six requests twice, then uncached prompts
(ledger text, max 1 output token), then the 44 QA questions. "accept len" is the server log's value, averaged over its decode logs.

| arm | MTP depth | tok/s (12 requests) | accept len | cold prefill 4k / 16k / 32k | +4k on a cached 32k | QA |
|---|---:|---:|---:|---:|---:|---:|
| Coder | 3 | 49.6 | 0.72 | 643 / 622 / 622 | (cache miss) | 43/44 |
| Q2_0 Coder | 3 | 55.2 | 0.66 | 686 / 669 / 665 | 594 | 43/44 |
| Q2_0 Coder, repeat | 3 | 51.2 | 0.62 | 687 / 669 / 669 | 580 | 43/44 |
| Hybrid | 3 | 51.7 | 0.65 | 686 / 683 / 665 | (cache miss) | 43/44 |
| Q2_0 Coder | 4 | 48.9 | 0.57 | 680 / 682 / 669 | 591 | 43/44 |
| Hybrid | 4 | 47.1 | 0.57 | 687 / 663 / 678 | 574 | 43/44 |

- Prefill is about 7% faster with Q2_0 experts whatever the dense weights; prefill does not depend on MTP depth.
- The hybrid's generation speed sits between the Coder and the Q2_0 Coder; the two Q2_0 Coder depth-3 runs (55.2, 51.2) show
  the request-level noise is as large as the differences between builds.
- Depth 4 is slower than depth 3 for both builds (48.9 against 51.2 in the same session; 47.1 against 51.7): the fourth draft is
  accepted too rarely to pay for the wider verify.
- "+4k on a cached 32k" missed the cache in two arms (the 32k request's entry was gone, so 36k tokens were prefilled); in the other
  arms and on the live server it hit. Not followed up yet.
- Depth 4 needed a fix first: route skip's dropped routes (-1) reached the GGUF matrix MoE kernel, which a 5-row verify uses for
  most quant types on gfx1030, without `inactive=True`, and the scatter quantize wrote out of bounds (commit 07949b65). That is
  why depth 4 "did not finish starting" in `route-skip.md`.

## Gating only the 4th draft (`FREETOKEN_SPEC_LAST_MIN_P`)

Depth 4's per-position acceptance (scheduler's MTP stats line) is 0.72 / 0.71 / 0.68 / 0.70: the 4th draft lands 70% of the time
when it gets the chance, and depth 4 gives about 12% more tokens per verify step, but the 5-row verify takes about 17% longer. The
extra row pays only when all four drafts land (about 24% of steps on average; break-even is about 44%). So the new opt-in mode
verifies drafts 1..3 always and draft 4 only when the joint shortlist probability of all four drafts is at least p (first draft's
probability from the previous verify's tail, the chain's from the shortlist head's own logits; one host sync per verify, then the
depth-3 or depth-4 verify graph). `FREETOKEN_SPEC_DRAFT_MIN_P`, which gates every draft, is unchanged.

Q2_0 Coder, skip 0.12, six requests twice per arm, fresh server each:

| arm | tok/s | tokens per step | mean depth | ms per verify step |
|---|---:|---:|---:|---:|
| depth 3 | 54.9 | 2.68 | 3 | 48.8 |
| depth 3 (control) | 58.9 | 2.79 | 3 | 47.4 |
| depth 3 (control) | 54.8 | 2.68 | 3 | 48.9 |
| depth 4, p = 0.3 | 51.1 | 2.72 | 3.33 | 53.2 |
| depth 4, p = 0.5 | 52.5 | 2.80 | 3.25 | 53.3 |
| depth 4, p = 0.7 | 51.7 | 2.70 | 3.14 | 52.2 |
| depth 4, p = 1.01 (never) | 51.2 | 2.56 | 2.99 | 50.0 |

- The gate selects well: at p = 0.7 only 14% of steps verify a 4th draft and roughly 80% of those are accepted (the stats line's
  "after j-1" ratio for draft 4 reads low under a gate, because its denominator counts steps that never verified a 4th draft).
- The gate's own machinery costs 1-2.5 ms a step (p = 1.01 never verifies a 4th draft): drafting the 4th token, the host sync
  that holds the verify launch, and re-preparing a shortened verify. A perfect gate would gain about 2 ms a step, so nothing is
  left. Depth 3 stays; the mode stays opt-in and off.
- Tokens per step at the same depth varies 2.56-2.79 between runs because half the requests are sampled.

### Why a 5-row verify costs so much more than a 4-row one

Expert copies are not it: per layer per verify step, depth 3 touches 20.3 distinct experts with 0.52 GPU misses, depth 4 23.7 with
0.60 (about five more 1.2 MB copies a step across 48 layers). Every quant type of the Q2_0 Coder stays on the vector kernels at 5
rows (only the MTP layer's IQ2_XS experts move to MMQ). Profile (`fn-prof.sh`, 6 eager decode steps, GPU kernel time per verify
step), depth 3 against depth 4:

| kernel | depth 3 ms | depth 4 ms | change |
|---|---:|---:|---:|
| `mul_mat_vec_q` (dense GEMVs) | 9.32 | 11.74 | +26% |
| `mul_mat_vec_q_moe` (routed experts) | 6.81 | 8.24 | +21% |
| `fused_k2` (fusion compiler) | 2.24 | 3.81 | +70% |
| `fused_k1` (fusion compiler) | 2.32 | 3.21 | +39% |
| `_small_gemv_kernel` | 0.98 | 2.09 | +113% |
| `mul_mat_q` (MTP layer experts) | 0.07 | 0.41 | new path |
| QSA attention | 2.32 | 2.71 | +17% |
| all GPU kernels | 34.7 | 43.4 | +25% |

- The vector kernels scale with rows (one extra row of five, +21-26%): on gfx1030 they redo the dequantization for every row,
  so verify rows are not nearly free, at any depth.
- `fused_k1`/`fused_k2` and the small GEMV grow much faster than the rows: the fusion kernels have no gfx1030 tuning past 4 rows
  (the server logs "no tuning ... first seen at 5 rows"), and the small GEMV's tiling does not fit 5 rows. Together about 3.6 ms
  of the 8.7 ms difference.

### After the 5-row tuning

Commits 0fd111c8 (tuning) and 37c81626 (window skip). Measured with the tuned table:

| arm | tok/s | tokens per step | ms per step |
|---|---:|---:|---:|
| depth 3 | 58.5 | 2.79 | 47.7 |
| depth 4 | 46.2 | 2.71 | 58.9 |
| depth 4, last-draft gate p = 0.5 | 51.9 | 2.75 | 53.0 |
| depth 3, `FT_ROUTE_SKIP_WINDOW=1` | 53.9 | 2.59 | 48.0 |
| depth 3, window + `FT_ROUTE_SKIP_WINDOW_RANK=7` | 53.3 | 2.57 | 48.2 |

The tuning did not move depth 4: re-profiled, `fused_k1`/`fused_k2` and the small GEMV grow by the same amounts as before. These
kernels tile rows in powers of two (the small GEMV takes `BLOCK_M` 4 up to 4 rows and 8 above, `small_gemv.py`; the generated row
tiles likewise), so 5 rows run as an 8-row tile, and no launch setting changes that. The 10 ms a step splits into about 3.6 ms of
padded rows, 3.8 ms of the ggml vector kernels' fifth row, 1.3 ms of attention, the MTP layer's MMQ path and the rest, and 1.4 ms
on the host. Without the padding a 5-row verify would still cost about 14% more for about 12% more tokens, so depth 4 stays off on
this card; 4 rows is a power of two, so depth 3 loses nothing.

- The MTP draft head's three Q8_0 boundaries were untuned on gfx1030 in every run since Nov 8, the live Coder's included (the
  tuner built only one of them). Tuned now; the generated kernels win at 1-2 rows by 4-26% (about 15 us a draft step).
- The window skip restores 3-6% of the routes the per-row rule drops (about 0.3 ms a step). At skip 0.12, rank 7 drops nothing
  more: every missing route ranked 7 or lower is already under the 12% share. Tokens per step differ between these arms by about
  as much as between repeated depth-3 runs (2.50-2.79), because half the requests are sampled.

### Filling the 8-row tile: MTP depth 7

Since a 5-row verify runs the padded kernels as 8 rows anyway, depth 7 (8 rows) was measured too (Q2_0 Coder, skip 0.12, same
requests; no untuned kernels at any depth now):

| depth | verify rows | tok/s | tokens per step | ms per step | draft j accepted after j-1 |
|---:|---:|---:|---:|---:|---|
| 3 | 4 | 54.2 | 2.59 | 47.8 | 0.73 / 0.69 / 0.69 |
| 7 | 8 | 37.0 | 2.87 | 77.6 | 0.68 / 0.67 / 0.63 / 0.62 / 0.66 / 0.70 / 0.72 |

Four more drafts add 0.28 tokens a step and 30 ms (estimated beforehand at about 74 ms from the depth-4 profile's per-row costs:
3.8 ms of ggml vector kernels, 0.4 ms of attention and about 1 ms of chained draft step per added row). The tile padding is a
minor part of a deeper verify's cost; the per-row work and the falling chance that every earlier draft held are the rest.

### Route skip on the hybrid (2026-11-19)

The live server moved to the hybrid (Coder dense weights + Q2_0 experts, grouped MoE GEMV, MTP depth 3) with skip 0.12 kept from
the IQ1_M Coder. Its experts are about two thirds the size, so more of them fit in the GPU cache (16% miss rate with no skip), and
the skip ratio was swept again. Each arm is a fresh `fn-lan-serve.sh` server (durable prefixes off). Speed is
`route_skip_eval.py` (three code prompts, 320 tokens, one warmup and three timed passes, at T=0 and T=0.7); miss rate and dropped
routes come from a second server with `FT_MOE_STATS_EVERY=40`, which is not used for speed. Fidelity is `route_skip_fidelity.py`
(8 prompts, 40 windows of 12 tokens each) against the no-skip arm. QA is the 44-question set. `ab-req.sh` (8 Anthropic-API
requests, 400 tokens, low effort) agreed within noise and is in the raw files (`~/skip-sweep-hyb/` on the host).

| skip | tok/s T=0 | tok/s T=0.7 | GPU miss rate | routes dropped | chars reproduced | exact windows | QA |
|---|---:|---:|---:|---:|---:|---:|---|
| none | 47.2, 47.1 | 43.2, 43.2 | 0.160 | | 0.934 (vs itself) | 0.884 | 43/44 |
| 0.05 | 50.5 | 45.1 | 0.144 | 0.028 | 0.939 | 0.887 | 43/44 |
| 0.08 | 55.9 | 52.9 | 0.072 | 0.115 | 0.898 | 0.815 | 43/44 |
| 0.10 | 57.7, 57.8 | 53.3, 53.3 | 0.045 | 0.163 | 0.874, 0.882 | 0.765, 0.777 | 43/44 |
| 0.12 | 60.2, 60.5 | 54.7, 55.0 | 0.031 | 0.194 | 0.856, 0.849 | 0.740, 0.730 | 43/44 |
| 0.14 | 60.0 | 58.0 | 0.027 | 0.226 | 0.802 | 0.633 | 43/44 |
| 0.16 | 59.0 | 58.9 | 0.022 | 0.253 | 0.783 | 0.580 | 43/44 |
| 0.20 | 59.8 | 59.0 | 0.022 | 0.286 | 0.787 | 0.605 | 43/44 |

- The knee did not move. Greedy speed stops rising at 0.12 (the miss rate is down to 3%, so there is little left to drop), while
  fidelity falls by 0.05 from 0.12 to 0.14 and keeps falling. Repeated arms agree within 0.3 tok/s and 0.01 fidelity.
- Above 0.12 only sampled decode gains (55 to 58-59 tok/s), at the fidelity cost above and with the overthinking seen at skip
  0.25 and 1.0 in the agent runs ([route-skip.md](route-skip.md)).
- 0.12 stays the live setting; 0.10 is the alternative with a little more fidelity for about 4% less speed.
