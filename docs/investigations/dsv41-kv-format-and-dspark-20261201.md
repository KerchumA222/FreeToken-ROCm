# DeepSeek V4.1: TurboQuant against the model's KV rows, and DSpark again (2026-12-01)

RX 6800, IST-DAS IQ2_XXS, `benchmarks/run_dsv41_flash.sh` (bias 0.3/0.3, graph decode, 24 GiB host pool), unified + this branch.
The question: does the model's own KV format (`--kv-cache-dtype model`: fp8 window rows, fp4 compressed rows) prefill fast
enough to make DSpark drafting pay, against TurboQuant (`turboquant_4bit_nc`)? DeepSeek V4.1 never had a `q8_0` cache.

## Results

Memory ratio 0.90 for both (0.92 runs the model format out of memory in a 3.8k-token prefill by a few MB), QA 24/24 each:

| | TurboQuant | model rows |
|---|---|---|
| decode, 3 x 128 tokens | 20.8-24.0 tok/s | 21.3-22.6 |
| prefill 3.8k tokens | 27.7 s (139 tok/s) | 31.1 s (123 tok/s) |
| prefill 9.5k tokens | 63.8 s (149 tok/s) | 71.0 s (134 tok/s) |
| GPU expert slots | 30-325 per pool | 30-325 |
| decode attention, a launch (tuned) | 47-160 us | 63-260 us |

The KV cache is 0.03 GiB either way at 16k tokens (DeepSeek compresses it before it is stored), so the smaller rows buy no
expert slots; TurboQuant wins on speed alone.

DSpark (4 drafts, eager; memory ratio 0.84, since its packed draft experts grow to 1 GiB of VRAM after the target cache is
sized), 5 x 128 tokens, QA 24/24:

| | TurboQuant | model rows |
|---|---|---|
| decode | 12.9-18.2 tok/s | 15.2-16.0 |
| drafts accepted | 70-72%, 3.8 tokens a verify | 67-68%, 3.7 |

Plain graph decode is 21-24 tok/s: DSpark still loses with either format. The verify (5 rows, eager, expert-fetch bound) is
the cost, as on 2026-11-03; the KV format does not move it.

## Fixes found on the way

- DSpark corrupted memory on `unified` from the start: the verify scratch-row fix (675acf07) and the fused MXFP4 draft GEMV
  lived only on `dfly2`. Cherry-picked.
- `--kv-cache-dtype model` was refused for DeepSeek V4 / V4.1 (the setup only mapped `auto` to the packed format).
- Prefills of ~4k tokens ran out of memory at the recipe's 0.92 (before the merge too): the Engram gate's fp32 temporaries,
  ~0.4 MB a token; now in 512-token chunks.
- DSpark made whole fp32 copies of half weights per call (fc 300 MB, wo_a 128 MB, the Markov head 128 MB a draft); now sliced.
- `fusion_tune.py` tunes the attention for the model's rows too (`dsv41_attend_model_*`).

## Open

- Count the DSpark packed-expert cache (`FT_DRAFT_PACKED_CACHE_GIB`, 1 GiB) when sizing the target's expert cache; today a
  DSpark server needs a lower `--memory-ratio` by hand.
- The n-gram drafter and DSpark's confidence gate came over from `glm53-flash-coder` (below) but were not re-measured on
  unified.

## DSpark's confidence head (ported from `glm53-flash-coder`, measured there 2026-11-04)

The sidecar's `conf_proj` scores each draft position from the pre-norm block output and the Markov embedding of the token
before it; with `FREETOKEN_SPEC_DRAFT_MIN_P` set the drafter cuts the block at the first draft below the threshold (still
verifying that one). It is informative (draft 1 accepted 76% of the time above 0.9 confidence, 17-24% below), but cutting
lowers tokens per step about as fast as it saves verify rows: no threshold beat eager plain decode then. Off unless the
variable is set.

## N-gram (prompt-lookup) drafting (ported from `glm53-flash-coder`, measured there 2026-11-04)

`--speculative-algorithm ngram` drafts from repeats in the request's own history: no draft model and no hidden-state taps, so plain steps keep their CUDA graphs and only verify steps run eagerly. Knobs: `FREETOKEN_SPEC_NGRAM_MIN` / `_MAX` (matched n-gram length, default 3..12, the longest match wins), `_SLOPE` (a match of n tokens drafts at most SLOPE * (n - 1), default 2), `--speculative-num-draft-tokens` (cap, default 6, at most 7), and `_COST_BASE` / `_COST_PER_DRAFT` for the per-request controller below.

RX 6800, DeepSeek IQ2_XXS, bias 0.3/0.3, disk-tier graph on, greedy. `code` asks the model to re-emit a pasted 60-line module with type annotations (heavy copying); `math` is a low-repeat reasoning control.

| Arm | code tok/s | math tok/s |
|---|---|---|
| no speculation (graph decode) | 14.6 (384 tok), 15.4 (256 tok) | 15.3-15.8 |
| fixed 6 drafts, matches of 2+ | 11.6, 14.4 | 7.5, 8.9 |
| fixed 6 drafts, matches of 4-8 | 16.6, 16.8 | 11.9, 12.7 |
| depth scaled by match length (slope 1) | 15.7, 15.8 | 11.9, 12.3 |
| 8 drafts (9-row verify) | 12.0-15.4 | 8.7-11.0 |
| defaults: slope 2, 6 drafts, controller (6 runs) | 15.3-17.3, typically 17.1 | 13.2-13.6 |

What the measurements showed:

- **Verify cost.** An eager verify has no CUDA graph (`dsv41_sparse` captures decode graphs only). Timed by rows with a synchronizing probe: a plain step is about 80 ms, a 3-row verify 174 ms, 5 rows 236 ms, 7 rows 307 ms, and 9 rows about 1010 ms (the small-GEMV decode kernels stop at 8 rows, so `ngram` allows at most 7 drafts). A draft step must commit about 1.35 + 0.41 * drafts plain steps' worth of tokens to win, which short matches rarely do.
- **Short matches are not junk** (a 2-gram match is followed by at least one correct token 54% of the time), they are just too weak for that price, which is why draft depth scales with match length.
- **Controller.** Each request scores its verifies against the cost model above and stops drafting for 4, 8, ... 64 steps after a net loss (it probes again after each pause). Non-overlap scheduling, which speculation forces, costs nothing measurable on its own (drafting disabled: 14.7 / 15.0-15.3).
- **Result.** About +15% on the copy-heavy prompt and -13% on the control: a win for coding agents that re-emit context, a loss elsewhere, so it stays opt-in. Part of the control's loss is unexplained by the measured verify times (7 verifies per request cost about 3.6 s against about 1.2 s predicted); expert-cache pollution from rejected rows is the likeliest cause.
- **Not tried.** Verify under CUDA graphs (needs a `dsv41_sparse` verify capture and the compressor state handled per row), and pruning rejected rows mid-forward.

## Where a DSpark step goes (2026-12-01, `FT_DSPARK_TIMING`)

Steady state on the RX 6800: the 5-row verify ~240 ms; the draft ~55 ms (blocks ~44: expert loop 19, attention 14, hc mixing 10;
context 6, Markov + confidence 3.4, head 1.6). The draft's fp32 linears now run as half GEMMs with per-row scaling (QA 24/24,
acceptance 76-77%, Markov 5.8 -> 3.5 ms), worth ~1-2% of a step. The draft is eager and launch-bound; even a free draft leaves
DSpark at about plain speed, so the lever is the verify.

## DFly2 on unified (ported from `dfly2`, 2026-12-01)

`--speculative-algorithm dfly2 --speculative-draft-model-path <AngelSlim DS-V4.1-Flash-DFly2-B6 dir>`, memory ratio 0.84, QA 24/24:

| drafts | accepted | tokens a verify | tok/s |
|---|---|---|---|
| 2 | 91-92% | 2.8 | 13.0-13.6 |
| 4 | 77-80% | 4.1 | 10.6-14.3 |

Better than on 2026-11-30 (8.7-12.5) but under plain graph decode (21-24). VRAM: 1.52 GiB dense + its 1 GiB packed-expert
cache against DSpark's ~1.2 + 1 GiB, about 45 fewer target expert slots. The drafter has no fp32 math left to cut (it runs in
half); its expert cache hits 54-59% (6 of 384 experts per layer). Biasing its router toward cached experts (tried, not kept)
lifted hits to 92-97% but cut acceptance to 65% (3.6 tokens a verify) for the same 12-14 tok/s: the verify is the cost here too.
