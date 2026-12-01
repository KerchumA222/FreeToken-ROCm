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
- The n-gram drafter (+17% on copy-heavy code prompts, opt-in) and DSpark's confidence gate are on `glm53-flash-coder` only.

## DSpark's confidence head (ported from `glm53-flash-coder`, measured there 2026-11-04)

The sidecar's `conf_proj` scores each draft position from the pre-norm block output and the Markov embedding of the token
before it; with `FREETOKEN_SPEC_DRAFT_MIN_P` set the drafter cuts the block at the first draft below the threshold (still
verifying that one). It is informative (draft 1 accepted 76% of the time above 0.9 confidence, 17-24% below), but cutting
lowers tokens per step about as fast as it saves verify rows: no threshold beat eager plain decode then. Off unless the
variable is set.
