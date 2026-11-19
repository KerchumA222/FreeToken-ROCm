# Expert skipping against routing bias

`FT_ROUTE_SKIP=r` drops a routed expert from a decode step when it carries less than `r` of the token's routing
weight and is not in the GPU cache. A dropped expert is never fetched and, on kernels that skip inactive slots
(GGUF, FP8 block, MXFP4), not computed. It is an alternative to `FT_ROUTE_BIAS`, not an addition: both approximate the
router, so setting both is an error. This note measures the two against each other.

## Setting

- Weights come from the original router logits and are not rescaled, so a dropped route removes exactly its share of the
  layer's output. The token's largest route is never dropped. Decode-sized batches only (up to eight rows), like the bias.
- Only misses are dropped. A hit costs no fetch, so keeping it keeps its quality. `FT_ROUTE_SKIP_MISS_ONLY=0` also drops
  small hits.
- `FT_ROUTE_SKIP_RENORM=1` rescales the kept weights to the original sum.
- One kernel per layer plus one small kernel after the cache lookup (`python/freetoken/moe/route_skip.py`).
  `FT_MOE_STATS_EVERY` also reports the fraction of routes dropped.

## Method

Checkpoint: `Qwen3.8-Flash-Next-GSQ-RCO-Coder` IQ1_M, plain decode (no MTP), TurboQuant 4-bit KV, 32k context, disk PLE,
16 GiB host expert cache, one running request, graph batch size 1.
Hardware: Radeon RX 7900 XTX (gfx1100, 24 GiB) under WSL2 ROCm 7.2, Ryzen 9 7950X, 31 GiB RAM. This is not the RX 6800.
To get its miss-bound regime the second scenario pins the GPU expert cache to the 2,939 slots the 6800 resolved at 128k
context (`--moe-cache-size 2939`); the full cache here is 7,729. PCIe path and kernel tuning differ from the 6800, so
read the ratios, not the absolute tok/s. Every arm starts a fresh server.

- **Speed** (`benchmarks/route_skip_eval.py`): three greedy code prompts, 320 tokens, streamed; decode time runs from the
  first token to the last. One warmup pass, then two timed passes (six measurements per arm).
- **Probes**: `route_bias_cases` coding, reasoning and retrieval groups, two trials each, plus 20 short factual checks.
  They saturate: the unmodified router passes all of them.
- **Fidelity** (`benchmarks/route_skip_fidelity.py`): the baseline's greedy text for eight prompts is cut at 40 word
  boundaries each; the context is reset to the text before each cut (a prefill, which neither setting touches) and the
  arm decodes 12 tokens on its own. Score: share of the baseline's next characters reproduced, and share of windows that
  match exactly. The baseline replayed against itself scores 0.934 / 0.887 on the same 320 windows in two runs, so that
  is the floor, and the arms share their windows. A one-token extension cannot do this: the hybrid model's prefix cache
  restores state only at page boundaries, so such a request re-prefills and never reaches the decode path.

## Results: GPU cache the size of the 6800's

| setting | decode tok/s | vs base | GPU miss rate | routes dropped | chars reproduced | exact windows | probes (cod rea ret qa) |
|---|---|---|---|---|---|---|---|
| baseline | 24.6 | +0% | 0.226 | | 0.934 | 0.887 | 16/16 16/16 16/16 20/20 |
| bias 0.3 | 29.7 | +20% | 0.149 | | 0.904 | 0.822 | 16/16 16/16 16/16 20/20 |
| bias 0.8 | 35.9 | +46% | 0.077 | | 0.854 | 0.738 | 16/16 16/16 16/16 20/20 |
| bias 1.0 | 38.6 | +57% | 0.060 | | 0.852 | 0.734 | 16/16 16/16 16/16 20/20 |
| bias 2.0 | 43.1 | +75% | 0.014 | | 0.757 | 0.541 | 16/16 16/16 16/16 20/20 |
| skip 0.03 | 25.7 | +4% | 0.229 | 0.004 | 0.942 | 0.897 | 16/16 16/16 16/16 20/20 |
| skip 0.05 | 27.9 | +13% | 0.205 | 0.039 | 0.939 | 0.887 | 16/16 16/16 16/16 20/20 |
| skip 0.08 | 36.6 | +48% | 0.123 | 0.168 | 0.876 | 0.753 | 16/16 16/16 16/16 20/20 |
| skip 0.10 | 42.8 | +74% | 0.078 | 0.246 | 0.859 | 0.738 | 16/16 16/16 16/16 20/20 |
| skip 0.12 | 45.0 | +83% | 0.054 | 0.306 | 0.812 | 0.653 | 16/16 16/16 16/16 20/20 |
| skip 0.16 | 46.3 | +88% | 0.033 | 0.359 | 0.743 | 0.569 | 16/16 16/16 16/16 20/20 |
| skip 0.20 | 47.0 | +91% | 0.028 | 0.380 | 0.711 | 0.506 | 16/16 16/16 16/16 19/20 |

Skip sits above the bias at every speed. At about 36 tok/s skip 0.08 reproduces 0.876 of the baseline's text against
0.854 for bias 0.8. At about 43 tok/s skip 0.10 reproduces 0.859 (0.738 exact) against 0.757 (0.541 exact) for bias 2.0.
At the gentle end skip 0.05 buys 13% with fidelity at the floor, where bias 0.3 buys 20% and loses 0.03. The probes
move only at skip 0.20 (one factual check).

Variants that lost, same cache:

| setting | decode tok/s | routes dropped | chars reproduced | exact windows | probes (cod rea ret qa) |
|---|---|---|---|---|---|
| skip 0.08, kept weights renormalized | 36.7 | 0.166 | 0.850 | 0.716 | all pass |
| skip 0.08, hits dropped too | 39.2 | 0.458 | 0.816 | 0.656 | all pass |
| drop below 0.5 of the top weight (instead of of the total) | 38.7 | 0.218 | 0.824 | 0.684 | all pass |
| drop below 0.7 of the top weight | 43.7 | 0.294 | 0.777 | 0.594 | 16/16 15/16 16/16 20/20 |
| drop below 0.5 of the top weight, hits too | 43.5 | 0.569 | 0.771 | 0.578 | 16/16 8/16 16/16 20/20 |

Measuring against the top weight lets a peaked token lose a large share of its output; measuring against the total
bounds what every drop removes. Renormalizing adds error, because the kept routes are then scaled up.

## Results: the full 7,729-slot cache

| setting | decode tok/s | vs base | GPU miss rate | routes dropped | chars reproduced | exact windows |
|---|---|---|---|---|---|---|
| baseline | 44.3 | +0% | 0.030 | | 0.934 | 0.887 |
| bias 0.8 | 44.8 | +1% | 0.006 | | 0.857 | 0.738 |
| skip 0.05 | 43.3 | -2% | 0.028 | 0.007 | 0.939 | 0.884 |
| skip 0.08 | 44.9 | +1% | 0.014 | 0.037 | 0.865 | 0.759 |
| skip 0.12 | 46.4 | +5% | 0.006 | 0.101 | 0.844 | 0.713 |

With a 3% miss rate there is little to remove: skipping gains at most 5% and the bias gains 1%, both at a fidelity cost.
Both settings are for a card that misses.

## Results: with MTP

Same 6800-sized cache, `--speculative-algorithm mtp` at depth 3 (Flash-Next MTP sidecar IQ2XS-IQ4NL), sampled
requests speculating (`FREETOKEN_SPEC_SAMPLED=1`). Speed is timed at temperature 0 and 0.7; fidelity is the same decode
windows as above, so the rows compare directly with the plain table. The plain baseline in this session was 26.6 tok/s.

| setting | tok/s, T=0 | tok/s, T=0.7 | vs plain baseline | GPU miss rate | routes dropped | chars reproduced | exact windows |
|---|---|---|---|---|---|---|---|
| MTP, no routing change | 31.2 | 29.6 | 1.17x | 0.209 | | 0.930 | 0.872 |
| MTP + bias 0.8 | 53.6 | 50.1 | 2.02x | 0.083 | | 0.853 | 0.713 |
| MTP + bias 1.0 | 58.3 | 56.7 | 2.19x | 0.064 | | 0.844 | 0.697 |
| MTP + bias 2.0 | 68.3 | 66.4 | 2.57x | 0.017 | | 0.754 | 0.578 |
| MTP + skip 0.05 | 34.4 | 33.6 | 1.29x | 0.176 | 0.034 | 0.930 | 0.872 |
| MTP + skip 0.08 | 50.3 | 48.1 | 1.89x | 0.102 | 0.118 | 0.884 | 0.762 |
| MTP + skip 0.10 | 60.6 | 58.8 | 2.28x | 0.065 | 0.151 | 0.855 | 0.728 |
| MTP + skip 0.12 | 66.9 | 61.0 | 2.51x | 0.049 | 0.184 | 0.826 | 0.684 |
| MTP depth 2 + skip 0.10 | 61.7 | 58.2 | 2.32x | 0.063 | 0.153 | 0.834 | 0.688 |

- MTP alone is worth +17% here, not the +50% it gives on a card that rarely misses: a verify batch fetches the misses of
  every row, so with a 22% miss rate the extra rows cost nearly what they save.
- MTP and a lower miss rate multiply. Bias 0.8 goes from 35.9 to 53.6 tok/s with MTP (+49%) and skip 0.10 from 42.4 to
  60.6 (+43%), because each verify row now misses less.
- Under MTP, skip is still the better lever at equal fidelity: skip 0.10 reproduces 0.855 of the baseline's text at
  60.6 tok/s, where bias 0.8 reproduces 0.853 at 53.6 (13% slower) and bias 1.0 reproduces 0.844 at 58.3. At the fast end
  skip 0.12 reproduces 0.826 at 66.9 tok/s and bias 2.0 reproduces 0.754 at 68.3.
- MTP does not change the text: the unmodified router with MTP reproduces 0.930 / 0.872 against 0.934 / 0.887 without.
- Sampled decode (T=0.7) runs at 94 to 99% of greedy speed with skipping, 88 to 95% with the bias.
- With skip 0.10 the probes all pass (16/16, 16/16, 16/16, 20/20) at 62.0 tok/s greedy and 58.5 sampled, and sampled
  answers read normally. A C# sample throws `ValueError`, but the unmodified router does too at temperature 1.
- Depth 2 is no faster than depth 3 (61.7 against 60.6 tok/s greedy). Depth 4 did not finish starting on this machine
  (graph capture stalled), so it is untested.

## Results: the real RX 6800

The same eval and fidelity harnesses on the RX 6800 itself (16 GB, 38 GB of guest RAM, 24.7 GiB pinned host tier, disk
tier, resolved cache of 2,939 slots), each setting in a fresh server, greedy speed with the temperature 0.7 speed in the
raw logs. The plain baseline is `SPEC=0` (CUDA graphs on); MTP is depth 3 with sampled speculation.

| setting | plain tok/s | vs plain | chars reproduced | exact windows | MTP tok/s | vs plain baseline | chars reproduced | exact windows |
|---|---|---|---|---|---|---|---|---|
| no routing change | 29.5 | 1.00x | (reference) | (reference) | 34.6 | 1.17x | 0.947 | 0.894 |
| bias 0.8 | 33.5 | 1.14x | 0.861 | 0.719 | 45.8 | 1.55x | 0.864 | 0.747 |
| skip 0.08 | 33.6 | 1.14x | 0.875 | 0.756 | 45.9 | 1.56x | 0.894 | 0.794 |
| skip 0.10 | 35.1 | 1.19x | 0.857 | 0.734 | 48.2 | 1.63x | 0.849 | 0.725 |
| skip 0.12 | 36.0 | 1.22x | 0.842 | 0.703 | 50.1 | 1.70x | 0.829 | 0.691 |

- Every setting passes all the probes (16/16, 16/16, 16/16, 20/20). The baseline's own noise floor is about 0.93 / 0.89.
- The gains are smaller than on the emulated 6800 (+14 to +22% against +35 to +59%): the real card misses less at the
  same cache size, so there is less to remove. Skip 0.08 matches the speed of bias 0.8 with better fidelity, as before.
- MTP and skipping still compound: skip 0.12 with MTP is 1.70x the plain baseline, where MTP alone is 1.17x.
- This machine hung twice, once with MTP and bias 0.8 and once with MTP and skip 0.10: a GPU event never completed in
  the first small prefill after the MTP request, and the killed process stuck in uninterruptible sleep until the guest was
  reset. Both settings completed on a retry, the plain runs and two clean reboots were uneventful, and the cause is not
  identified (the passthrough configuration was being changed at the time).

## Prefill skipping: measured and dropped

Decode skipping reads fewer experts from disk. Prefill reads every routed expert that is not resident, so the same idea
was tried there: drop a route that carries less than a fraction of its token's total weight, but only when every route to
that expert in the chunk is dropped (dropping one token's route saves no read otherwise). Baseline prefill on the real
card is already 607 tok/s at about 2,000 tokens and 645 at about 8,000, with every passcode retrieved
(`benchmarks/route_skip_prefill.py`).

- A dry run counted what would be dropped in real 2,048-token chunks without changing the routing. Restricted to experts
  that would otherwise be read from disk, it dropped nothing at ratios 0.12, 0.20, 0.30 and 0.50 (presumably every
  disk-bound expert has a strong route from some token in a chunk that large; the reason was not isolated). An earlier
  live arm at 0.20 changed the summary text although its log showed no drops, and that was not explained either.
- Counting experts that are already resident as well, it dropped 26% of the expert visits at 0.12, 38% at 0.20 and 39% at
  0.30 and 0.50 in full chunks, but those are not disk reads, so it saves compute that prefill is not bound by.
- The bookkeeping alone, with nothing dropped, cost 17% of prefill speed (about 510 against 607 to 645 tok/s).
- Actually dropping crashed the server with a GPU memory fault: pointing a dropped route at its token's top expert
  repeats an expert id in that token's row, which the expert-sorted matmul layout does not allow.

With no disk reads to remove and a measurable cost, the feature was not kept.

## A long agent task: the backend upgrade

The probes and fidelity numbers above did not predict how an agent behaves over a long task, so each setting was also
run on the same job: Claude Code, with the local model behind it, upgrading a .NET backend (250 tests) to the latest
stable .NET and NuGet versions on a fresh clone, from the same starting commit. The server was the live configuration
(MTP depth 3, sampled speculation, 128k context, RX 6800) with only the routing setting changed; each run had a one hour
cap. Every run that finished was then checked in a clean clone: build, all 250 tests, `dotnet list package --outdated`.
Speed is the server's own `gen throughput` log, which reads lower than the benchmark client's timing (the same setting
reads 38 tok/s here and 46 to 48 in `route_skip_eval.py`).

| setting | runs | wall time | tool calls | thinking (chars) | output tokens | gen tok/s (median) |
|---|---|---|---|---|---|---|
| bias 0.8 (live default) | 2 | 27.2, 58.4 min | 72, 120 | 134k, 209k | 48k, 82k | 34.8, 36.9 |
| skip 0.12 | 2 | 32.9, 43.7 min | 94, 86 | 118k, 168k | 47k, 61k | 38.4, 39.2 |
| skip 0.12 + bias 0.1 | 1 | 24.6 min | 86 | 116k | 46k | 38.2 |
| skip 0.12 + bias 0.3 | 2 | 47.8, 26.8 min | 108, 77 | 229k, 112k | 80k, 43k | 37.7, 37.2 |
| skip 0.25 | 1 | hit the 60 min cap, no commit | 63 | 290k | | |
| skip 0.5 | 1 | 23.4 min | 62 | 178k | 56k | 40.8 |
| skip 1.0 | 1 | failed at 125 min | 70 | 733k | 257k | |

- **Every finished run passed the clean-clone check** (0 build errors, 250 of 250 tests, net10.0, CI and README moved to
  .NET 10). Differences were polish: a few runs left Keycloak on an older preview than the rest of the Aspire family or
  kept an obsolete Testcontainers constructor, and the bias 0.8 and skip 0.12 runs left three or four outdated lines
  that were genuine (previews, a package not on the feed, a Roslyn version the SDK cannot load).
- **Run-to-run noise is about a factor of two.** The same setting took 27 and 58 minutes (bias 0.8) and 33 and 44
  (skip 0.12). Single runs cannot rank anything closer than that, so the bias 0.1 and bias 0.3 differences are not
  evidence either way.
- **Bias did not reduce thinking** when stacked under skip 0.12: the means are 143k characters for skip 0.12 and 170k
  for skip 0.12 + bias 0.3, inside the noise.
- **Generation speed is the one repeatable number**: 38 to 39 tok/s for skip 0.12 against 35 to 37 for bias 0.8
  (about +8%), much less than the benchmark's gain because agent traffic is deep-context and speculates worse
  (acceptance about 0.63 against 0.8 on short prompts).
- **Skip 1.0 overthinks.** Its median thinking block was 8.8k characters against about 1k, and the run ended on the
  12,000-token output cap. It passed every probe and passed the fidelity run with 0.725 of the baseline's text. The
  probes were too easy to see it. Skip 0.25 also did not finish, and skip 0.5 did; single runs, so the boundary between
  0.12 and 1.0 is not located.
- The server log is overwritten at each restart. The skip 0.25 and 1.0 speeds are blank because their logs were lost
  before they were read; the skip 0.5 figure was read before its log was overwritten.

## Findings

- Where the cache misses, skipping is the better lever: more speed at equal fidelity, and the gap grows with the speed.
- It stays on the baseline's text up to about 15% more speed (skip 0.05) and keeps the probes whole up to 0.16.
- The first version was a dozen small torch ops per layer. It cost about 4 ms a token and made every arm slower than the
  baseline on the full cache (a threshold that dropped 0.1% of routes ran at 37.4 against 43.9 tok/s). The fused kernel
  brings that down to about 1 to 2% on the full cache (skip 0.05 ran 2% under the baseline there).
- Run-to-run speed noise is about 0.3 tok/s and greedy runs of the same setting are identical, but the machine drifts
  between sessions: after a restart the 6800-sized baseline measured 26.6 tok/s instead of 24.6. Compare arms within a
  session. The final code was re-measured that way: baseline 26.6, skip 0.10 at 42.4 tok/s (+59%) with the same
  dropped fraction (0.246), miss rate (0.078) and fidelity (0.859 / 0.738) as in the table.

## Not measured

- DeepSeek-V4.1 and GLM-5.3 (different routers, scaling and top-k), and a long agent task.
  Cache-aware dropping makes routing depend on cache state, so greedy output can differ between a verify batch and a
  plain step; fidelity above shows the effect is small next to the routing change itself.
- Fidelity covers eight prompts of code and arithmetic; the probes are elementary.
- MTP depth 4, and MTP on a card whose cache hardly misses (the full-cache rows above are plain decode).

## Reproduce

```bash
FT_ROUTE_SKIP=0.08 ft serve --model $MODEL --moe-strategy offload --moe-disk-tier --moe-cache-size 2939 ...
python benchmarks/route_skip_eval.py --label skip0.08 --out skip0.08.json --server-log serve.log --baseline base.json
python benchmarks/route_skip_fidelity.py --label base --out base_ref.json                       # on the baseline server
python benchmarks/route_skip_fidelity.py --label skip0.08 --out skip0.08_fid.json --reference base_ref.json
```
