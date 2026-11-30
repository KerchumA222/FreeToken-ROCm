The 60 us finish kernel was scalarization, not lanes redoing shared work: the comb block of the 24 gate logits existed only as four
renamed windows, each a small static axis the code generator unrolls, so every Sinkhorn step was emitted once per element (2,481
lines, 174 loads, 32 exponentials). Three changes, all general:

- **`unflatten`** (IR op): one axis read as two, row-major. The comb window is now the `[4, 4]` it is, as in the separate gates graph.
- **The finish kernel's program axis** is the innermost axis of its largest store (the gate matrix's columns), not the first 4-wide
  axis it met (the pre gates beside it, which left both matrix axes unrolled). 457 lines, 35 loads, 4 exponentials.
- **Deterministic axis choice in row kernels.** Ties between equal axes were broken by set order, which follows Python's string
  hashing and so differs per process: the same graph compiled to a 430-line or a 1,137-line kernel, 5.1 or 22.6 us, under a
  different tuning key, depending on the run (found when the separate gates kernel timed 4x slower in one process). Ties now go to
  the innermost axis of the largest store. Every model kernel's key was checked stable across eight hash seeds, and Flash-Next's
  tuned boundary kernels keep their keys.

Result (`benchmarks/fusion_dsv41_mhc.py`, eight cold layers): the boundary and its gates as one graph with split-K, three kernels
(streams, statistic, layer input, norm and q8 blocks; partial gate sums; their sum and the gate math), 19.7 / 19.3 / 18.9 / 18.9 us at
2 / 4 / 8 / 16 splits against 19.4 us for the hand kernels, gates within 2.4e-7 of the hand path and the norm bit-identical. Parity:
the compiler now builds this boundary, Sinkhorn included, as fast as the hand kernels from the formula. It is not wired into the model
(0.5 us a boundary is 0.04 ms a step).

## Follow-up validation

The automatic DeepSeek benchmark is available through
`benchmarks/fusion_dsv41_mhc.py --auto-select`. On the RX 7900 XTX it
validated all three split-K candidates against the graph reference. The
candidate medians in their least favorable runs were 27.12, 27.04 and
27.35 us for 4, 8 and 16 splits, versus 17.70-17.76 us for the paired hand
path. A new process with `--auto-select --prepare-only` retained the saved
fallback. These timings describe the XTX's automatic search with 64 calls
per captured graph. The earlier RX 6800 result used a different GPU and
timing protocol.

`python benchmarks/qsa_prefill_crossover.py --rows 256 512 --contexts 4096 10624`
compares warmed sparse and tiled prefill on identical synthetic TurboQuant
K/V and indices. Seven alternating timing pairs include host dispatch and
synchronization. All 16 cases passed output parity. At 4,096 context the
tiled path was 3.88-8.19x faster. At 10,624 the tiled path was 5.56-7.71x
faster for sliding selections and close to sparse for scattered selections
(0.98-1.14x). The tiled path can use its internal sparse fallback. The
synthetic sweep motivates checking the page-union distribution on actual
prompts before changing the serving selector. Raw timings and per-tile page
counts are in [qsa-prefill-crossover-7900.jsonl](qsa-prefill-crossover-7900.jsonl).

For the RX 6800 small-GEMV A/B, make a baseline copy of `fusion/tuned.json`
with the keys from `levers-round-2-small-gemv-tuning.json` removed. Use
`FT_FUSION_TUNED` to point each arm at its table and
`SAMPLED_SEEDS=1234,2345,3456` to pair seeds across arms. Run with MTP depth
3 on an isolated benchmark server. `FIDELITY=4` adds matched text-prefix
windows with verify counters. The results include per-request integer
counters, accepted drafts by position and a prompt-clustered bootstrap
interval for sampled throughput relative to the first arm.

Completed RX 6800 A/B with the deployed Flash-Next Coder IQ1_M configuration,
MTP depth 3, shortlist `top65536+16384`, route skip 0.12, and 131,072 reserved
KV tokens. The baseline used the deployed table with exactly the 21 small-GEMV
entries removed. One warmed server per arm ran the same 16 greedy requests and
48 sampled requests at temperature 0.7, 200 generated tokens each. The
instrumentation recorded exact verify counters at request completion. The
baseline ran first, so the prompt bootstrap interval does not account for
effects of server order.

| metric | entries off | entries on |
|---|---:|---:|
| Greedy tok/s | 59.42 | 58.40 |
| Estimated greedy ms/verify step | 50.25 | 50.57 |
| Greedy draft acceptance | 66.51% | 65.48% |
| Sampled tok/s, seed 1234 | 57.85 | 55.73 |
| Sampled tok/s, seed 2345 | 52.38 | 56.56 |
| Sampled tok/s, seed 3456 | 53.88 | 55.19 |
| Sampled tok/s, pooled mean | 54.71 | 55.83 |
| Sampled draft acceptance | 60.35% | 61.17% |
| QA | 20/20 | 20/20 |
| Exact replay windows against baseline text | 22/32 | 21/32 |

The prior sampled slowdown repeated at seed 1234. Across all seeds the
average paired relative change was +2.66% with a prompt-clustered 95%
bootstrap interval of -1.65% to +8.69%. One prompt averaged +35.0% and the
median prompt averaged -1.66%. Excluding the largest positive prompt changed
the paired mean to +0.50%. These results leave the sampled throughput effect
uncertain. The 32 replay windows restart from baseline text prefixes and
measure downstream text agreement and aggregate draft acceptance. They do
not identify the first divergent draft token.

[Per-request measurements and replay results](levers-round-2-small-gemv-sampled-ab-6800.json).
