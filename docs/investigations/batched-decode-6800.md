# Batched decode on the 6800 (2026-11-28)

Can the 6800's Flash-Next server decode two requests in one forward pass, and does that beat taking turns? Server:
the live hybrid (Coder dense + Q2_0 experts, offloaded with the disk tier), skip 0.1, 262k context, run with
`--max-running-requests 2 --cuda-graph-max-bs 2` against today's `1 / 1`.

**Method.** `bdec.py` (session scratchpad, not committed) streams two different coding prompts, either one after the
other or both at once. tok/s is decode only: (completion tokens - 1) / (last chunk - first chunk), so prefill and
queueing before the first token are left out. "Combined" adds the two requests' rates while both are decoding. Short
runs are at T=0 with 1,200 tokens out; long runs give each request ~22k tokens of real source (scheduler.py and
engine.py, 80 kB each) at T=0.6. Correctness is the 44-question QA set (greedy, thinking off) run as two concurrent
streams, one in order and one reversed, so nearly every question is answered inside a batch of 2.

## Results

| Setup | Context | One request | Two at once, each | Combined |
|---|---|---|---|---|
| MTP 3, batch 1 (live) | short | 55.8-58.2 | second waits ~23 s for the first | ~57 |
| MTP 3, batch 1 (live) | ~22k | 52.6-57.2 | | |
| plain, batch 1 | short | 46.1-46.7 | | 46 |
| plain, batch 2 | short | 46.2 | 38.3-42.0 | 77-80 |
| plain, batch 2 | ~22k | 44.4-44.6 | 37.0-37.3 | 74 |
| MTP 3, batch 2 | short | 50.9-57.9 | ~24 | ~48 |
| MTP 3, batch 2 | ~22k, both prompts prefilling | | 12.9 / 18.3 | ~31 |

- **Plain decode batches well:** 1.7x the throughput of one request with two different prompts, so expert-cache
  contention does not eat the gain. A server allowed 2 requests loses nothing when only one is running (46.2 against
  46.1).
- **MTP at batch 2 is slower than plain:** the verify and the chained draft steps replay CUDA graphs only for a single
  request (`can_replay_verify` and `can_replay_chain` in `engine/graph.py` require `spec.num_reqs == 1`). With two
  requests both run eagerly.
- **Correctness:** QA 43/44 on both streams, at plain batch 2 and at MTP batch 2. Batch 1 also scores 43/44, and the
  miss is the same question ("necessary" spelled backwards).
- **Greedy output does not repeat run to run, even at batch 1:** two batch-1 runs of the same prompt share only about
  300 characters. So matching outputs cannot check batching; the QA set does. The Rust prompt falls into a "std::map"
  loop at T=0 at batch 1 and batch 2 alike, and the loop stop cuts some runs short.
- **Prefill stalls the other request:** in the last row both 22k-token prompts were prefilling (a fresh server has no
  cached prefix), and the first request's decode waited out the second's ~30 s prefill. The plain batch-2 long runs had
  cached prompts, so they do not include this. Real agents prefill each turn's new tool output, typically hundreds to
  a few thousand tokens, so some stall per turn is real.

## Compared with the two-agent attempts of 2026-11-21

Then, two agents took turns on a batch-1 server: about 17 tok/s each on model time and about 29 combined, below one
agent alone (pi-attempts.md, "One agent per card"). Real batching of plain decode gives 37-42 each and 74-80 combined.

## MTP graphs for two requests (aa3b608b)

`GraphRunner` now captures the verify for 1..B requests at every draft depth, as `(k + 1) * B` step-major rows. The
scheduler gives the request at batch position `i` the snapshot slots `spec_slot(i * K + s)`, which depend only on
position, so they stay baked in. It also captures a chained draft step for each B. The engine sets B to
`min(--max-running-requests, --cuda-graph-max-bs)`, so a batch-1 server captures what it did before. GPU tests: 154
passed on the 6800 tree, with the same 14 old `test_draft_head` / `test_ngram` failures as the live tree.

With graphs, a wide verify still costs more than its extra drafts win, so the best depth depends on the batch size.
`FREETOKEN_SPEC_DEPTH_BY_BATCH` (opt-in) caps the depth per batch size: `3,1` gives a lone request depth 3 and two
requests depth 1.

Two requests at once, combined decode tok/s. Only runs where both requests produced 1,000+ tokens are shown; in the
others one request stopped early, which inflates the sum.

| Setup | Short prompts | ~22k context |
|---|---|---|
| plain decode | 77.0 | 74.0-74.5 |
| MTP 3, eager (before) | 48.2 | 31 |
| MTP 3, graphs | 76.7 | 61.3-63.2 |
| MTP 2, graphs | 78.4 | 66.2-67.6 |
| MTP 1, graphs | 83.7 | 75.2-76.0 |
| depth by batch `3,1` | (= MTP 1 at batch 2) | 73.2-74.4 |

- **One request alone** on the `3,1` server decodes at 50.9-57.6 tok/s at short context and 51-52 at ~22k, the same
  as today's batch-1 server.
- **Correctness:** QA 43/44 on two concurrent streams at every setting (the usual miss).
- **Against today:** the best setting is `--max-running-requests 2 --cuda-graph-max-bs 2` with
  `FREETOKEN_SPEC_DEPTH_BY_BATCH=3,1`. A lone request runs at today's speed, and two requests get about 84 combined
  (short) or 74 (~22k) instead of taking turns at about 57.
- **The gain from MTP at batch 2 is small:** about +9% over plain decode at short context and about +2% at ~22k,
  against +24% at batch 1. A verify of 2 x 2 rows reads more experts and does more attention than 2 plain rows.
- **What is left on the table:** the GDN verify runs its per-step loop at batch 2, because the fused verify kernel is
  one-request only (`gdn.py`, `_verify_fused`). Fixed below.

## Live default (2026-11-28)

The 6800 server now runs `--max-running-requests 2 --cuda-graph-max-bs 2` with `FREETOKEN_SPEC_DEPTH_BY_BATCH=3,1`
(`fn-lan-serve.sh` defaults; `RUNNING=1 DEPTH_BY_BATCH=` gives the old setup). Durable prefixes used to refuse more than
one running request. Nothing in them depended on it: each request exports its own pages and state slot, and a restore
writes into newly allocated pages. The one gap was the exact-routing switch for a seed prefill, which only looked at
the first request of a prefill batch, so it now covers any seed in the batch. All six prefixes saved and restored at
batch 2. Smoke test on the live server: one request 50-59 tok/s, QA 43/44 on both concurrent streams.

## Fused GDN verify for several requests

`_verify_fused` now takes any number of requests and also absorbs the last row. It does one conv update over each
request's `k + 1` rows. It then runs one varlen recurrence over all rows, writing the state after each of the first `k`
rows into that request's snapshot slots (`intermediate_steps=k`, a new kernel argument) and the final state into the
live slot. The second decode kernel for row `k`, and its read and write of the state, are gone. Request `i`'s snapshots
start at `snap_slots[0][i]`, read on the device, so the layer needs no host-side slot stride and stays graph-safe.

One Flash-Next GDN layer (16 key heads, 48 value heads, dim 128, fp16), CUDA-graph replay, µs per layer (36 GDN layers
per step):

| Requests x depth | stepwise | fused, B=1 only (before) | fused, tail merged |
|---|---|---|---|
| 1 x 1 | 65.5 | 65.7 | 45.7 |
| 1 x 3 (today's batch-1 verify) | 150.9 | 67.4 | 52.2 |
| 2 x 1 (the `3,1` batch-2 verify) | 121.8 | (stepwise) | 77.0 |
| 2 x 2 | 197.1 | | 87.3 |
| 2 x 3 | 289.9 | | 92.3 |

So the batch-1 verify saves ~0.55 ms per step, and the batch-2 depth-1 verify ~1.6 ms. End to end on the server, two
requests at once at ~22k context, combined decode tok/s:

| batch-2 depth | stepwise GDN | fused | fused, tail merged |
|---|---|---|---|
| 1 (`3,1`) | 73.2-74.4 | 75.0-76.3 | 77.0-77.5 |
| 2 (`3,2`) | 66.2-67.6 | 68.0-70.5 | |
| 3 (`3,3`) | 61.3-63.2 | 69.8-70.2 | |

The fused verify lifts depth 3 at batch 2 by ~13%, but depth 1 still wins, so `3,1` stays. Live on the 6800 since 2026-11-28. Short prompts with merged
tail: 79-85 combined, a lone request 50-58. QA 43/44 on both concurrent streams. GPU tests: `test_gdn_verify.py` covers
1-3 requests and verifies shallower than the slot stride; the only other failures are the known
`test_ngram`/`test_draft_head` ones and 48 `test_fusion_gdn` tail cases that fail the same way in the live tree.

## Next

1. A real two-agent attempts run on the `3,1` server. It measures prefill stalls (one agent's new tool output
   prefilling while the other decodes) and model-time tok/s per agent, against one agent at about 42-45.
