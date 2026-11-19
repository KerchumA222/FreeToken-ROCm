# MTP draft prefill KV-only investigation

**Status: measured; no implementation.** The draft head runs for every row in a
prefill chunk, while the scheduler uses only each request's final prefill draft to
seed speculation. An eager RX 6800 profile attributed 639 ms of GPU time to the
full-row draft-head call on a 7,680-row chunk. The maximum direct saving is modest
relative to the target forward, and the current batch API does not provide a safe
way to run the KV refresh on preceding rows and the full head on only each request's
final row. Runtime behavior is unchanged; no speedup or parity claim is made.

## Source comparison

Avalon's `src/models/qwen4exp.cpp` (commit
`1367e118c73d24e103c8418a2d319f254dac1fa1`, around lines 742-782) selects its
KV-only path when there are no output rows and the prompt has more than eight
tokens. It runs the MTP layer's attention to write KV/indexer state, then returns
before the remaining attention result, FFN, and output head work.

FreeToken currently takes a different path. `Scheduler._prepare_batch` sets
`capture_hidden=True` whenever MTP is active, including prefill. In
`Engine.forward_batch`, that sends every non-verify prefill forward to
`_draft_tokens`. For each request, `_draft_tokens` forms the one-token-shifted input
across its full extent (using the next prompt token for interior rows and the
sampled target token for its final row), then runs the MTP head and LM head over
all those rows. The scheduler only uses `draft_last_rows[i]` to seed each request's
first speculative round; other prefill draft rows are not consumed.

`Qwen4ExpMTPHead.refresh_kv` is already available for decode rows when speculation
is skipped. It computes the head's normalization/projection and attention input,
then calls the draft self-attention layer to update KV and QSA index keys, without
running the attention output path, FFN/MoE, or LM head.

## RX 6800 measurement

Measured on the bench host on 2026-10-30 (host logs crossed midnight), using the
RX 6800 (`gfx1030`), ROCm 7.14 userspace, Python 3.12, PyTorch 2.11, in the 39 GiB
guest. The model was the pruned 256-expert, 48-layer Qwen3.8 Flash-Next Coder
IQ1_M GGUF and its 3-token MTP sidecar. This is the tuned pinned/packed recipe:

- `FT_TIER_PACK=1`, `FT_GPU_PACK=1`, `FT_TIER_PREWARM=1`
- 9,500 host slots, `--memory-ratio 0.96`
- `--kv-cache-dtype turboquant_4bit_nc`, 131,072 reserved KV tokens and max sequence length
- `FT_ROUTE_BIAS=0.8`, `FT_ROUTE_BIAS_PREFILL=0`
- `FT_SPEC_DEPTH=3`, `FT_SPEC_ADAPT=0`, `--speculative-draft-tokens 3`
- QSA prefill opt-in unset (`FT_QSA_PREFILL_SINGLE_STAGE` not set)
- Eager profiling with `--cuda-graph-max-bs 0`

The profile harness requested 8,000 tokens and reported 8,946 actual prompt tokens.
The captured forward was the first measured prefill chunk after the harness warm
request. The profile's self CUDA total was 14.148 s and self CPU total was 13.702 s.
A temporary `torch.profiler.record_function("mtp_draft_tokens")` around the existing
`_draft_tokens` call, restored automatically when the remote command exited, gave:

| Profile range | CPU duration | GPU duration |
|---|---:|---:|
| Full `_draft_tokens` call, all rows in the profiled chunk | 623.586 ms | 639.434 ms |

The GPU range is about 4.5% of the profile's summed CUDA time. It includes the
head's projection, attention, FFN/MoE, mixer, and LM head for every row. The
KV-only implementation would still pay for projection and attention/index writes;
639 ms is therefore an upper bound on removable work, not an estimated saving.
The profiler run's end-to-end request took 31.45 s in eager mode. That wall time
has profiler and graph-disable overhead and is not comparable to the cold-prefill
table in [`flash-next-prefill.md`](flash-next-prefill.md).

Artifacts remain on the bench host:

- `/tmp/ft-pack-bench/mtp-kv-draft-attributed.txt`
- `/tmp/ft-pack-bench/mtp-kv-draft-attributed.txt.trace.json`
- `/tmp/ft-pack-bench/prefill-mtp-kv-draft-attributed.server.log`
- The untimed-attribution kernel report and stack-enabled trace are
  `/tmp/ft-pack-bench/mtp-kv-draft-prefill.txt[.trace.json]` and
  `/tmp/ft-pack-bench/mtp-kv-draft-prefill-stack.txt[.trace.json]`.

The first attempt failed before prefill because the checkout's root-level legacy
`freetoken/` package shadowed `python/freetoken/` and could not import `_ple_store`.
The extension already existed in the current package. Retrying with
`PYTHONSAFEPATH=1` selected the current package; no checkout files were changed to
fix the path. The temporary profiler label was restored, and the post-run process
check found no serving or benchmark process.

The reproduction command for the directly attributed profile was:

```bash
ssh 192.168.1.61 'pgrep -af "[f]reetoken.cli serve|[b]ench_"'
ssh 192.168.1.61 'PYTHONSAFEPATH=1 FT_PROFILE_PHASE=prefill FT_PROFILE_DECODE=1,1,/tmp/ft-pack-bench/mtp-kv-draft-attributed.txt FT_PROFILE_TRACE=1 FT_PROFILE_SHAPES=1 FT_PROFILE_ROWS=100 GRAPH_BS=0 LENGTHS="8000" RUNS=1 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 /tmp/prefill-arm.sh mtp-kv-draft-attributed'
ssh 192.168.1.61 'pgrep -af "[f]reetoken.cli serve|[b]ench_"'
```

For attribution, the remote `python/freetoken/engine/engine.py` was backed up,
temporarily wrapped at the `_draft_tokens` call with the `record_function` label
above, and restored by an exit trap. The command used the same environment and
harness settings as shown; the host was checked idle before each GPU workload and
the runs were serial.

## Correctness constraints and implementation assessment

A KV-only pass over all rows would avoid computing discarded draft outputs, but the
final row's draft is required to seed the first speculative round. A safe selective
design would refresh the preceding rows, then run the normal head and LM head on
the final row of each request using that request's sampled target token. The current
refresh/head methods consume the live batch's row-aligned positions, write locations,
and attention metadata; there is no supported subset operation to retain the right
query ranges, per-request offsets, page-table rows, and QSA index destinations for
different final rows in a variable-length batch.

Refreshing the full chunk and then recomputing its final rows is not an established
substitute: it rewrites KV and index state, and the repository has no test showing
that a repeated write preserves QSA ordering or cache state. Building a subset batch
would also need explicit handling for prefix-cache continuation and chunk boundaries.
The existing single-request Avalon early return does not establish those FreeToken
batch and cache semantics.

The measured ceiling is about 4.5% of summed CUDA time for this chunk, before
subtracting the work that `refresh_kv` must retain. That does not justify adding an
untested row-selection and metadata path in this investigation. No implementation,
output comparison, acceptance comparison, or matched interleaved end-to-end A/B was
performed. No tests were run; no test was added because runtime behavior was not
changed. Existing cold-prefill numbers in `flash-next-prefill.md` are separate prior
arms and do not measure this change.

## Outcome

The opportunity is measurable but bounded: the current MTP draft call took 639 ms
of GPU time for a 7,680-row prefill chunk, about 4.5% of that forward's summed CUDA
time. Since KV/index updates must remain and the selective final-row metadata path
has not been established, leave runtime behavior unchanged. This investigation
does not claim an end-to-end speedup, output parity, or acceptance parity.
