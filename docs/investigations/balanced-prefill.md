# Balanced prefill chunk scheduling (negative)

**Decision:** no scheduler change. The direct same-number-of-chunks A/B found no
repeatable end-to-end improvement from dividing each prompt into nearly equal chunks.
The 7,148- and 7,782-token cases were slower with the balanced cap. The 14,191-token
case was effectively tied, and a moderately longer 15,607-token tail was about 2% faster,
inside the observed two-sample spread. Keep the existing full-chunk-plus-tail schedule.

## Question and reference algorithm

Avalon's pinned source at `/tmp/avalon-review`, commit
`1367e118c73d24e103c8418a2d319f254dac1fa1`, balances a span `r` over
`k = ceil(r / min(n_batch, n_ubatch))` batches, then uses a batch size of `ceil(r / k)`.
The rule appears in `tools/server/server-context.cpp` around lines 4045-4055. Its
comment describes a short final ubatch that can cost nearly as much as a full one when
expert prefetch runs for every ubatch.

The earlier FreeToken experiment did not test this directly: requesting a 3,520-token
cap for a 7,146-token prompt changed its layout from two chunks to three. This follow-up
compares the existing schedule with aligned caps that keep the same chunk count and
redistribute tokens approximately evenly.

## Method

Measured 2026-10-30 EDT on the RX 6800 (`gfx1030`), AMD Ryzen 9 3900X, Linux
7.0.0-38-generic, AMD SMI 26.2.1, ROCm 7.14.1 userspace, Python 3.12.14, PyTorch
2.11.0+rocm7.14.1. The model was the production
`Qwen3.8-Flash-Next-GSQ-RCO-Coder` IQ1_M GGUF, first shard
`~/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf`.
The local repository was at `4e64747`; the remote mirror's `prefill.py` SHA-256 matched
the workspace (`f7ae341af4067f4aaad4caf57a1f738ab6d238bf703045c7ff5bd702cb5b752d`).

Each arm ran on a fresh server, serially. The GPU was checked before each run; it had
0% activity and 16 MB used VRAM while idle. Only the server started by the helper was
stopped. A final process and GPU check found no FreeToken server and the GPU idle.
Each arm used two timed requests. Arms used the same stable nonce prefix per prompt size,
so each run index sent the exact same prompt text and token IDs in baseline and candidate.
Arm order alternated across prompt sizes: baseline/candidate, candidate/baseline,
baseline/candidate, candidate/baseline.

All arms shared this configuration:

- model and MTP draft model as listed above; `--moe-backend offload`, disk PLE backend;
- 9,500 host expert slots, packed host and GPU tiers, prewarm enabled;
- memory ratio 0.96; 131,072 requested KV reservation and max sequence length;
- TurboQuant 4-bit KV; one running request; graph max batch size 1;
- MTP with 3 draft tokens and fixed depth (`FT_SPEC_ADAPT=0`); prefill route bias 0;
- one warm-up request, then completions with `max_tokens=1`; prompt-cache nonces fixed
  across the arms.

The baseline requested the default 8,192-token cap and resolved to a 7,040-token fit cap.
The candidate caps were the next 64-token aligned values at or above `ceil(prompt/k)`:
3,584, 3,904, 4,736, and 5,248. The logs confirmed these fit caps and that both arms
used the same `k` for each prompt. The 64-token alignment preserved the cache page
boundary.

The activation cap did not materially change cache allocation. Every arm resolved to
9,500 host slots (23.42 GiB; 77.3% of the 30.47 GiB expert set), 3,113 GPU expert slots
(65 per layer, from 2,397 widest slots), and 131,136 KV tokens (1.78 GiB). Available
activation headroom after probing was 1,582-1,588 MiB. Since the slot and KV budgets were
unchanged, a test-only scheduling override to preserve allocation was unnecessary.

The temporary `/tmp/balanced-prefill-direct.sh` was made from `/tmp/prefill-arm.sh` by
allowing `NONCE_PREFIX` to override its generated nonce. Exact setup and arm commands
(each arm was preceded by the idle check shown below):

```bash
cp /tmp/prefill-arm.sh /tmp/balanced-prefill-direct.sh
sed -i 's/--nonce-prefix "$label-$(date +%s)"/--nonce-prefix "${NONCE_PREFIX:-$label-$(date +%s)}"/' /tmp/balanced-prefill-direct.sh
chmod +x /tmp/balanced-prefill-direct.sh

# Before each arm:
amd-smi metric --usage --mem-usage --json
ps -C python -o args= | grep -q '[f]reetoken.cli serve' && exit 2

# Shared arm environment; append EXTRA_ARGS only for candidate arms.
LENGTHS=<approximate-length> RUNS=2 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 \
  PYTHONSAFEPATH=1 NONCE_PREFIX=<prompt-prefix> \
  /tmp/balanced-prefill-direct.sh <label>

LENGTHS=6400 RUNS=2 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 PYTHONSAFEPATH=1 NONCE_PREFIX=balanced-direct-7146 /tmp/balanced-prefill-direct.sh balanced-direct-7146-a1
LENGTHS=6400 RUNS=2 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 PYTHONSAFEPATH=1 NONCE_PREFIX=balanced-direct-7146 EXTRA_ARGS="--max-extend-length 3584" /tmp/balanced-prefill-direct.sh balanced-direct-7146-b1

LENGTHS=7000 RUNS=2 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 PYTHONSAFEPATH=1 NONCE_PREFIX=balanced-direct-7780 EXTRA_ARGS="--max-extend-length 3904" /tmp/balanced-prefill-direct.sh balanced-direct-7780-b1
LENGTHS=7000 RUNS=2 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 PYTHONSAFEPATH=1 NONCE_PREFIX=balanced-direct-7780 /tmp/balanced-prefill-direct.sh balanced-direct-7780-a1

LENGTHS=12700 RUNS=2 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 PYTHONSAFEPATH=1 NONCE_PREFIX=balanced-direct-14188 /tmp/balanced-prefill-direct.sh balanced-direct-14188-a1
LENGTHS=12700 RUNS=2 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 PYTHONSAFEPATH=1 NONCE_PREFIX=balanced-direct-14188 EXTRA_ARGS="--max-extend-length 4736" /tmp/balanced-prefill-direct.sh balanced-direct-14188-b1

LENGTHS=14000 RUNS=2 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 PYTHONSAFEPATH=1 NONCE_PREFIX=balanced-direct-15604 EXTRA_ARGS="--max-extend-length 5248" /tmp/balanced-prefill-direct.sh balanced-direct-15604-b1
LENGTHS=14000 RUNS=2 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 PYTHONSAFEPATH=1 NONCE_PREFIX=balanced-direct-15604 /tmp/balanced-prefill-direct.sh balanced-direct-15604-a1
```

## Results

Actual prompt sizes and chunk lengths below come from the request usage counts and
`Prefill batch` entries in the server logs. Timings are end-to-end request wall seconds;
each arm has two samples, matched by run index and nonce. The range is the observed
sample range, not a confidence interval. Percent difference is based on the two-sample
median (`candidate / baseline - 1`).

| Actual prompt tokens | Chunks, baseline | Chunks, balanced cap | Baseline samples (s) | Candidate samples (s) | Median change |
|---:|---|---|---|---|---:|
| 7,148 | 7,040 + 108 | 3,584 + 3,564 | 14.343, 14.372 | 16.963, 16.937 | +18.1% |
| 7,782 | 7,040 + 742 | 3,904 + 3,878 | 16.976, 16.537 | 18.345, 17.850 | +8.0% |
| 14,191 | 7,040 + 7,040 + 111 | 4,736 + 4,736 + 4,719 | 28.304, 27.588 | 28.482, 28.416 | +1.8% |
| 15,607 | 7,040 + 7,040 + 1,527 | 5,248 + 5,248 + 5,111 | 31.677, 31.115 | 30.556, 30.978 | -2.0% |

The paired per-run time differences were +2.620/+2.565 s, +1.369/+1.313 s,
+0.178/+0.828 s, and -1.121/-0.137 s, respectively. Thus the first two comparisons
are consistently slower with balancing, the near-short-tail three-chunk case is close,
and the longer-tail case has mixed small improvements. Two samples per arm leave broad
uncertainty; the 1.8% and -2.0% medians are not persuasive evidence of a speedup. Even
where the measured cap changes wall time, this is a cap/scheduling effect under otherwise
matched allocations, not a changed cache budget.

All responses had an empty completion string. The identical empty output hashes are not
a correctness comparison, and no logits or generated token were available.

Raw request JSON and server logs remain on the host:

- `/tmp/ft-pack-bench/prefill-balanced-direct-{7146,7780,14188,15604}-{a1,b1}.{json,server.log}`

## Conclusion and limits

The same-count A/B directly addresses the earlier chunk-count confound. It does not show
an end-to-end gain from balanced splits on this model and machine, so no opt-in scheduler
candidate or scheduling tests were added. The previously measured half-cap slowdown is
still not evidence about same-count balancing; it used extra chunks and is not used for
this conclusion.

This is one RX 6800, one production model, four prompt lengths, and two samples per arm.
It does not establish behavior for other models, cache backends, multi-request fairness,
or numerical correctness. The two longer prompt pairs suggest that balance may approach
parity as the short tail gets larger, but more repetitions would be needed to distinguish
that from run-to-run variation.

No code changed, no tests or correctness claims were made, and no commit was created.

**INVESTIGATION COMPLETE: equal-count-prefill.**
