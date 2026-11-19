# Avalon-inspired GDN and QSA fusion investigation

Investigated 2026-10-30/31 on the RX 6800 (`gfx1030`), ROCm 7.14.1,
PyTorch 2.11.0, Python 3.12, and Triton 3.8.0. The local worktree already had
unrelated staged/unstaged edits; those were left untouched. No commit was made.

## Result

The remaining concrete GDN sequence is in speculative verify. For each Qwen4Exp
GDN layer, FreeToken gathers the pre-verify conv window, runs the multi-row causal
conv, then builds every per-row rollback window with a Python `torch.cat` loop and
copies the results into `LinearStatePool.spec_conv`. At the target verify shape
(one request, four rows, 10,240 conv channels, kernel width 4), a bounded Triton
prototype writes those rollback windows from the conv kernel's rolling values.

The fused path is on by default; `FT_GDN_VERIFY_FUSED_CONV=0` selects the previous
implementation. It only applies on HIP for kernel width 4 and 2-4 verify rows; the
previous implementation is the fallback elsewhere. Ordinary one-row decode is unchanged.
See "Recipe re-run" below for the end-to-end numbers that justified the default.

## Avalon comparison and FreeToken paths

Avalon was fetched on the bench host to `/tmp/avalon-review` and checked out at
`1367e118c73d24e103c8418a2d319f254dac1fa1`.

- Avalon absorbs the GDN recurrent-state gather into the recurrence in
  `ggml-cuda/ggml-cuda.cu` (`ggml_cuda_gdn_absorbs_gather`) and fuses cached conv
  construction/state writes in `ggml_cuda_match_conv_cached` /
  `ggml_cuda_op_ssm_conv_cached`. Its verify snapshot-copy fusions are registered
  beside the GDN graph fusion at the same file's `ggml_cuda_try_fuse` path.
- Avalon QSA selection fusion combines top-k/gather/concat work in
  `ggml-cuda/qsa-select.cu` (`ggml_cuda_try_fuse_qsa_select_pooled` and
  `ggml_cuda_try_fuse_qsa_select_rows`). Avalon also fuses QSA index-key
  `RMS_NORM -> MUL -> ROPE -> SET_ROWS` into its Q8_0 cache store in
  `ggml-cuda/ggml-cuda.cu` (the RMS/rope/set-rows fusion path) and
  `ggml-cuda/idx-key-body.cuh` (`set_rows_q8_body`).
- FreeToken already avoids an external GDN state gather on ordinary decode: the
  fused FLA update reads and writes state by slot. The remaining verify sequence
  is `Qwen3_5GatedDeltaNet._verify`, also used by `Qwen4ExpGatedDeltaNet`, when
  `batch.spec_uniform_rows` is set and the state pool has speculative buffers.
- FreeToken QSA still updates index state as
  `qsa_compress_groups -> qsa_index_norm_rope -> qsa_store_rows` in
  `attention/qsa_sparse.py`. Combining compression and norm/rope is plausible, but
  ring rows must be read before the current request overwrites them; a single-pass
  compression/store fusion needs an explicit ordering design. FreeToken's
  `qsa_index_norm_rope` already performs RMS norm, rope, and the compressed-key cache
  write in one Triton kernel; Avalon therefore does not expose a clear remaining
  store-only win on this path. The prior compressed block attention experiment already
  removes index expansion for attention, so that was not repeated here.

## HIP graph microbenchmark

The benchmark uses the Qwen3.8 3:1 GDN geometry documented in
`tests/models/qwen4_exp/test_gdn.py`: 16 key heads, 48 value heads, and 128-wide
heads give `conv_dim = 2 * 16 * 128 + 48 * 128 = 10,240`. It includes every
input/output of the conv/snapshot sub-sequence: non-contiguous `[1, 10,240, 4]`
BF16 input, BF16 `[10,240, 4]` weights, indexed conv state, conv output, updated
live state, and all three rollback snapshots. The
baseline includes `index_select`, conv/state update, three `cat` operations, three
snapshot copies, and their temporary tensors. The fused arm includes the same conv
output and final state plus in-kernel writes of all snapshots.

| HIP graph path | Samples (us per verify) | Median |
|---|---|---:|
| Current one-row conv decode | 7.761, 7.455, 7.713, 7.532, 7.797, 7.452, 7.575 | 7.575 |
| Current four-row verify conv + snapshots | 35.775, 35.648, 35.573, 35.562, 35.548, 35.455, 35.567 | 35.567 |
| Fused four-row verify conv + snapshots | 8.521, 8.573, 8.558, 8.780, 8.765, 8.584, 8.487 | 8.573 |

These are medians of seven interleaved trials, each timing 100 graph replays. The
fused sequence is 4.15x faster than the current snapshot sequence in this isolated
operator benchmark. Output, final conv state, and every rollback snapshot matched
bit-for-bit. This is a grouped-operation graph measurement, not a whole-model
critical-path or throughput result.

The earlier `rocprofv3` graph attempt described in
`flash-next-decode-timeline.md` produced repeated child-process signal-6 errors; its
pftrace completeness could not be checked and no trace parser was available. This
run therefore used bounded HIP graph replay and event timing rather than treating
that trace as usable evidence.

## State and rollback correctness

The focused ROCm test covers variable batch sizes 1/2/3 and verify rows 2/3/4. It
uses non-monotonic cache slots, compares output/final state/all snapshots against
the current path exactly, then calls `LinearStatePool.restore_spec` at every saved
step and checks that each request restores its own conv window. This exercises the
snapshot order used by partial-accept rollback. The recurrent speculative snapshots
remain written by the existing FLA verify kernel and are not changed by this
prototype.

```text
pytest -q --import-mode=importlib tests/models/qwen4_exp/test_gdn_verify_fusion.py
9 passed in 3.93s
```

## Real-model A/B and limits

The original no-graph serving attempts did not run the desired verify route. The
scheduler serves depth-3 verify batches through captured
`(batch=1, rows/request=2, 3, 4)` graphs. With `FREETOKEN_DISK_TIER_GRAPH=1`, startup
logs list all nine captures (rows 2/3/4 crossed with three chain values), and
runtime summaries show only `k=3` rounds. The earlier k=0-only outputs are not
evidence about this path. A no-graph probe completed decode tokens but produced no
`_commit_verified` calls.

A temporary `sitecustomize.py` probe wrapped Qwen4Exp `_verify` and
`Scheduler._commit_verified`, writing counts directly to a file without console
logging, timers, or synchronization in the measured A/B. In the opt-in graph-capture
diagnostic, `_verify` reached the eligible HIP/kernel-width-4/2-4-row gate 216 times
for each of rows 2, 3, and 4. The selected branch passes the speculative snapshot
tensor to `causal_conv1d_decode`, whose Triton launch sets `HAS_SPEC_SNAPSHOTS=True`;
the fallback branch does the prior-state gather and cat loop. This establishes that
the opt-in branch was selected while the row-2/3/4 graphs were captured. During that
diagnostic's scheduler commits there were 39 verify rounds: 5 row-2 rounds accepted
5 drafts total, and 34 row-4 rounds accepted 78 drafts total. Row-4 acceptance was
3 drafts in 20 rounds, 2 in 7, 1 in 4, and 0 in 3. This short instrumented request
proves both accepts and rejections; its counters include warmup plus diagnostic
decode and are not performance data. Row-3 graph capture was observed, but this
short request had no row-3 runtime commit.

Clean, uninstrumented A/B runs used the requested
`Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M` target and MTP sidecar, packed/prewarmed
host experts (`FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1`), 9,500 host slots,
128k TurboQuant KV reservation, graph batch size 1, decode route bias 0.8, prefill
bias 0, greedy sampling, fixed depth 3, and the same 96-token AIME25 prompt. Four
fresh servers ran in interleaved order baseline, opt-in, baseline, opt-in. Each arm
had three measured repeats of the same prompt/configuration after its warmup
request. `FT_GDN_VERIFY_FUSED_CONV` was 0 for baseline and 1 for opt-in; other flags
and source/build were held constant.

Each server summary reported exactly 98 depth-3 verify rounds and `3.22 tok/round`
(committed tokens, rounded to two decimals), with zero rounds at depths 0/1/2. Both
arms therefore had live verify work and about 2.22 accepted drafts per round
(approximately 218 accepted drafts over 98 rounds, inferred from the rounded mean).
No exact baseline acceptance histogram was captured: the follow-up baseline probe
could not start because a fresh JIT rebuild failed on missing `thrust/complex.h`.
The clean summaries give baseline and opt-in verify counts and rounded aggregate
acceptance; the opt-in direct probe gives exact commit-level acceptance including
zero-accept rounds.

| Pair/order | Arm | Decode tok/s samples | Median | Range |
|---|---|---|---:|---:|
| 1 / 1 | baseline | 44.895, 49.540, 47.287 | 47.287 | 44.895-49.540 |
| 1 / 2 | opt-in | 46.206, 51.268, 49.036 | 49.036 | 46.206-51.268 |
| 2 / 3 | baseline | 44.784, 49.335, 47.149 | 47.149 | 44.784-49.335 |
| 2 / 4 | opt-in | 46.113, 51.425, 48.918 | 48.918 | 46.113-51.425 |

Pair medians are 3.7% and 3.8% higher with opt-in, but ranges overlap and within-run
variation is much larger than that difference. Treat this as noise; it does not
establish a throughput gain. Corresponding baseline/opt-in requests matched output
hashes and completion lengths by repeat index: `505d5c47985d` (128 tokens),
`1b052a650b8c` (127 tokens), and `26bfc68ad057` (128 tokens). The three repeated
identical requests nevertheless produced different hashes within each arm. This is
an unresolved state/output reproducibility mismatch; matching hashes across arms
does not establish state correctness or parity.

The focused ROCm test covers variable batch sizes 1/2/3 and verify rows 2/3/4,
non-monotonic cache slots, exact output/live-state/snapshot comparisons, and rollback
after each saved step. It passed on the bench host:

```text
pytest -q --import-mode=importlib tests/models/qwen4_exp/test_gdn_verify_fusion.py
9 passed in 3.93s
```

This first A/B alone did not establish a gain or parity (it was later superseded by the
recipe re-run below, after which the flag was made the default). The baseline exact
acceptance histogram remains unmeasured.
`/v1/stats` timed out after completion; benchmark JSONL and scheduler summaries were
recorded before the usual backend/detokenizer shutdown warning.

## Recipe re-run (2026-10-31)

Same host, checkpoint, MTP sidecar and flags as the checked-in
`benchmarks/run_flash_next_coder.sh mtp` recipe (decode 256, 3 measured runs per
server, one server per arm), with only `FT_GDN_VERIFY_FUSED_CONV` changed. Arms were
interleaved on/off, off/on, off/on to cancel host drift. Medians in tok/s:

| Pair | Flag off | Flag on | Gain |
|---|---:|---:|---:|
| 1 | 50.54 | 51.84 | +2.6% |
| 2 | 50.61 | 51.79 | +2.3% |
| 3 | 50.31 | 52.09 | +3.5% |

All nine paired runs favored the flag, by 1.0-2.0 tok/s each, against a within-arm spread
of about 1.2 tok/s. Output hashes and acceptance (2.219 drafts per round over 256 rounds)
are identical between arms for every run index, so the repeated-request hash differences
noted above also occur with the flag off and are not caused by the fusion.

At `FT_ROUTE_BIAS=0` (outputs independent of GPU residency) both arms produced the
same hash `d7c6dd7d...` on all three runs, i.e. bit-exact end to end, at 37.32 tok/s
with the flag against 36.55 without (+2.1%).

This is four server pairs on one host and one prompt. It supports defaulting the flag on
for the HIP width-4 2-4 row path, but the 2-4% gain is close to the host's drift between
sessions (the off arm read 48 tok/s in the earlier recipe confirmation and about 50.5
here), so only the paired numbers are meaningful.

## Reproduction

Run the focused graph benchmark from the repository with a fresh Triton cache:

```bash
source ~/.venvs/ft714/bin/activate
cd /path/to/FreeToken-ROCm
PYTHONPATH=python PYTHONSAFEPATH=1 \
TRITON_CACHE_DIR=/tmp/gdn-qsa-fusion-triton-cache \
TVM_FFI_CACHE_DIR=/tmp/gdn-qsa-fusion-tvm-cache \
python -P benchmarks/bench_gdn_verify_fusion.py \
  --dim 10240 --rows 4 --replays 100 --trials 7
```

Run the focused state test:

```bash
pytest -q --import-mode=importlib tests/models/qwen4_exp/test_gdn_verify_fusion.py
```

For the full-model A/B, use the same `bench_decode_moe.py` command for both arms
and change only `FT_GDN_VERIFY_FUSED_CONV` (plus use the prototype source for the
opt-in arm). The A/B used graph mode and three measured runs per server:

```bash
FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1 \
FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0 \
FREETOKEN_DISK_TIER_GRAPH=1 FT_PREFETCH= FT_VERIFY_BUDGET= \
FT_SPEC_MIN_P=0 FT_SPEC_DEPTH=3 FT_SPEC_ADAPT=0 \
FT_QSA_PREFILL_SINGLE_STAGE=0 FT_GDN_VERIFY_FUSED_CONV=0 \
PYTHONSAFEPATH=1 PYTHONPATH=python \
python -P benchmarks/bench_decode_moe.py \
  --model /models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
  --backend offload --decode 128 --measure-runs 3 --max-seq-len 131072 \
  --kv-reserve-tokens 131072 --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
  --moe-host-cache-size 9500 --mem-ratio 0.96 --greedy \
  --speculative-draft-tokens 3 \
  --speculative-draft-path /models/Qwen3.8-Flash-Next-MTP-GGUF/MTP/mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf
```

For the opt-in arm set `FT_GDN_VERIFY_FUSED_CONV=1`. Raw JSONL and benchmark
outputs are retained on the bench host under `/tmp/ft-pack-bench/gdn-verify-e2e-*`;
the successful server logs are `/var/tmp/bench-serve-offload-a94vk_mk.log`,
`uuc8k1ka.log`, `9q94dd8h.log`, and `r6jltitv.log`. The opt-in dispatch probe is
retained as `/tmp/ft-pack-bench/gdn-verify-dispatch-probe.log`.
