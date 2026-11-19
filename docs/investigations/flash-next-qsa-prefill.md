# Flash-Next QSA prefill attention

Measured 2026-10-30 on the RX 6800 (`gfx1030`), ROCm 7.14 userspace, Python 3.12,
PyTorch 2.11, in the 39 GiB guest. The model was the pruned 256-expert, 48-layer
Qwen3.8 Flash-Next Coder IQ1_M GGUF with TurboQuant 4-bit KV.

## Finding

For the production-like prefill batch of 7,680 consecutive query rows, 24 query heads,
2 KV heads, dim 256, and top-k 2,051, the current `(block_n=16, splits=1, warps=8,
stages=2)` path took 537 ms at 8k context and 546 ms at 32k context in a captured graph.
Using the same kernel and geometry with one pipeline stage took 356 ms and 349 ms,
respectively: a repeatable 34% and 36% microbenchmark reduction. Output was bit-identical
for this one-split comparison.

The change is available as `FT_QSA_PREFILL_SINGLE_STAGE=1`, default off. It only applies
to gfx1030 TurboQuant attention with more than eight rows, 24/2 query/KV heads, dim 256,
top-k 2,051, and no explicit tuning override. The decode and verify dispatch is unchanged.
The full-model paired prefill runs improved 3.8% at about 10k tokens and 5.2% at about 40k.
Keep it opt-in for now: end-to-end first-token IDs matched, but the captured top-256
log-probability distributions varied substantially between repeated baseline runs, which
limits how strongly the full-model comparison can establish numerical parity.

## Launch and overlap experiments

The microbenchmark used 7,680 consecutive query positions from one request, contexts of
8,192 or 32,768, 24/2 heads, dim 256, top-k 2,051, and a synthetic TurboQuant cache. Each
row selected 512 compressed ratio-4 blocks: 384 were shared and the rest randomized,
then expanded to 2,048 tokens plus the causal tail. Adjacent compressed-selection Jaccard
was 0.679 at 8k and 0.620 at 32k. This gives realistic expanded/compressed index shapes,
but it is not a capture of the model's selector output.

Five graph-replay trials per configuration used one replay per trial. Values below are
milliseconds per call; raw event samples are in microseconds in the host logs.

| Context | Dispatch / config | Stages | Samples (ms) | Max abs vs current | Result |
|---:|---|---:|---|---:|---|
| 8,192 | auto `(16,1,8)` | 2 | 537.250, 537.247, 537.189, 537.203, 537.475 | 0 | reference |
| 8,192 | `(16,1,8)` | 1 | 357.408, 356.194, 356.197, 356.175, 355.581 | 0 | 1.508x |
| 8,192 | `(16,1,8)` | 2 | 538.770, 538.575, 538.615, 538.623, 538.331 | 0 | same as auto |
| 8,192 | `(16,2,8)` | 1 | 357.979, 358.124, 358.066, 357.958, 358.018 | 0.000244 | 1.501x |
| 8,192 | `(16,2,8)` | 2 | 489.261, 489.096, 489.370, 489.314, 489.316 | 0.000244 | 1.098x |
| 8,192 | `(16,4,8)` | 1 | 359.762, 359.757, 359.648, 359.847, 359.936 | 0.000244 | 1.493x |
| 8,192 | `(16,4,8)` | 2 | 495.553, 496.005, 496.158, 496.234, 496.208 | 0.000244 | 1.083x |
| 8,192 | `(16,8,8)` | 1 | 369.267, 369.151, 369.123, 369.249, 369.289 | 0.000244 | 1.455x |
| 8,192 | `(16,8,8)` | 2 | 505.673, 505.648, 505.679, 505.610, 505.737 | 0.000244 | 1.062x |
| 8,192 | `(32,1,8)` | 1 | 371.209, 371.292, 371.158, 371.425, 371.435 | 0.000244 | slower than block 16 |
| 32,768 | auto `(16,1,8)` | 2 | 545.676, 545.590, 545.844, 545.575, 545.918 | 0 | reference |
| 32,768 | `(16,1,8)` | 1 | 348.888, 349.012, 349.398, 348.996, 348.898 | 0 | 1.564x |
| 32,768 | `(16,1,8)` | 2 | 547.453, 547.493, 547.298, 547.295, 547.286 | 0 | same as auto |

The candidate preserves the current FP32 softmax and output accumulation. The dedicated
GPU test compares the opt-in result to the current kernel at `atol=rtol=1e-4`, and to an
independent float32 reference built from decoded TurboQuant K/V at `atol=rtol=4e-2`.
Both comparisons passed.

### Hypothesis table

| Hypothesis | Finding | Evidence |
|---|---|---|
| One split leaves useful prefill parallelism unused | Rejected as the primary opportunity | With two stages, splits=2 reduced 8k time from 537 to 489 ms. With one stage, however, splits=1 was fastest at 356 ms; 2/4/8 splits were 358/360/369 ms. |
| The two-stage software pipeline is a poor fit for this gfx1030 tile | Confirmed | Changing only `num_stages` from 2 to 1 cut 8k and 32k call time by 34-36%, with identical outputs. This identifies a launch-scheduling/resource-fit opportunity, but does not distinguish occupancy from LDS pressure or instruction scheduling. |
| Wider `block_n` improves throughput | Rejected for the tested safe case | `(32,1,8)` at one stage was 4.2% slower than `(16,1,8)`. |
| Fewer warps, wider tiles at two stages, or three stages may help | Unresolved; do not use | The ROCm runtime reported illegal memory access for stage 3, `(32,1,8)` at stage 2, and later sweep entries after that device fault. The fault poisoned that sweep process, so the subsequent entries are invalid, not timings. |
| The kernel is memory-bound on TurboQuant cache reads | Not established | The API benchmark reads the same selected K/V data with both stage settings. A stage-only change helps substantially, but no hardware byte counters or isolated ALU/memory roofline were available. The nominal selected K/V traffic is about 7.51 GiB across 7,680 rows before cache reuse. |
| Per-key dequantization ALU dominates | Not isolated | The stage-only speedup says pipeline/resource scheduling matters; no dequant-only ablation was measured. |
| Twelve heads in a 16-wide block waste 25% of head lanes | Real structural waste, not tested as a cause | The winning change retains the same 16-wide block. No 12-head-specialized kernel was prototyped. |
| Adjacent selections overlap enough to amortize dequantization | Plausible but not demonstrated for production | Synthetic adjacent Jaccard was 0.679 at 8k and 0.620 at 32k. No model-captured selections or block-major shared-dequant kernel was measured. |

## End-to-end prefill A/B

Runs used `/tmp/prefill-arm.sh`'s tuned recipe: 9,500 host slots, packed and prewarmed
host/GPU pools, memory ratio 0.96, disk PLE, TurboQuant 4-bit KV with 131,072 reserved
tokens, MTP depth 3, decode route bias 0.8, prefill route bias 0, and graph batch size 1.
Each fresh server warmed once, then received the same 10k and 40k prompt nonces. Actual
prompt sizes were 10,039 and 39,930 tokens. Arm order was baseline r1, opt-in r1, opt-in
r2, baseline r2. Each cell is one cold request per fresh server.

| Arm | ~10k seconds / tok/s | ~40k seconds / tok/s |
|---|---:|---:|
| Baseline r1 | 20.571 / 488.0 | 74.522 / 535.8 |
| Opt-in r1 | 19.414 / 517.1 | 70.071 / 569.9 |
| Opt-in r2 | 19.644 / 511.1 | 70.706 / 564.7 |
| Baseline r2 | 19.993 / 502.1 | 73.529 / 543.1 |
| Mean baseline | 20.282 / 495.1 | 74.026 / 539.4 |
| Mean opt-in | 19.529 / 514.1 | 70.389 / 567.3 |
| Mean speedup | 1.039x | 1.052x |

`FT_LOGPROB_DUMP` recorded the last prefill/decode distribution for each request (top 256
token IDs and normalized log probabilities). The sampled first-token ID was `248046` in
all four arms at both lengths; SHA-256 of its decimal token ID is
`54363ddee68f4a5db81c9d37e5fb738d28f5b67dc7f725ad7333172b1ea157da`. The completion
endpoint returned empty decoded text for this one-token special-token response, so this
token-ID hash is the meaningful one-token output comparison.

The top-256 distributions were noisy even between same-mode repetitions. Baseline r1 vs
r2 had 173/194 common token IDs and mean absolute log-probability deltas of 2.33/2.77 at
10k/40k. Opt-in r1 vs r2 had 198/198 common IDs and deltas of 3.86/1.51. Baseline vs
opt-in pairs had common-ID counts of 170/220 and 201/197, with mean absolute deltas of
4.36/1.38 and 1.87/0.53. Top-256 probability mass exceeded 99.94% in all paired dumps.
Because same-mode noise is of similar size, these separate-server logits do not isolate a
change caused by the attention flag. The focused attention test is the numerical parity
check; the end-to-end distributions are retained as a repeatability warning.

## Test results

Command on the RX 6800:

```bash
pytest -q tests/models/qwen4_exp/test_qsa_kernels.py tests/models/qwen4_exp/test_qsa_backend.py
```

Result: **86 passed, 1 skipped, 1 failed** in 12.53 s. The only failure was
`test_chunked_prefill_matches_one_shot[unaligned]` at cut 1,001, the known pre-existing
bitwise-equality failure identified before this change. The new dispatch-scope test and
the opt-in/current/float-reference GPU comparison passed.

## Raw artifacts and reproduction

On the bench host:

- `/tmp/qsa-prefill-sweep-8k-r2.log`: complete 8k launch sweep, including invalid/faulted configurations.
- `/tmp/qsa-prefill-sweep-32k.log`: 32k auto vs one-stage replay.
- `/tmp/qsa-prefill-tests-final.log`: final QSA test result.
- `/tmp/ft-pack-bench/prefill-qsa-{base-r1,opt-r1,opt-r2,base-r2}.json`: raw timed requests.
- `/tmp/ft-pack-bench/prefill-qsa-{base-r1,opt-r1,opt-r2,base-r2}.server.log`: server logs.
- `/tmp/ft-pack-bench/prefill-qsa-{base-r1,opt-r1,opt-r2,base-r2}.logprobs.jsonl`: top-256 distributions.
- `/tmp/ft-pack-bench/qsa-logit-compare-{r1,r2}.json` and `qsa-logit-control-{base,opt}.json`: paired comparisons.

The temporary `/tmp/qsa-prefill-arm.sh` was copied from `/tmp/prefill-arm.sh`; it adds a
shared `NONCE_PREFIX`, sets `FT_LOGPROB_DUMP`, and invokes `python -P -m freetoken.cli` so
the mirror's canonical `python/` package wins over its stale root-level duplicate. It
stopped each server. Before every GPU job, the host was checked with:

```bash
ssh -F /dev/null -o BatchMode=yes 192.168.1.61 'pgrep -af "[f]reetoken.cli serve|[b]ench_"'
```

Microbenchmark commands (run separately, after the idle check):

```bash
source ~/.venvs/ft714/bin/activate
cd ~/ft-pack-canon
export PYTHONPATH=$HOME/ft-pack-canon/python:$HOME/ft-pack-canon/.deps
export CPATH=$HOME/ft-pack-canon/.inc LD_LIBRARY_PATH=$HOME/ft-pack-canon/.lib
export TVM_FFI_CACHE_DIR=$HOME/ft-pack-canon/.tvmcache
python -u benchmarks/bench_qsa_sparse_prefill.py --context 8192 \
  --configs 16 1 8 --configs 16 2 8 --configs 16 4 8 --configs 16 8 8 \
  --configs 32 1 8 --configs 32 2 8 --configs 16 1 4 --configs 16 1 2 \
  --stages 1 2 --repeats 1 --trials 5
python -u benchmarks/bench_qsa_sparse_prefill.py --context 32768 \
  --configs 16 1 8 --stages 1 2 --repeats 1 --trials 5
```

Interleaved end-to-end arms (the QSA flag is the only attention difference):

```bash
NONCE_PREFIX=qsa-prefill-shared-v2 LENGTHS="9000 36000" RUNS=1 \
  HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 GRAPH_BS=1 \
  /tmp/qsa-prefill-arm.sh qsa-base-r1 FT_QSA_PREFILL_SINGLE_STAGE=0
NONCE_PREFIX=qsa-prefill-shared-v2 LENGTHS="9000 36000" RUNS=1 \
  HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 GRAPH_BS=1 \
  /tmp/qsa-prefill-arm.sh qsa-opt-r1 FT_QSA_PREFILL_SINGLE_STAGE=1
NONCE_PREFIX=qsa-prefill-shared-v2 LENGTHS="9000 36000" RUNS=1 \
  HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 GRAPH_BS=1 \
  /tmp/qsa-prefill-arm.sh qsa-opt-r2 FT_QSA_PREFILL_SINGLE_STAGE=1
NONCE_PREFIX=qsa-prefill-shared-v2 LENGTHS="9000 36000" RUNS=1 \
  HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 GRAPH_BS=1 \
  /tmp/qsa-prefill-arm.sh qsa-base-r2 FT_QSA_PREFILL_SINGLE_STAGE=0
```

Compare first-token distributions with:

```bash
python benchmarks/analyze_qsa_prefill_logits.py \
  /tmp/ft-pack-bench/prefill-qsa-base-r1.logprobs.jsonl \
  /tmp/ft-pack-bench/prefill-qsa-opt-r1.logprobs.jsonl
```

No commit was made. The bench host was left with no matching server or benchmark process.
