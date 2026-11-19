# Dense quantized unpack reuse for speculative verification

## Result

On the RX 6800 (`gfx1030`, ROCm 7.14, PyTorch 2.11), sharing unpacked Q5_K,
Q4_K, and IQ4_XS weight fragments across 2-4 activation rows reduced four-row
microbenchmark time by 18-39% for the tested production shapes. The eager
profile measured 4.76 ms per verify forward in those dense kernels. Fixed-depth
3 MTP decode improved from 49.67 to 50.56 tok/s across six runs per arm
(+1.80%); all six pairwise output hashes match. The improvement was positive in
both reversed-order pairs, so the implementation is enabled by default on
gfx1030 for 2-4 vectors.

IQ4_NL shared-expert down was measured and rejected: its 0.56 ms profiled dense
cost and 1.45x four-row/single-row microbenchmark ratio imply only about 0.3%
end-to-end headroom even if reuse reached the measured one-row cost. That is
below the 0.5% threshold. The separate 4.37 ms routed IQ4_NL MoE kernel is
unaffected by this dense MMVQ change.

## Model tensors and profile

The inventory came from both shards of the Flash-Next Coder IQ1_M checkpoint.
GGUF dimensions below are `(input, output)`; benchmark shapes are `(output,
input)`. Token embedding IQ4_XS is lookup-only and is not part of the dense
MMVQ set.

| Dense group | Type | Tensor count | Stored size | GGUF dimensions | MMVQ shape `(rows, cols)` |
|---|---:|---:|---:|---:|---:|
| `attn_qkv` | Q5_K | 10 | 171.9 MiB | `(2560, 10240)` | `(10240, 2560)` |
| `attn_q` | Q5_K | 3 | 61.9 MiB | `(2560, 12288)` | `(12288, 2560)` |
| `ssm_out` | Q5_K | 4 | 41.2 MiB | `(6144, 2560)` | `(2560, 6144)` |
| `attn_gate` | Q5_K | 4 | 41.2 MiB | `(2560, 6144)` | `(6144, 2560)` |
| `attn_gate` | Q4_K | 10 | 84.4 MiB | `(2560, 6144)` | `(6144, 2560)` |
| `attn_q` | IQ4_XS | 3 | 47.8 MiB | `(2560, 12288)` | `(12288, 2560)` |
| `attn_gate` | IQ4_XS | 8 | 63.8 MiB | `(2560, 6144)` | `(6144, 2560)` |
| `ffn_down_shexp` | IQ4_NL | 47 | 41.3 MiB | `(640, 2560)` | `(2560, 640)` |

One eager MTP verify forward was profiled with `FT_PROFILE_DECODE=4,1,...`,
fixed depth 3, and the pinned/prewarmed recipe. The profiler reports 60.626 ms
total CUDA time for that forward. Kernel rows with the same type are summed
below; the second Q4_K and Q5_K row is the small additional launch group.

| Type / kernel | Self CUDA time per verify |
|---|---:|
| Q5_K dense MMVQ | 1.813 + 0.366 = **2.179 ms** |
| Q4_K dense MMVQ | 1.093 + 0.352 = **1.445 ms** |
| IQ4_XS dense MMVQ | **1.138 ms** |
| IQ4_NL shared dense down MMVQ | **0.556 ms** |
| IQ4_NL routed MoE kernel (excluded) | 4.367 ms |

## Kernel measurements

Captured-graph medians, 20 replays per trial and three trials, random packed
weights; scales were finite in the exactness tests. Values are microseconds per
matrix call. `base` forces the existing kernel; `reuse` uses the new default
dispatch. Each sequence lists vectors 1, 2, 3, 4, and 5. The full logs also
contain vectors 6 and 8. Dispatch is limited to 2-4, so vectors 5-8 continue to
use the existing kernel.

| Type / production tensor `(rows x cols)` | Base us `1/2/3/4/5` | Reuse us `1/2/3/4/5` | Four-row change |
|---|---|---|---:|
| Q5_K `attn_qkv` `(10240x2560)` | 39.6 / 59.6 / 80.1 / 101.3 / 122.3 | 40.0 / 56.1 / 63.7 / 72.8 / 122.3 | **-28.1%** |
| Q5_K `attn_q` `(12288x2560)` | 43.1 / 67.4 / 92.7 / 118.1 / 145.8 | 42.4 / 63.3 / 73.3 / 83.2 / 143.7 | **-29.6%** |
| Q5_K `ssm_out` `(2560x6144)` | 26.8 / 40.6 / 51.3 / 63.7 / 74.9 | 26.8 / 42.0 / 47.0 / 52.3 / 75.3 | **-17.9%** |
| Q5_K `attn_gate` `(6144x2560)` | 25.8 / 42.1 / 54.7 / 67.5 / 80.1 | 25.9 / 40.8 / 46.0 / 51.1 / 80.1 | **-24.3%** |
| Q4_K `attn_gate` `(6144x2560)` | 24.0 / 39.6 / 50.9 / 62.4 / 73.8 | 24.1 / 40.0 / 44.6 / 49.5 / 73.8 | **-20.7%** |
| IQ4_XS `attn_q` `(12288x2560)` | 35.1 / 53.0 / 71.1 / 89.1 / 107.1 | 37.3 / 43.9 / 48.8 / 54.5 / 107.1 | **-38.7%** |
| IQ4_XS `attn_gate` `(6144x2560)` | 22.9 / 35.1 / 44.0 / 53.1 / 62.1 | 22.4 / 28.0 / 35.1 / 36.5 / 62.0 | **-31.3%** |
| IQ4_NL `ffn_down_shexp` `(2560x640)`, rejected | 11.8 / 13.5 / 15.3 / 17.2 / 19.2 | unchanged | no reuse |

For vectors 6 and 8, candidate types remained on the existing path. The full
baseline and reuse logs report those measurements alongside the first five
counts. IQ4_XS `attn_q` is slightly slower at two vectors (37.3 vs 35.1 us),
but improves at three and four; the production MTP depth-3 verify and end-to-end
results below use the four-row case.

## Bit-exactness and end-to-end results

The full `tests/kernels/test_gguf_mmq.py` run passed **114 tests** on the RX
6800. New cases compare the existing path, explicit reuse, and default dispatch
bit for bit for FP16 and FP32 outputs, 2/3/4 vectors, and every production Q5_K,
Q4_K, and IQ4_XS matrix shape listed above.

End-to-end arms used the same compiled extension, 96-token AIME prompt, 256
requested tokens, greedy sampling, fixed MTP depth 3, decode bias 0.8, prefill
bias 0, packed GPU slots, 9,500 pinned/prewarmed host slots, 0.96 memory ratio,
and a 128k TurboQuant KV reservation. Arm order was baseline, reuse, reuse,
baseline; each arm reports three warmed requests. Some requests ended at 255
completion tokens instead of the requested 256; paired runs had the same step
counts and output hashes.

| Pair / arm | Samples (tok/s) | Median |
|---|---|---:|
| 1 baseline | 49.50, 50.48, 49.72 | 49.72 |
| 1 reuse | 50.27, 51.32, 50.36 | 50.36 |
| 2 reuse | 49.96, 51.10, 50.37 | 50.37 |
| 2 baseline | 48.99, 50.05, 49.29 | 49.29 |

Across all six requests per arm, mean throughput was **49.67 -> 50.56 tok/s
(+1.80%)**. The six paired deltas were +1.57%, +1.67%, +1.28%, +1.99%, +2.11%,
and +2.20%. Each corresponding greedy output hash matched: `49541cc25a81`,
`4f6590bfa3ea`, and `3d42969d2466` in both arms and both pairs. The positive
result in each reversed-order pair is repeatable and larger than the observed
run-to-run spread, so the three kernel types are enabled by default on gfx1030.

## Implementation

`mul_mat_vec_q5_K_reuse`, `mul_mat_vec_q4_K_reuse`, and
`mul_mat_vec_iq4_xs_reuse` in `python/freetoken/kernel/csrc/gguf/mmvq.cuh`
decode weight integers and weight-only scale fields once, then loop over up to
four activation rows. Integer dot products, activation scale application,
FP32 per-thread sums, and warp reductions remain per vector. The arithmetic
order matches the existing vector-dot helpers and the outputs passed exact
comparisons.

Each type has an environment override: `FT_Q5_K_REUSE`, `FT_Q4_K_REUSE`, and
`FT_IQ4_XS_REUSE`. On gfx1030, unset or empty variables enable reuse for 2-4
vectors; setting one to `0` disables that type, and `1` explicitly enables it
on other architectures. Other architectures retain the existing path by
default. Vectors 1 and 5-8 always use the existing dispatch.

## Reproduction and logs

The raw artifacts are in
[`dense-quant-unpack-reuse-results/`](dense-quant-unpack-reuse-results/):
`dense-quant-baseline-micro.txt`, `dense-quant-reuse-micro.txt`,
`dense-quant-profile.txt`, `dense-quant-kernel-tests.txt`, and the four
selected `dense-quant-e2e-*.jsonl` records. `dense-quant-e2e-p2-opt-all.jsonl`
preserves the host's appended file, including an earlier successful invocation;
the selected `dense-quant-e2e-p2-opt.jsonl` record is the final arm used above.
The RX 6800 also retained the original files under `/tmp/dense-quant-*`; per-arm
server logs are recorded in each JSONL `server_log` field under
`/var/tmp/bench-serve-offload-*.log`.

Run the microbenchmark from the canonical mirror with the RX 6800 environment
active. The two arms use the same compiled extension; Q6 reuse is held off here
to isolate the new kernel comparisons.

```bash
cd /tmp
export PYTHONPATH=$HOME/ft-pack-canon/.deps:$HOME/ft-pack-canon/python
export CPATH=$HOME/ft-pack-canon/.inc
export LD_LIBRARY_PATH=$HOME/ft-pack-canon/.lib
export TVM_FFI_CACHE_DIR=$HOME/ft-pack-canon/.tvmcache
FT_Q5_K_REUSE=0 FT_Q4_K_REUSE=0 FT_IQ4_XS_REUSE=0 FT_Q6_REUSE=0 \
  python $HOME/ft-pack-canon/benchmarks/bench_mmvq_rows.py \
    --vectors 1 2 3 4 5 6 8 --repeats 20 --trials 3
FT_Q6_REUSE=0 python $HOME/ft-pack-canon/benchmarks/bench_mmvq_rows.py \
  --vectors 1 2 3 4 5 6 8 --repeats 20 --trials 3
```

For the profile, use the same environment plus `FT_TIER_PACK=1`,
`FT_GPU_PACK=1`, `FT_TIER_PREWARM=1`, `FT_ROUTE_BIAS=0.8`,
`FT_ROUTE_BIAS_PREFILL=0`, `FT_SPEC_DEPTH=3`, `FT_SPEC_ADAPT=0`,
and run this command from `/tmp` with the same PYTHONPATH, CPATH,
LD_LIBRARY_PATH, and TVM_FFI_CACHE_DIR shown below. The profile file and
one-run JSON result are retained in the results directory.

```bash
source ~/.venvs/ft714/bin/activate
cd /tmp
export PYTHONPATH=$HOME/ft-pack-canon/.deps:$HOME/ft-pack-canon/python
export CPATH=$HOME/ft-pack-canon/.inc
export LD_LIBRARY_PATH=$HOME/ft-pack-canon/.lib
export TVM_FFI_CACHE_DIR=$HOME/ft-pack-canon/.tvmcache
export FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1
export FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0 FREETOKEN_DISK_TIER_GRAPH=1
export FT_PREFETCH= FT_VERIFY_BUDGET= FT_SPEC_MIN_P=0
export FT_SPEC_DEPTH=3 FT_SPEC_ADAPT=0
unset FT_Q6_REUSE
MODEL=$HOME/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
DRAFT=$HOME/models/Qwen3.8-Flash-Next-MTP-GGUF/MTP/mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf
FT_Q5_K_REUSE=0 FT_Q4_K_REUSE=0 FT_IQ4_XS_REUSE=0 \
  FT_PROFILE_DECODE=4,1,/tmp/dense-quant-profile.txt \
  python $HOME/ft-pack-canon/benchmarks/bench_decode_moe.py \
    --model "$MODEL" --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
    --moe-host-cache-size 9500 --mem-ratio 0.96 \
    --max-seq-len 131072 --kv-reserve-tokens 131072 --decode 96 \
    --measure-runs 1 --greedy --no-graph --speculative-draft-tokens 3 \
    --speculative-draft-path "$DRAFT" --json /tmp/dense-quant-profile-run.jsonl
```

For end-to-end reproduction, run the following command four times. Change the
three reuse variables and `RESULTS` for each arm; leave `FT_Q6_REUSE` unset.
Leave the QSA prefill opt-in `FT_QSA_PREFILL_SINGLE_STAGE` unset as well.
Use the order baseline -> reuse -> reuse -> baseline and check
`pgrep -af "[f]reetoken.cli serve|[b]ench_"` before each GPU job.

```bash
source ~/.venvs/ft714/bin/activate
cd /tmp
export PYTHONPATH=$HOME/ft-pack-canon/.deps:$HOME/ft-pack-canon/python
export CPATH=$HOME/ft-pack-canon/.inc
export LD_LIBRARY_PATH=$HOME/ft-pack-canon/.lib
export TVM_FFI_CACHE_DIR=$HOME/ft-pack-canon/.tvmcache
export FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1
export FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0 FREETOKEN_DISK_TIER_GRAPH=1
export FT_PREFETCH= FT_VERIFY_BUDGET= FT_SPEC_MIN_P=0
export FT_SPEC_DEPTH=3 FT_SPEC_ADAPT=0
unset FT_Q6_REUSE FT_PROFILE_DECODE FT_QSA_PREFILL_SINGLE_STAGE
MODEL=$HOME/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
DRAFT=$HOME/models/Qwen3.8-Flash-Next-MTP-GGUF/MTP/mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf
export FT_Q5_K_REUSE=0 FT_Q4_K_REUSE=0 FT_IQ4_XS_REUSE=0
RESULTS=/tmp/dense-quant-e2e-base.jsonl
# Run this command once for each arm after setting FT_*_REUSE and RESULTS.
python $HOME/ft-pack-canon/benchmarks/bench_decode_moe.py \
  --model "$MODEL" --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
  --moe-host-cache-size 9500 --mem-ratio 0.96 \
  --max-seq-len 131072 --kv-reserve-tokens 131072 --decode 256 \
  --measure-runs 3 --greedy --speculative-draft-tokens 3 \
  --speculative-draft-path "$DRAFT" --json "$RESULTS"
```
