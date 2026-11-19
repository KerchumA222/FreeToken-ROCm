# Grouped expert computation for MTP verify

## Outcome

The IQ1_M unpack-to-FP16/Python grouping candidate lost badly. A follow-up bounded device-side IQ3_XXS prototype now builds and runs on the RX 6800 with explicit 32-lane reductions inside wave64 blocks. It matches the existing route outputs exactly on the synthetic production-format tests, and it wins the four-row duplicate-heavy control. It loses on captured one-, two-, and four-row route patterns and on the all-unique control, both for compute-only and full plan/compute/weighted-remap timing. This mixed result is not a broad verify-path win, so no serving dispatch or full-model A/B was justified. No serving gain is claimed.

The device prototype remains opt-in through a direct extension binding; the serving dispatch was not changed. It is investigation code, not a production recommendation. See the wave64 IQ3_XXS methods and samples below.

## Source inspection

Avalon was fetched into `/tmp/avalon-review` and checked out detached at `1367e118c73d24e103c8418a2d319f254dac1fa1`. Its grouped route implementation is in `ggml/src/ggml-cuda/mmvq.cu`, with plan and chunk-list construction in `ggml/src/ggml-cuda/moe-cache.cu`.

Avalon groups the device-resident routed-entry pointers by identity, preserving original route indices. Its hosted entry kernel first copies the per-row plan from mapped memory to device memory, then constructs a chunk list in the same kernel for verify batches. For up to 64 rows, each chunk holds up to four routes for the same expert, ordered by first route occurrence; the list stores chunk lengths and original route indices. The grouped matvec kernel walks this list and computes the same quantized weight block against each activation row, allowing packed weight loads and decoding to be shared. Gate/up uses a paired grouped dot path and applies SwiGLU per original route. No host copy of route IDs or host synchronization is needed for this plan path. The plan-building kernel work is part of the producer path, but the published implementation does not expose a standalone timing for just the grouping step.

Avalon's current IQ2_S specialization optionally copies its 8 KiB grid to shared memory, with additional half-warp grouped kernels selected only for 32-lane warp execution. Its grouped dot helper specializes the number of routes (1-4) so the compiler can share decoding; its generic grouped form also handles IQ3_XXS, IQ3_S, and IQ4_XS. Avalon reports an RX 7900 XT observation in a source comment for its own CUDA/HIP runtime: grouped gate/up/down work across a layer window changed from 128.5 to 123.4 us with a subwarp down configuration, while a three-token replay changed by -0.4% (two pairs). These are Avalon source comments, not measurements reproduced here or results transferable to FreeToken.

In FreeToken, `ggml_moe_a8_vec` dispatches `blockIdx.z` per `(token, top-k route)`. The generic `moe_vec_q` resolves one expert for each route, walks each output row's quant blocks, and calls the corresponding `vec_dot_*_q8_1` helper. The HIP gate/up path uses the generic SwiGLU vector kernel and computes both projections per route. There is no cross-route unpack cache in that path. The CUDA source has specialized and paired IQ1_M gate/up helpers; the paired IQ1_M path is explicitly gated and intended for the single-row decode shape. Those CUDA-specific helpers are not the RX 6800 benchmark baseline.

The investigated Flash-Next checkpoint is not IQ1_M in its routed experts. Its gate/up fallback formats are IQ2_S, IQ3_XXS, IQ3_S, and IQ4_XS; down formats are IQ4_NL and Q2_0. The IQ3_XXS fused SwiGLU route is available in current dispatch, while IQ2_S, IQ1_M, and paired IQ3_S alternatives have explicit opt-in gates. The down projection is still per route for these formats unless the separate IQ4_NL weighted-sum option is enabled. Thus an IQ1_M-only grouped result would not directly cover the checkpoint's production fallback mix.

IQ3_XXS gate/up was selected for the device prototype because it is in the checkpoint's routed fallback set and FreeToken already has a fused SwiGLU path for it. It is a production-relevant type, but checkpoint-specific format frequency was not measured.

## Previous IQ1_M prototype and results

`bench_grouped_verify_iq1m.py` compares the current `ggml_moe_a8_vec` + SwiGLU + route-weighted reduction against a grouped path that:

1. copies the route IDs to host and constructs an expert-to-route plan;
2. gathers each unique expert's packed IQ1_M gate/up rows and dequantizes that expert once to FP16;
3. multiplies the unpacked gate/up matrix by all activation rows routed to that expert;
4. remaps per-route outputs to their original token/top-k positions, then applies SwiGLU and router weights.

The timings include all four candidate stages and the same activation and weighted reduction used by the baseline. Wall timings synchronize around the full call. We used deterministic synthetic IQ1_M packed weights with randomized grid/sign bytes and finite fixed block scale bytes, production geometry `H=2560`, `2I=1280`, and top-k 10, plus actual captured route IDs. The four-row case is short trace forward 2, layer 2: 40 routes, 19 unique experts, and six prior GPU misses. Misses here are trace labels only: both implementations receive a complete packed expert bank, so tier fetch behavior is not modeled.

| Rows / routes | Pattern | Unique experts | Baseline median | Grouped median | Candidate change | Max absolute output error |
|---:|---|---:|---:|---:|---:|---:|
| 1 / 10 | captured prefix | 10 | 143.4 us | 2,587.7 us | 18.0x slower | 0 |
| 2 / 20 | captured prefix | 14 | 138.4 us | 3,563.8 us | 25.8x slower | 0.000109 |
| 4 / 40 | captured | 19 | 222.5 us | 4,839.1 us | 21.8x slower | 0.000092 |
| 4 / 40 | all unique | 40 | 226.2 us | 10,208.6 us | 45.1x slower | 0.000103 |
| 4 / 40 | duplicate-heavy control | 10 | 223.3 us | 2,594.3 us | 11.6x slower | 0.000183 |

Each median uses seven samples after two warmups. The exact samples are in the JSON result. The partial output-tile shape (`I=641`) also matched within `0.000336`. Correctness checks covered captured one-, two-, and four-row patterns; captured cache-miss labels; all-unique IDs; repeated IDs including duplicates within a row; router-weighted per-token accumulation; a partial output tile; and a zero-activation quantization edge case. Assertions passed at `rtol=0.035, atol=0.08`; the zero-input case matched exactly and remained finite.

The candidate is deliberately a bounded Torch/Python implementation, not an optimized device kernel: it launches one matrix multiplication per unique expert, allocates a dense FP16 bank for unique experts, converts group matrices for GEMM, and synchronizes route IDs to build the plan. Its cost explains the measured loss. The experiment shows that materializing dense unpacked experts and grouping in Python is not viable; it does not measure the possible benefit of fused register/LDS reuse. The previous repeated-versus-unique MMVQ comparison remains only a cache-reuse diagnostic and is not treated as a test of unpack reuse.

## Wave64 IQ3_XXS device prototype and results

The follow-up prototype is in `python/freetoken/kernel/csrc/gguf/gguf_kernel.cu`, behind direct experimental extension bindings. It does not enter normal model dispatch. The device route producer scans at most 40 route IDs, emits first-occurrence ordered chunks of up to four routes per expert, and starts another chunk when an expert appears more than four times. Each chunk carries the original flattened route positions. The consumer writes each SwiGLU result to that original route slot, so the same router-weighted reduction can follow without a host-built remap.

Each consumer block has 64 threads. Thread IDs 0-31 and 32-63 compute separate output rows. All reductions call the existing IQ3_XXS Q8 dot helper and use an explicit shuffle width of 32; no reduction crosses the two logical subgroups in the RX 6800 wave64. We do not assume Avalon's 32-lane physical-warp path applies. The prototype keeps packed IQ3_XXS weights on device and does not create dense FP16 expert matrices. The small producer is intentionally serial within one CTA and is bounded to 40 routes.

The harness uses `H=2560`, `I=640` (`2I=1280` gate/up rows), top-k 10, and synthetic packed IQ3_XXS weights with finite half block scales and randomized code bytes. Activations are randomized finite fp16 values. It replays the captured route IDs from the short/long MTP traces, but it does not use checkpoint expert bytes or router probabilities. Both baseline and candidate use the existing Q8 activation quantization, packed production-format dot, SwiGLU, and route-weighted reduction. Compute-only timing reuses a precomputed Q8 activation and device route plan; complete timing includes activation quantization, device grouping, grouped compute with original-slot writes, and the same weighted reduction.

Each captured and four-row control case passed three randomized input seeds, including route-output order and weighted output comparisons. Maximum absolute error was 0 for all checked cases. Tests included captured one-, two-, and four-row route patterns; 40 all-unique routes; a duplicate-heavy 40-route control; repeated expert IDs beyond a four-route chunk; and one additional randomized partial-tile input at `I=641`. Existing and candidate route outputs were exactly equal in these synthetic runs. This equality is observed for these generated inputs and the current RX 6800 build; it is not a general numerical guarantee for every quantized checkpoint.

The table reports median microseconds from nine samples after three warmups. Each individual timing sample is preserved in [`grouped-iq3-xxs-result.json`](grouped-verify-experts-results/grouped-iq3-xxs-result.json).

| Rows / routes | Pattern | Unique experts | Existing compute | Grouped compute | Existing complete | Grouped complete |
|---:|---|---:|---:|---:|---:|---:|
| 1 / 10 | captured | 10 | 51.0 us | 54.5 us | 69.8 us | 83.6 us |
| 2 / 20 | captured | 19 | 73.0 us | 81.2 us | 95.9 us | 127.5 us |
| 4 / 40 | captured | 32 | 119.6 us | 122.9 us | 144.5 us | 208.2 us |
| 4 / 40 | all unique | 40 | 119.1 us | 141.3 us | 143.3 us | 237.6 us |
| 4 / 40 | duplicate-heavy | 10 | 119.4 us | 71.6 us | 144.5 us | 123.2 us |

The compute-only figure isolates the grouped consumer kernel from route-plan production and Q8 activation quantization; its baseline uses the same precomputed Q8 buffer. The complete figure includes plan production and weighted route reduction for both paths. In the grouped path, route remapping is performed by writes to original route slots in the consumer, so there is no separate remap kernel. The duplicate-heavy case improves complete latency by about 15%; the captured four-row case is about 44% slower, and the all-unique case about 66% slower. Since captured patterns include the common mixed-uniqueness case and lose, this result does not support a full-model repeated A/B.

## Hardware and environment

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 6800 (`gfx1030`) |
| ROCm / PyTorch | ROCm 7.14.1 / PyTorch 2.11.0+rocm7.14.1 |
| Python | 3.12.14, `~/.venvs/ft714` |
| Input routing | Captured short/long MTP traces from the prior verify-overlap investigation |
| IQ1_M packed test bank | Synthetic; random code bytes, finite fixed scale fields; all 256 expert IDs available |
| IQ3_XXS packed test bank | Synthetic production block layout; random code bytes, finite half block scales; all 256 expert IDs available |
| Extension cache | Fresh isolated `/tmp/ft-pack-bench/torchext-grouped-wave64-r3` |

The target host was checked before each build or workload. `amd-smi process -g 0` listed PID 637685 with 0 VRAM, 0 GTT, and 0 GPU use; it was unrelated and left untouched. The only GPU workloads were the extension correctness and timing processes started for this investigation. No serving server or full-model run was started.

## Reproduction

On the RX 6800, verify `amd-smi process -g 0` shows no active GPU worker and run one job at a time. Captured traces remain under `/tmp/ft-pack-bench/`. The IQ1_M command below reproduces the earlier Python-only run. For IQ3_XXS, sync `python/freetoken/kernel/csrc/gguf/gguf_kernel.cu` and `docs/investigations/bench_grouped_verify_iq3_xxs.py` to the canonical source and `/tmp/ft-pack-bench/`, then use a fresh extension cache as shown.

```bash
source ~/.venvs/ft714/bin/activate
cd /tmp
export PYTHONSAFEPATH=1
export PYTHONPATH=/home/ajkerchum/ft-pack-canon/.deps:/home/ajkerchum/ft-pack-canon/python
export LD_LIBRARY_PATH=/home/ajkerchum/ft-pack-canon/.lib
export CPATH=/home/ajkerchum/ft-pack-canon/.inc
export TVM_FFI_CACHE_DIR=/home/ajkerchum/ft-pack-canon/.tvmcache
python /tmp/ft-pack-bench/bench_grouped_verify_iq1m.py \
  --trace /tmp/ft-pack-bench/expert-overlap-mtp-short-r2.jsonl \
  --trace /tmp/ft-pack-bench/expert-overlap-mtp-long-r1.jsonl \
  --edge --warmup 2 --repeats 7 \
  --output /tmp/ft-pack-bench/grouped-iq1m-result.json
```

The earlier IQ1_M result is in [`grouped-iq1m-result.json`](grouped-verify-experts-results/grouped-iq1m-result.json). For the device prototype, the exact command was:

```bash
source ~/.venvs/ft714/bin/activate
export PYTHONSAFEPATH=1
export PYTHONPATH=$HOME/ft-pack-canon/python
export CPATH=$HOME/ft-pack-canon/.inc
export LD_LIBRARY_PATH=$HOME/ft-pack-canon/.lib
export TVM_FFI_CACHE_DIR=$HOME/ft-pack-canon/.tvmcache
export TORCH_EXTENSIONS_DIR=/tmp/ft-pack-bench/torchext-grouped-wave64-r3
python /tmp/ft-pack-bench/bench_grouped_verify_iq3_xxs.py \
  --trace /tmp/ft-pack-bench/expert-overlap-mtp-short-r2.jsonl \
  --trace /tmp/ft-pack-bench/expert-overlap-mtp-long-r1.jsonl \
  --warmup 3 --repeats 9 \
  --output /tmp/ft-pack-bench/grouped-iq3-xxs-result.json
```

Loading `_module()` builds the extension through FreeToken's JIT path. The initial build attempt lacked the documented `.inc` `CPATH` and failed on `hipsparse/hipsparse.h`; setting the documented include and library paths resolved it. The final per-sample result JSON is checked in under `grouped-verify-experts-results/`.

## Limitations and next step

Both prototypes use synthetic packed weights and captured route IDs, not checkpoint expert bytes. Router probabilities are synthetic. Cache copy/fetch costs and checkpoint-specific quantization fallback frequencies are outside this benchmark. The IQ3_XXS prototype tests the gate/up, SwiGLU, and weighted route-output chain at one production geometry; it does not cover the checkpoint's complete IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS gate/up and IQ4_NL/Q2_0 down mix.

The grouped path only wins the duplicate-heavy control; captured and all-unique patterns lose. A full-model repeated A/B was therefore not run. The producer is a serial bounded CTA and can become a bottleneck as route count grows. Although the kernel processes up to four routed rows per chunk, timings do not prove how much IQ3_XXS decode work the compiler reuses. Further work should inspect generated ISA and evaluate a better lane/register mapping before considering dispatch. The prototype remains opt-in and makes no serving-performance claim.

Real checkpoint expert bytes, GPU cache fetch costs, and matched full-model A/B were not collected. The captured-route samples are trace-shaped synthetic routing tests and do not include cache residency or serving overheads.
