# Flash-Next Coder decode timeline and host admission

Measured 2026-10-30 on the shared RX 6800 (`gfx1030`), ROCm 7.14.1 userspace,
Python 3.12, PyTorch 2.11. The target is the 256-expert, 48-layer
Qwen3.8 Flash-Next Coder IQ1_M GGUF with its 512-expert MTP sidecar. The
working tree already contained unrelated changes; this investigation added no
runtime code and made no admission prototype.

## Findings

- The current packed/pinned setup prewarmed all 12,288 host experts. The server
  reported 0 host-tier expert misses and 0 disk reads in the diagnostic run.
  GPU-cache misses still require the host admission path to translate expert
  IDs to pinned-pool slots before the expert copy can proceed.
- The ROCm graph path in the inspected mirror defaults to spin admission
  (`FT_ADMIT_SPIN=1` on HIP), unless `FT_PREFETCH_GPU_DMA=1` or an explicit
  override selects the host-node path. The server's `expert admission on graph
  host nodes` startup message is emitted before `prepare_graph_admission`
  starts spin admission; it does not report the final per-layer path.
- `FT_TIER_STATS=1200` on the fixed-depth-3 diagnostic invocation reported three windows:
  1,200 ensures / 719 callbacks / 7 ms, then 1,200 / 1,200 / 9 ms, then
  1,200 / 1,200 / 9 ms. The latter two are 7.5 us of host callback time per
  callback. All three windows reported zero host expert misses and zero disk
  read time. This timer covers host callback work; it excludes the GPU's wait
  for the poller and the slot-copy kernel. It reported 48.01 tok/s for its
  measured request; counter collection perturbs decode, so that rate is not
  used for comparison.
- The earlier isolated graph harness in
  [flash-next-dense-gemv.md](flash-next-dense-gemv.md) measured 5.3 us for the
  spin handshake and 13.9 us for a miss with its Python no-op callback, versus
  66 us for a host node plus D2H/H2D staging. At 48 MoE layers, 13.9 us times
  every layer is 0.67 ms per target forward: an intentionally loose bound,
  before routed expert compute or PCIe copies. MTP's measured target round was
  63-66 ms and accepted about 3.1 tokens, so this full-layer bound is about
  1.1% of a generated token's elapsed time. Real savings are lower because
  only miss-bearing layers call the poller, and the admission kernel already
  returns immediately on a zero-miss layer. This bound does not count the
  host callback's actual hit-map work, so it is not a strict bound on replacing
  that work as well.
- The available per-kernel profile is eager. Its summed GPU kernel durations
  are not a critical-path timeline. The client benchmark's SSE event p50/p99
  are also not GPU-idle measurements. The ROCm trace attempt emitted a pftrace
  file, but `rocprofv3` logged repeated child-process signal-6 errors and no
  Perfetto trace parser is installed on the host. The event file's completeness
  could not be checked. No attribution of GPU idle gaps, dispatch gaps, spin
  wait time, or copy/compute overlap is claimed.

Given the measured callback service time, the isolated handshake cost, and the
already-present no-miss fast path, a static host-slot map might save only a
small fraction of the MTP critical path. There is no measured end-to-end gain
to support a prototype. Do not infer a throughput improvement from the bound.

## Static-map safety constraints

`PartitionedHostCache` keeps a separate host pool for each packed width class.
Within a pool, `HostExpertCache` maps flat `(layer, expert)` IDs to LRU slot
numbers. An all-experts-prewarmed pool has a stable mapping only while its
capacity can hold every expert and no operation evicts or replaces a slot.
Hits still update recency, but do not move the slot. A device-visible map would
need the correct width-class pool and per-layer bank views, not just a flat
expert ID.

The following paths can invalidate a cached device map or expose a slot while
its contents are changing:

- `ensure()` claims free or least-recently-used slots on a host miss and fills
  the pinned bank tensors asynchronously through the worker pool.
- `prefetch()` reserves scratch/LRU slots in `_inflight`; `ensure()` may wait
  for those reads, and stale predictions are retired later.
- A pool too small for the full set, a changed cache budget, or any tier reset
  changes slot ownership. A map snapshot taken before that change could copy a
  different expert's bytes silently.
- Prefill uses separate double-buffered staging. Its release events and host
  pool reads must remain ordered with graph replay; bypassing admission must
  not let slot reuse race those copies.

A safe design would have to restrict the device-map fast path to a proven
fully-resident generation, keep the slot map immutable for the whole graph
lifetime, and fall back to the existing handshake on any absent entry or map
generation change. It must retain copy ordering and the original route IDs and
numerics. None of these checks was implemented or tested here.

## End-to-end samples

The uninstrumented graph-replay MTP run used the requested working recipe:
packed GPU and host pools, all experts prewarmed, fixed depth 3, decode bias
0.8, prefill bias 0, no predictor prefetch, no verify budget, TurboQuant 4-bit
KV, 128k reservation, memory ratio 0.96, greedy, one request at a time.
The 96-token AIME prompt requested 256 output tokens.

| Sample | Decode tok/s | Output SHA-1 prefix | Completion tokens |
|---|---:|---|---:|
| 1 | 50.24 | `49541cc25a81` | 256 |
| 2 | 51.09 | `4f6590bfa3ea` | 255 |
| 3 | 50.60 | `3d42969d2466` | 256 |

These are descriptive samples, not a paired admission A/B. The three hashes
differ, and the wrapper logged a post-decode `/v1/stats` timeout and detokenizer
worker exit after reporting the measurements. It warned that one completion
was one token short. The benchmark's 0.15-0.18 ms event p50 and 77-79 ms event
p99 describe client event arrival intervals; they do not establish GPU idle.

The trace-instrumented 128-token run reported 45.51 tok/s and hash
`505d5c47985d`. This was about 10% below the uninstrumented samples; tracing
perturbation and the child-process errors make it unsuitable for a performance
comparison. It produced one 865 KB pftrace file, which was not analyzed.

## Reproduction and artifacts

Run from `/tmp` so `ft-pack-canon/python` and its built extensions take import
precedence over the mirror's repository-root package. The old
`run_flash_next_coder.sh` changes back to the repository root, so the direct
benchmark invocation below was used. Before each workload, check that no
benchmark/server process is running and that `amd-smi process` reports no GPU
use. The `FT_TIER_STATS` command is diagnostic only.

```bash
source ~/.venvs/ft714/bin/activate
cd /tmp
export PYTHONPATH=/home/ajkerchum/ft-pack-canon/python:/home/ajkerchum/ft-pack-canon/.deps
export LD_LIBRARY_PATH=/home/ajkerchum/ft-pack-canon/.lib
export CPATH=/home/ajkerchum/ft-pack-canon/.inc
export TVM_FFI_CACHE_DIR=/home/ajkerchum/ft-pack-canon/.tvmcache
export FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1
export FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0
export FREETOKEN_DISK_TIER_GRAPH=1 FT_PREFETCH= FT_VERIFY_BUDGET=
export FT_SPEC_MIN_P=0 FT_SPEC_DEPTH=3 FT_SPEC_ADAPT=0
export FT_QSA_PREFILL_SINGLE_STAGE=0
python /home/ajkerchum/ft-pack-canon/benchmarks/bench_decode_moe.py \
  --model /home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
  --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
  --moe-host-cache-size 9500 --mem-ratio 0.96 \
  --max-seq-len 131072 --kv-reserve-tokens 131072 \
  --decode 256 --measure-runs 3 --greedy \
  --speculative-draft-tokens 3 \
  --speculative-draft-path /home/ajkerchum/models/Qwen3.8-Flash-Next-MTP-GGUF/MTP/mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf \
  --json /tmp/ft-pack-bench/decode-timeline-mtp.jsonl

# Diagnostic host callback counters; not a throughput sample.
FT_TIER_STATS=1200 python /home/ajkerchum/ft-pack-canon/benchmarks/bench_decode_moe.py \
  --model /home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
  --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
  --moe-host-cache-size 9500 --mem-ratio 0.96 \
  --max-seq-len 131072 --kv-reserve-tokens 131072 \
  --decode 256 --measure-runs 1 --greedy \
  --speculative-draft-tokens 3 \
  --speculative-draft-path /home/ajkerchum/models/Qwen3.8-Flash-Next-MTP-GGUF/MTP/mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf \
  --json /tmp/ft-pack-bench/decode-timeline-stats.jsonl

# Graph kernel/runtime trace attempt; the resulting trace was not analyzed.
rocprofv3 --kernel-trace --hip-runtime-trace --memory-copy-trace \
  --output-format pftrace \
  --output-directory /tmp/ft-pack-bench/decode-timeline-retry \
  --collection-period 50:15:1 -- bash -c 'python /home/ajkerchum/ft-pack-canon/benchmarks/bench_decode_moe.py \
    --model /home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
    --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
    --moe-host-cache-size 9500 --mem-ratio 0.96 \
    --max-seq-len 131072 --kv-reserve-tokens 131072 \
    --decode 128 --measure-runs 1 --greedy \
    --speculative-draft-tokens 3 \
    --speculative-draft-path /home/ajkerchum/models/Qwen3.8-Flash-Next-MTP-GGUF/MTP/mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf \
    --json /tmp/ft-pack-bench/decode-timeline-profile-retry.jsonl \
    > /tmp/ft-pack-bench/decode-timeline-profile-retry.out 2>&1'
```

Other artifacts remain on the bench host under `/tmp/ft-pack-bench/`:
`decode-timeline-mtp.{jsonl,out}`, `decode-timeline-stats.out`,
`decode-timeline-retry.out`, `decode-timeline-profile-retry.out`, and
`decode-timeline-retry/inference/640080_results.pftrace`. The first profiler
attempt used the wrong working directory and failed during startup with an
extension import error; its orphan workers were stopped. No tests were run,
and no runtime source or existing user changes were modified. After the last
workload, no benchmark/server worker remained and `amd-smi` reported zero GPU
use and zero VRAM for its only stale process record.
