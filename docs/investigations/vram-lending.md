# Avalon-style KV-tail lending to the GPU expert cache

**Status:** measured opportunity; no aliasing prototype. The planner can move about
1.34 GiB between the packed GPU expert cache and KV while keeping the main cache-pool
allocation at about 7.72–7.73 GiB. That did not produce a clean throughput win in this
MTP sweep, and the long-prefill peak left as little as 116 MiB free. A runtime loan would
need to keep graph addresses stable and return KV bytes before they become live; this run
did not validate those ownership transitions, concurrent requests, prefix reuse, or
rollback. Measured 2026-10-31 on the RX 6800 (`gfx1030`), ROCm 7.14, Python 3.12,
PyTorch 2.11.

## Question and method

Avalon attaches the unused tail of device KV tensors to its expert-cache pools. At context
growth it stops prefetch, waits for fills and readers, evacuates cache entries, zeroes the
new KV range, and synchronizes before attention can use those rows. The pinned source is
[Avalon `moe-cache.cu` at revision `1367e118c73d24e103c8418a2d319f254dac1fa1`](https://github.com/freriadoc/Avalon/blob/1367e118c73d24e103c8418a2d319f254dac1fa1/ggml/src/ggml-cuda/moe-cache.cu#L4108-L4559)
for KV attach/row changes and [the borrow/give-back path](https://github.com/freriadoc/Avalon/blob/1367e118c73d24e103c8418a2d319f254dac1fa1/ggml/src/ggml-cuda/moe-cache.cu#L4965-L5120).

I first compared static splits of the same auto-cache budget. Each cell has two interleaved
server starts, with two timed requests per start (four samples per cell). Orders were
32k/64k/128k and then 128k/64k/32k; the long-context set used the same order and reverse
order. Every run used the same physically pruned DASLab
`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M` first shard and 512-expert MTP sidecar, 9,500 packed
and prewarmed host slots (all 12,288 experts), `FT_ROUTE_BIAS=0.8`, prefill bias 0, fixed
MTP depth 3, greedy sampling, one request, `memory_ratio=0.96`, and TurboQuant 4-bit KV.
QSA's `FT_QSA_PREFILL_SINGLE_STAGE` opt-in was unset (off). Each long arm used the same
32,451-token prompt and requested 256 output tokens; its measured responses report
255–256 completion tokens.

The pre-model free-VRAM baseline was 15.96 GiB for every arm. `--moe-cache-auto` used the
same planner budget and exchanged widest-slot capacity for KV pages. The documented
widest expert slot is 2.54 MiB; multiplying it by the logged widest-slot budget and adding
the logged KV allocation gives the same main-pool total to rounding. The table also shows
the measured free memory after graph capture and the minimum free VRAM sampled once per
second by `amd-smi monitor -v` during the workload.

## Actual allocations and VRAM

| KV setting | Context | Planner slots | Packed slots | KV allocated | Calculated main pool total | Free after graph capture | Peak used / minimum free |
|---:|---|---:|---:|---:|---:|---:|---:|
| 32k | short | 2,935 | 3,814 | 0.44 GiB / 32,768 tokens | ~7.72 GiB | 1.14 GiB | 15,723 / 645 MiB |
| 64k | short | 2,756 | 3,582 | 0.89 GiB / 65,536 tokens | ~7.73 GiB | 1.33 GiB | 15,522 / 846 MiB |
| 128k | short | 2,397 | 3,113 | 1.78 GiB / 131,136 tokens | ~7.73 GiB | 1.76 GiB | 15,282 / 1,086 MiB |
| 32k | 32,451 tokens | 2,935 | 3,814 | 0.44 GiB / 32,768 tokens | ~7.72 GiB | 1.14 GiB | 15,951 / 417 MiB |
| 64k | 32,451 tokens | 2,756 | 3,582 | 0.89 GiB / 65,536 tokens | ~7.73 GiB | 1.33 GiB | 15,788 / 580 MiB |
| 128k | 32,451 tokens | 2,397 | 3,113 | 1.78 GiB / 131,136 tokens | ~7.73 GiB | 1.76 GiB | 16,252 / 116 MiB |

Reducing the KV reservation from 128k to 32k therefore moved about 1.34 GiB into the
expert-cache arena and increased its packed slot count by 701 (22.5%). The prompt plus
requested output fit at 32k: 32,451 + 256 is below the 32,768-token allocation. The
128k long-context arm reached 16,252 MiB used of 16,368 MiB. Its 116 MiB minimum free
sample is the relevant transient margin; the 1.76 GiB post-capture reading is not a safe
estimate of prefill headroom.

## Throughput, distributions, and hashes

Values below are the four raw streamed decode rates per cell (tok/s), with their arithmetic
mean. Each output SHA-1 prefix corresponds to the same-position sample in each repeat;
the two short-prompt hashes repeated exactly across starts, while long-prompt hashes did
not. The benchmark summary's TTFT is warm; this is not a fresh-prefill latency comparison.

| Prompt | KV | Samples (tok/s) | Mean | Output SHA-1 prefixes |
|---|---:|---|---:|---|
| 96 tokens | 32k | 49.95, 47.84, 50.08, 48.13 | 49.00 | `f5e4c626ebaa`, `77d3f98c0bc6` (repeat) |
| 96 tokens | 64k | 49.05, 45.93, 48.96, 45.72 | 47.42 | `875a9fd1ce01`, `11386437d77d` (repeat) |
| 96 tokens | 128k | 50.11, 50.78, 50.12, 51.07 | 50.52 | `49541cc25a81`, `4f6590bfa3ea` (repeat) |
| 32,451 tokens | 32k | 49.99, 50.15, 48.78, 45.02 | 48.49 | `849fca652165`, `42e022c163d5`, `f9170c22046e`, `863f8ddf2eb3` |
| 32,451 tokens | 64k | 50.32, 50.60, 51.33, 46.69 | 49.74 | `42128200c3ac`, `a2638b601521`, `6e515884d425`, `1796c0ff4876` |
| 32,451 tokens | 128k | 46.47, 47.35, 43.02, 51.01 | 46.96 | `374f8bed1541`, `127d9a0f699c`, `de515d5bdc30`, `20230ac78488` |

The 128k long-context mean is about 7% below its short-prompt mean, but the long-context
MTP samples are noisy (43.02–51.01 tok/s in that cell). The 32k and 64k long-context
means are close, and their sample ranges overlap. These data do not establish a stable
speed advantage for one static reservation. They do show that a short-KV reservation can
fit the tested 32k context; that says nothing about accepting longer contexts later.

## Residency, host transfer, and quality

`FT_ROUTE_BIAS=0.8` adds 0.8 to the decode router logits of each currently GPU-resident
expert before top-10 selection; the selected experts retain weights from their original
logits. Thus changing the slot count changes the resident mask that affects routing. The
short-prompt hashes are stable within each reservation but differ across reservations,
which is evidence of budget-dependent output behavior, not a direct route-ID count. Two
eager `FT_ROUTE_BIAS_TRACE` attempts (256 and 512 requested tokens) exited without writing
the trace artifact, so this investigation has no measured fraction of top-10 choices
replaced by the bias. No routing percentage is inferred from hashes.

The eager diagnostic used the same short prompt and 128k reservation, with
`FT_ROUTE_BIAS_TRACE=/tmp/ft-pack-bench/vramlend-routebias-eager-512.pt`, `--no-graph`,
`--decode 512`, and `--measure-runs 1`; it completed at 27.86 tok/s, but emitted no `.pt`
file. That instrumented rate is excluded from the performance table.

The packed host pool was unchanged and held all 12,288 experts. Prefill logs report 100%
of expert rows sourced from the host pool and 0.00 GiB disk reads. This isolates disk
misses, but not PCIe copies from pinned host memory on GPU-cache misses; no per-arm copy
byte counters were collected. Capacity, resident-biased routing, and H2D expert traffic
therefore cannot be separated further with these throughput samples.

Prior MTP quality evidence for this setup is a 24-question factual/code probe: bias 0 and
0.8 both scored 23/24 and missed the same item. That is only a gross-regression check, not
quality parity. Different output hashes across KV settings and across long-context repeats
also prevent treating this sweep as a quality comparison. See
[`flash-next-pinned-expert-pool.md`](flash-next-pinned-expert-pool.md) and
[`route-bias-quality.md`](route-bias-quality.md) for the existing probe limits.

## Avalon mechanism and FreeToken safety constraints

At the pinned Avalon revision, KV tails are attached once before the virtual pool base is
captured. The attach range is aligned to whole expert slots. A context increase rounds the
end row to a protected step; it stops lookahead, waits for prefetch and fills to drain,
stops cache rewarming and unpins hosted rows, evacuates cache entries, zeroes the newly
live KV bytes, and synchronizes before updating the live-row boundary. A decrease returns
only slots known free to the pool. Ordinary compute-buffer borrowing similarly drains the
fill queue, checks outstanding readers, evacuates the region, and tracks the lent block for
give-back.

FreeToken currently allocates `OffloadMoeCache` banks with `torch.empty`; packed prefill
double buffers alias the front of those arenas and invalidate any overlapping experts.
`rebuild_runtime_cache` is idle-only: it prevalidates geometry and budget, tears down CUDA
graphs, frees/reallocates the MoE and/or KV pools, then recaptures graphs. It cannot make an
old captured pointer safe after replacing it. The previous
[`prefill-cache-disruption.md`](prefill-cache-disruption.md) study measured 1.0–1.4 GiB
of cache residents invalidated by the existing prefill borrow, so any new lender must also
preserve staging-buffer ownership and ordering.

No lending prototype was made. Before aliasing KV memory to expert slots, a design would
need to prove all of the following on the serving path:

- Stable tensor and graph addresses while a KV tail is attached, with alignment and bounds
  valid for every packed bank and width class.
- Reclaim and zeroing before context growth, with cache maps, outstanding slot readers,
  fills, prefetch, and MTP verify work all drained in the right order.
- Per-request ownership under concurrency; one request's short KV tail cannot overlap
  another live request's rows.
- Prefix-cache references and prefill reuse cannot keep borrowed rows live after the
  current sequence has moved on.
- Eviction and restoration preserve LRU maps and never return a slot before its last graph
  or copy has stopped reading it.
- A failed allocation or graph recapture restores the old KV/cache mapping and leaves the
  engine serving.

This experiment used `max_running_requests=1` and did not exercise dynamic lending, multiple
live requests, borrowed-slot eviction, prefix reuse during a loan, or rollback. Those are
required safety checks, not properties inferred from the static reservation sweep.

## Reproduction

Remote host `192.168.1.61`; the benchmark source was the remote
`~/ft-pack-canon/python` tree (`PYTHONSAFEPATH=1`), with artifacts under
`/tmp/ft-pack-bench/`. The serial helper was `/tmp/vram-lending-serial5.sh`. Its effective
environment and command were:

The remote source snapshot had no `.git` metadata. SHA-256 hashes of
`cache_budget.py`, `offload_cache.py`, `route_bias.py`, `qwen3_5_moe/moe.py`, and
`bench_decode_moe.py` matched the local `flash-next` checkout at `4e64747`.

```bash
source ~/.venvs/ft714/bin/activate
cd /tmp
export PYTHONSAFEPATH=1
export PYTHONPATH=/home/ajkerchum/ft-pack-canon/python:/home/ajkerchum/ft-pack-canon/.deps
export LD_LIBRARY_PATH=/home/ajkerchum/ft-pack-canon/.lib
export CPATH=/home/ajkerchum/ft-pack-canon/.inc
export TVM_FFI_CACHE_DIR=/home/ajkerchum/ft-pack-canon/.tvmcache
export FT_TIER_PACK=1 FT_GPU_PACK=1 FT_TIER_PREWARM=1
export FT_ROUTE_BIAS=0.8 FT_ROUTE_BIAS_PREFILL=0
export FREETOKEN_DISK_TIER_GRAPH=1 FT_PREFETCH= FT_VERIFY_BUDGET=
export FT_SPEC_MIN_P=0 FT_SPEC_DEPTH=3 FT_SPEC_ADAPT=0
unset FT_QSA_PREFILL_SINGLE_STAGE

MODEL=/home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
DRAFT=/home/ajkerchum/models/Qwen3.8-Flash-Next-MTP-GGUF/MTP/mtp-Qwen3.8-Flash-Next-IQ2XSIQ4NL.gguf
python /home/ajkerchum/ft-pack-canon/benchmarks/bench_decode_moe.py \
  --model "$MODEL" --kv-cache-dtype turboquant_4bit_nc --ple-backend disk \
  --moe-host-cache-size 9500 --mem-ratio 0.96 \
  --max-seq-len "$KV" --kv-reserve-tokens "$KV" \
  --prompt-repeats "$REPEATS" --decode 256 --measure-runs 2 --greedy \
  --speculative-draft-tokens 3 --speculative-draft-path "$DRAFT" \
  --json "/tmp/ft-pack-bench/vramlend-${CONTEXT}-r${ROUND}-kv${KV}.jsonl"
```

For `CONTEXT=short`, `REPEATS=1`; for `CONTEXT=long`, `REPEATS=720` (32,451 prompt
tokens). `KV` was `32768`, `65536`, or `131072`. Each server was stopped by the benchmark
wrapper before the next arm. Before every launch, it checked that no benchmark/server was
running and that `amd-smi process` showed no nonzero VRAM use. `amd-smi monitor -v --csv
-w 1` recorded peak/free samples. The first arm order was 32768, 65536, 131072; the
second was reversed.

Tests: none run; no runtime code changed. The route-trace diagnostic was eager and is not
included in throughput results. After the last run, no serving or benchmark process
remained and the only `amd-smi process` entry reported 0.0 B VRAM.
