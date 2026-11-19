# Flash-Next Coder prefill profile

Measured 2026-10-30 on the RX 6800 (`gfx1030`), ROCm 7.14 userspace, Python 3.12,
PyTorch 2.11, in the 39 GiB guest. The model is the pruned 256-expert, 48-layer
Qwen3.8 Flash-Next Coder IQ1_M GGUF. All profile runs used pinned and packed host/GPU
expert pools, prewarm, 9,500 host slots, memory ratio 0.96, TurboQuant 4-bit KV with
128k reservation, prefill route bias 0, decode bias 0.8, and the 3-token MTP sidecar.
Profiling used eager mode (`--cuda-graph-max-bs 0`).

## Existing cold-prefill measurements

These are the already completed interleaved cold-prefill runs. Do not compare the
profile-run wall times below directly: eager mode and `torch.profiler` add overhead.
Times are seconds; actual prompt token counts are shown.

| Configuration | ~2,471 tokens | ~10,077 tokens | ~40,285 tokens |
|---|---:|---:|---:|
| Old default, no MTP, 2,048 host slots, ratio 0.90 | 6.86, 8.28 | 23.42, 23.47 | 85.62, 85.89 |
| Pinned + packed, no MTP, 9,500 slots, ratio 0.96 | 6.47, 6.01 | 21.70, 21.29 | 78.95, 78.27 |
| Pinned + packed + MTP, current recipe | 6.79, 6.71 | 20.83, 20.64 | 76.25, 76.42 |

The 40k current-recipe runs are 528 and 527 tok/s. The server reported 100% of
expert rows served from the host pool, zero disk reads, and 0.0% of rows from the GPU
cache. Prefill remains GPU-bound after the host-pool fix.

Raw measurements and logs are on the bench host under
`/tmp/ft-pack-bench/prefill-{def-plain,pin-plain,pin-mtp}-r{1,2}.{json,server.log}`;
the complete interleaved output is `/tmp/ft-pack-bench/prefill-matrix.log`.

## Eager profile

The prefill budget asks for 8,192 tokens, but startup's activation probe fits 7,680
tokens at 201 KiB/token plus 73 MiB, with about 1.7 GiB free. Both captured forwards
had input shape `[1, 7680, ...]`: the first target chunk, then the next chunk after
7,680 tokens of prior context. The long prompt was 25,128 actual tokens. The harness
also sends a short warm request before the measured prompt; the profiler skip count
accounts for it.

Values below come from the profiler's summed event durations. Kernel and operator
rows overlap and must not be added as if they were disjoint. `aten::mm` / `aten::bmm`
are operator totals, while `rocBLAS GEMM` is a kernel-name bucket; they describe
overlapping work at different levels.

| Profile item | First chunk | Later chunk | How to read it |
|---|---:|---:|---|
| `_qsa_sparse_paged_gqa_splitk_kernel` | 4.993 s | 5.027 s | 34.2% of summed CUDA time; 13 launches |
| `aten::mm` | 2.283 s | 2.286 s | Dense and other MM operator work; major 7,680-row shapes account for about 1.40 s |
| `aten::bmm` | 2.414 s | 2.392 s | Batched MM operator work; overlapping operator total |
| `Cijk_*` rocBLAS GEMM kernels | 4.697 s | 4.676 s | Kernel-name aggregate; includes work also counted by MM operators, so it is not an additional cost |
| `fast_index_copy_multi` expert slot copies | 1.087 s | 1.086 s | 49 launches per forward |
| GDN kernels | 0.849 s | 0.853 s | Sum of identified GDN kernels; enclosing `ChunkGatedDeltaRuleFunction` CUDA total is 1.395 / 1.391 s |
| Quantize/dequantize kernels | 0.576 s | 0.573 s | Trace-name bucket |
| Server-reported chunk wall time | 13.13 s | 13.24 s | Corresponding `disk tier prefill` log entries |
| GPU event span | 13.900 s | 14.018 s | First to last GPU event |
| GPU event union busy time | 13.680 s | 13.809 s | 98.4% / 98.5% of the span; gaps are 220 / 209 ms |

The four largest dense `aten::mm` shapes were `[7680,6144] x [6144,2560]`,
`[7680,2560] x [2560,10240]`, `[7680,2560] x [2560,16384]`, and
`[7680,10240] x [10240,336]`. Together they took about 1.40 s. The profiler does not
separate grouped expert GEMMs cleanly from the generic batched/MM and `Cijk_*` buckets;
the values above preserve that ambiguity rather than assigning the whole GEMM total to
experts.

`fast_index_copy_multi` intervals overlap other GPU kernel intervals for 924 ms
(85.0%) in the first trace and 882 ms (81.2%) in the later trace. This is temporal
overlap from Chrome trace timestamps, not a claim that all copy traffic is hidden or
that the transfers achieve peak PCIe bandwidth. The trace reports only about 11 ms of
explicit `gpu_memcpy` event duration per chunk; it does not expose the byte count for
the custom pinned-pool staging kernel, so a defensible PCIe or weight-bandwidth roofline
cannot be calculated from these captures. Sampling is not a material isolated row.
MTP was enabled, but its head cost is not separately attributable in these tables.

The profiler's CPU `aten::item` and `_local_scalar_dense` totals are about 12.1 s per
forward. They overlap GPU execution and include synchronization behavior, so they are
not evidence of an extra 12 s of CPU-only work. No per-kernel idle gap larger than the
aggregate ~0.21 s outside GPU events was evident.

Profile reports, traces, and corresponding server logs are retained on the bench host:

- `/tmp/ft-pack-bench/profile-first-chunk.txt` and `.trace.json`
- `/tmp/ft-pack-bench/profile-later-chunk.txt` and `.trace.json`
- `/tmp/ft-pack-bench/prefill-profile-first-chunk.server.log`
- `/tmp/ft-pack-bench/prefill-profile-later-chunk.server.log`

The first exploratory captures (`profile-first` and `profile-later`) were discarded
from the analysis after the trace shapes showed that the short harness warm request had
consumed the profile window. The reports listed above use corrected skip counts.

## Ranked opportunities

The estimates below are hypotheses, not measured improvements. The observed 98% GPU
event occupancy means idle-gap removal has little headroom; the best prospects are in
the large compute buckets.

1. **Tune QSA prefill attention for long prompts.** Measured QSA split-K kernels take
   4.99-5.03 s per 7,680-row chunk, about 34% of summed device time. Moving from the
   first chunk to the next chunk at roughly 7.7k prior tokens adds only 35 ms (0.7%)
   in this pair, so context growth is not yet the dominant measured difference. A 20%
   reduction would save about 1.0 s per full chunk; over a 40k prompt with roughly five
   full chunks that is an estimated 5 s, or about 6-7% of the current 76 s TTFT. That
   requires an attention-kernel change and a longer-context check before treating the
   estimate as transferable.
2. **Separate and tune the GEMM paths.** `aten::mm` and `aten::bmm` account for 2.28 s
   and 2.41 s respectively, while the GEMM kernel-name bucket sums to 4.68-4.70 s and
   overlaps those operators. The dense activation shapes alone account for about
   1.40 s. If 20-25% of the 4.7 s aggregate proves optimizable, the ceiling is roughly
   0.9-1.2 s per full chunk. First add call-site attribution for dense versus grouped
   expert GEMMs; this profile cannot safely assign their separate shares.
3. **Reduce expert staging work only if it does not reduce overlap.** The slot-copy
   kernel sums to 1.09 s per chunk, but 81-85% of that duration overlaps other GPU
   kernels in the trace. The exposed portion is at most about 0.16-0.20 s per chunk
   under this timeline estimate, so this ranks below attention and GEMM work. Test
   next-layer pre-staging only with an A/B that preserves copy/compute overlap.

Increasing chunk size is a lower-priority hypothesis: it could reduce per-layer
chunk-boundary work, but the measured fit is already 7,680/8,192 tokens and GPU
occupancy is high. A larger chunk also increases activation memory and may increase
expert work per layer. The MTP head and sampling are not independently measured as
large prefill costs here.

No prototype was made. The best candidate, QSA prefill, requires a bounded kernel
change and correctness comparison before its payoff can be established; this
investigation only profiles and ranks it.

## Reproduction

Use the canonical `flash-next` tree mirrored to the bench host and its prepared
`/tmp/prefill-arm.sh` harness. The harness selects the tuned pinned/packed recipe with
`PACK=1`, `HOST_SLOTS=9500`, `MEMR=0.96`, and `DRAFT=1`. Before each GPU run, confirm the
host has no server or benchmark process. Run the commands serially and let the harness
stop the server.

```bash
ssh 192.168.1.61 'pgrep -af "[f]reetoken.cli serve|[b]ench_"'
ssh 192.168.1.61 'FT_PROFILE_PHASE=prefill FT_PROFILE_DECODE=1,1,/tmp/ft-pack-bench/profile-first-chunk.txt FT_PROFILE_TRACE=1 FT_PROFILE_SHAPES=1 FT_PROFILE_ROWS=100 GRAPH_BS=0 LENGTHS="8000" RUNS=1 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 /tmp/prefill-arm.sh profile-first-chunk'

ssh 192.168.1.61 'pgrep -af "[f]reetoken.cli serve|[b]ench_"'
ssh 192.168.1.61 'FT_PROFILE_PHASE=prefill FT_PROFILE_DECODE=2,1,/tmp/ft-pack-bench/profile-later-chunk.txt FT_PROFILE_TRACE=1 FT_PROFILE_SHAPES=1 FT_PROFILE_ROWS=100 GRAPH_BS=0 LENGTHS="20000" RUNS=1 HOST_SLOTS=9500 MEMR=0.96 PACK=1 DRAFT=1 /tmp/prefill-arm.sh profile-later-chunk'
```

The harness runs through `~/ft-pack-canon` with the private bench environment paths
(`PYTHONPATH`, `CPATH`, `LD_LIBRARY_PATH`, and `TVM_FFI_CACHE_DIR`). `FT_PROFILE_DECODE`
skips one prefill for the first measured prompt chunk (the short warm request), and
two for the second chunk (warm request plus first measured chunk). Confirm the report
shape table contains `[1, 7680, ...]` and inspect the server log for actual chunk
duration. Both servers exited after the runs; the final required process check returned
no matching process.
