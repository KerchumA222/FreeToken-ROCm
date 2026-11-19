# DeepSeek V4.1 decode on the RX 6800: where a step goes and what moved it

DeepSeek V4.1 Flash (IST-DAS IQ2_XXS, 241 GB) streams its routed experts from disk through a pinned host pool, so a decode step is
part GPU kernels, part expert traffic. This note records where the step goes (profile of 2026-11-08), what each change was worth in a
back-to-back A/B, and how to repeat it. Starting point: bias 0.3/0.3 plus the graph tier, about 17 tok/s.

## Setting

RX 6800 (gfx1030, 30 WGPs) in a QEMU guest, 38 GB RAM, `--moe-host-cache-mem 24GiB`, TurboQuant 4-bit KV, `--memory-ratio 0.92`,
16k context, one request, graph decode (`FREETOKEN_DISK_TIER_GRAPH=1`). Speed is the streaming client
`benchmarks/dsv41_decode.py` (128 greedy tokens, 5-6 runs after a warm-up); quality is the 24-question probe
`benchmarks/dsv41_qa.py`. Every arm restarts the server. Run-to-run spread is about +-1 tok/s, so a single arm cannot show less than ~3%.
Launch recipe: `benchmarks/run_dsv41_flash.sh`.

## Where a 59 ms step goes

`FT_TORCH_PROFILE=6 FT_TORCH_PROFILE_TRACE=graph.json` writes the Chrome trace of six graph-replayed steps; `benchmarks/trace_gaps.py` and
`benchmarks/fusion_advisor.py` read it. Before any fusion (profiled step 71 ms, real step ~59 ms; the profiler inflates):

- ~4,000 kernels per step, about 93 per layer, with a constant **~4 us dispatch gap between every pair** (24k gaps, mean 4.9 us). That is
  ~20 ms of idle in a 71 ms step, and it is not host work.
- 3,342 of the kernels run under 10 us (12 ms of busy time). A removed kernel is worth ~6 us: the gap plus ~40% of its own time.
- Q5_K GEMVs are 11.9 ms of the step but already run at 330-440 GB/s of the card's 512; the routed-expert kernels are at 250-330 GB/s.
  Re-quantizing Q5_K to Q4_K would save at most ~2 ms and quantizes twice, so it was not tried.
- Expert admission is a GPU-to-host round trip per layer (D2H ids, doorbell, host thread, H2D slots, then the PCIe copy). A layer with no
  GPU-cache miss pays ~50 us. A layer with a miss waits for the host thread, and almost all of that wait is the **disk read of a host-pool
  miss**: ~3 ms per expert through the real path against ~2.0 ms raw `preadv` (the disk tops out near 4-5 GB/s with 2-3 requests in flight).
  Steady state is 1-2 such reads per step, 3-6 ms. Reading each tensor of a bank as its own job (commit 881353e) took 3.33 to 3.15 ms
  per read; the rest is the disk. More host RAM is a poor lever: +17% pool slots cut disk reads 9% and gave +3% tok/s.

## What moved it (tok/s, QA 24/24 in every arm unless noted)

| change | flag | result |
|---|---|---|
| router bias built inside the router kernel | `FT_FUSE_ROUTER_BIAS` | 17.7 vs 16.9 base |
| one q8_1 quantization shared by `wq_a`/`wkv` and the shared expert's gate/up | `FT_FUSE_SHARED_Q8` | 17.3 |
| the 8 packed `wo_a` groups as one expert-style GEMV | `FT_FUSE_WO_A` | 18.0 |
| all three | | 17.8 mean, 18.4 median (+5-8%); kernels 3,995 to 2,995 |
| norm kernels write the weight dtype | `FT_FUSE_NORM_CAST` | within noise alone |
| TurboQuant KV store as one kernel | `FT_FUSE_TQ_PACK` | within noise alone |
| TurboQuant q/o rotations as one kernel each | `FT_FUSE_TQ_ROTATE` | 29 us tuned (62 us untuned) |
| indexer position-to-row map as one kernel | `FT_FUSE_INDEXER_ROWS` | within noise alone |
| all seven, back to back against the first three | | 18.05/18.33 to 19.58/19.95 (+8.7%); kernels 2,423, profiled step 58.0 ms |
| the sublayer boundary + norm + router as one barrier kernel | `FT_FUSE_BARRIER` | 28.4 to 20.0 us per layer in isolation |
| a kernel does the graph admission handshake (host thread unchanged) | `FT_ADMIT_KERNEL` | admission nodes per layer 8 to ~3 |
| the norm also emits the q8_1 blocks for the next GEMVs | `FT_FUSE_NORM_Q8` | one quantize launch less per use |
| those three together, 15 runs x 2 interleaved against the seven-fusion base | | 19.71 vs 19.81 tok/s (+0.5%, noise); kernels 2,423 to 1,987 |

The last three removed 436 kernels per step (idle gaps 13.2 to 11.5 ms in the profile) but the effect is below what a 15-run A/B can see
(the two base arms alone differ by 0.66 tok/s), so they stay off by default. Lessons from building them: `libdevice.div_rn` does not exist
on the HIP backend (use `tl.math.div_rn`), a Triton kernel that covers a row with a power-of-two block must mask its stores to the real row
(the q8 norm overran its output by 96 blocks and faulted only inside a captured graph), and `pgrep -f` inside an ssh command matches its own shell.

Against no fusion at all that is about +17%. The four newer fusions are each 40-240 kernels, so each is below the noise alone; they show up
combined.

Route skip (`FT_ROUTE_SKIP`, see `route-skip.md`) is the largest single lever, because it removes expert copies, compute and disk reads
together. With all seven fusions on, five runs each:

| setting | tok/s | QA |
|---|---|---|
| bias 0.3/0.3 | 18.0 / 18.2 | 24 |
| skip 0.25, no bias | 22.4 | 24 |
| skip 0.35, no bias | 22.5 | 23 |
| skip 0.25 + bias 0.3/0.3 | 21.3 | 23 |
| host-aware skip 0.5 + bias 0.3/0.3 (`FT_ROUTE_SKIP_HOST=1`) | 19.5 | 22 |

Greedy decoding is not repeatable here (routing depends on cache state), so one 24-question run cannot judge quality; see the next section.

## Is skip safe? Five QA repeats and the long math set per setting

All seven fusions on, `benchmarks/dsv41_qa.py` x5 and `/tmp/dsv_long_qa.py` (5 competition-style problems, up to 2,500 tokens, thinking on):

| setting | QA scores (of 24) | long math | decode tok/s |
|---|---|---|---|
| bias 0.3/0.3 | 24, 24, 24, 24, 24 | 5/5 | 19.0-19.7 |
| skip 0.25, no bias | 23, 23, 23, 22, 23 | 5/5 | 22.4-25.0 |
| skip 0.35, no bias | 22, 23, 23, 23, 22 | 5/5 | 24.1-25.5 |

Skip is about +20% faster and costs a small, repeatable loss of exactness on character-level tasks: "spell necessary backwards" is wrong in
every skip run (an extra c) and right in every bias run, and `print('-'.join(sorted('cab')))` failed in two. The math problems all pass, but
the reasoning length varies more under skip (758 against 162 tokens on 7^100 mod 13). The end-to-end check is the backend-upgrade agent task
(bias 1.0 passed it in 87 minutes, 250/250 tests). `FT_ROUTE_SKIP_LAYERS=lo-hi` restricts skip to a layer range, to find which layers cause the loss.

## End-to-end: the backend upgrade task with skip 0.25 (2026-11-09)

Same task, harness and server settings as the bias 1.0 run that passed (87 minutes, 250/250), now with all seven fusions, `FT_ROUTE_SKIP=0.25`, no bias,
128k context, `--memory-ratio 0.85`. Generation ran 16-21 tok/s with 49-52% of routes dropped. **The run hit its 3-hour cap (exit 124) without committing**: 173 turns,
143 tool calls, 92 of them before the first edit (53 `WebFetch` calls of NuGet metadata pages, each routed through the local model). At the cap it had edited 10 files
but had never built, and the working tree does not build: it moved Microsoft.CodeAnalysis.CSharp to 5.9.0, which the source generator cannot load (CS9057), the same trap
the passing runs found by building and pinned at 5.0.0. One run cannot attribute this to skip (run-to-run spread on this task is about 2x, and the long research phase is a
trajectory choice), but it matches the slow, no-commit trajectory of skip 0.25 on Flash-Next, so skip 0.25 is not adopted for agent use without a bias-0.3 control run on the same harness.

## The host side: why the GPU idled 1.7 ms between steps

`top` shows one core at 100% in the server. That is the engine thread busy-waiting for the GPU (97% of its samples are in the HSA runtime's
`BusyWaitSignal::WaitRelaxed`; `perf record -t TID`), plus the HSA async-events thread and our `HostCall` poller spinning; none is work. The real host
cost was GPU idle between decode steps, measured without the profiler by recording GPU events around each replay (`FT_STEP_TIMING=100`): 1.6-2.0 ms of
a 50 ms step. `FT_LOOP_TIMING=100` showed `_schedule_next_batch` taking the whole step (the overlap loop was not overlapping), and splitting it
found two causes:

- `DSV41SparseAttnBackend.prepare_metadata` built a CUDA tensor from a Python list, a synchronous pageable copy on the scheduler stream, which the overlap loop
  has just ordered after the engine stream, so it blocked the host until the step in flight finished (48 ms per step). Now a pinned source and a
  non-blocking copy: scheduling takes 0.65 ms.
- The Engram embedding fill needs each step's sampled token, so with the row store in its launch-gating mode every launch waited for the previous token, then
  hashed and read rows from disk before the graph could start. The overlapped "wait-sync" mode (the graph starts and stalls on a flag at each Engram layer
  until the fill signals) was never selected on ROCm 7.14, because that runtime executes a native `hipStreamWait/WriteValue64` during capture without recording a
  graph node and the row store's probe counted nodes. The row store now uses the explicit batch-memop nodes the CPU-MoE and host-call handshakes already used
  (`gpu_sync_hip.cpp`) while capturing. GPU idle between steps: 1.7 ms to 0.2 ms; 15 runs x2 interleaved, launch-gating 19.79 against wait-sync 20.17 tok/s (+1.9%), QA 24/24.
  `FREETOKEN_ENGRAM_SYNC=gate` restores the old mode. The same change makes Flash-Next's PLE disk path wait-sync on this runtime.

## Tools

- `benchmarks/fusion_advisor.py TRACE --steps N [--eager EAGER_TRACE]` finds the repeated chains of small kernels, cuts them at library GEMVs,
  long kernels and host ops, prices each from the measured gaps, and names the Python lines (from an eager trace made with
  `FT_TORCH_PROFILE_STACK=1`; `ds-serve.sh` hardcodes the graph switch, so use a copy with `FREETOKEN_DISK_TIER_GRAPH=0`). On the unfused trace it
  rediscovers the fusions above; on the fused trace it lists ~4.5 ms (8%) still available.
- `python/freetoken/kernel/triton/barrier_fusion.py` runs a recorded chain of Triton launches as one persistent kernel with atomic grid barriers
  between the stages. A grid barrier costs 0.5-0.8 us on this GPU (`benchmarks/barrier_fusion_proto.py`: 12 dependent stages 64.7 to
  19.4 us in a captured graph), against 2.7 us for an empty dependent graph node. On the real FFN prologue (mHC boundary, norm, router GEMV, expert
  selection; `benchmarks/barrier_fusion_segment.py`) it takes 28.4 to 20.0 us per layer, 0.34 ms per step, less than the trace gap suggests
  because dependent nodes overlap more than 4 us. Traps: 8 warps per program or 30 programs lose the gain; more programs than fit resident deadlock
  until the spin limit. Defaults are 4 warps and 60 programs; `FT_FUSE_BARRIER=1` wires it into the block's boundary/norm/router.
- External compilers surveyed (Mirage MPK, the Hazy megakernel, TorchInductor, TVM Relax, tinygrad, IREE, Luminal): none takes ggml quantized
  GEMVs plus host-admission ops on gfx1030, so the fusion layer stays on our own Triton kernels.

## Reproducing

```
FT_TORCH_PROFILE=6 FT_TORCH_PROFILE_SKIP=60 FT_TORCH_PROFILE_TRACE=graph.json  <server env>   # then one decode request
python benchmarks/fusion_advisor.py graph.json --steps 6 --eager eager.json
```
