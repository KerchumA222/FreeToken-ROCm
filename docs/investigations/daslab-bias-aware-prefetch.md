# Bias-aware expert prefetch on Qwen3.8-Flash-Next

**Status:** selection is bias-aware, and its top-k/filter work now has a fused Triton
prototype. The prototype cuts predictor microbenchmark time by 32-51%, but the end-to-end
TG change is within run-to-run variation. Keep `FT_PREFETCH` off by default for now.

## Change

Qwen3.8 lookahead previously ranked raw target-router logits, then removed experts already
resident on the GPU. Actual generation applies `FT_ROUTE_BIAS` before top-k, so raw guesses
could include nonresident experts that the biased target route would displace. The
lookahead now uses the same resident-biased top-k selection and filters resident experts
before staging reads. An optional probability floor still uses probabilities from the
original router logits, as routing weights do.

## Test setup

Hardware: AMD Radeon RX 6800 16 GiB, ROCm 7.2, on the KVM guest at `192.168.1.61`.
Checkpoint: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`, IQ1_M. Each arm used
generation bias 1, prefill bias 0, TurboQuant 4-bit KV, 262,144-token KV reservation,
2,048 host expert slots, disk PLE, graph batch size 1, four 300-forward warmups, then two
32,664-token prompts with 299 sampled decode intervals each. The second prompt reused its
prefix, so only TG is compared here. Each profile started a fresh server.

| Run | `FT_PREFETCH` | 32k TG samples | Mean |
| --- | --- | --- | ---: |
| A, off | off | 15.38, 19.07 tok/s | 17.23 tok/s |
| A, lookahead | `1,20` | 14.23, 14.41 tok/s | 14.32 tok/s (-16.9%) |
| B, off control | off | 16.89, 16.78 tok/s | 16.84 tok/s |
| B, lookahead | `1,5` | 15.39, 16.09 tok/s | 15.74 tok/s (-6.5%) |

The repeat off control was close to run A's off mean, though each condition has only two
timing samples and the arms were not randomized.

## What the counters say

With `1,20`, host-tier stalls fell from roughly 75-94% of ensures to 20-23%. In the last
reported window it started 34,593 prefetch reads, of which 5,761 were used (16.6%). With
`1,5`, stalls were about 67-79%; in the last window 1,644 of 2,299 prefetch reads were
used (71.5%). Reducing K made predictions much more selective and narrowed the TG loss,
but still did not beat the off control.

The AMD-SMI GFX samples peaked at 99% in all four arms; there were no 100% samples. The
selector microbenchmark on the RX 6800 used synthetic FP32 logits in a captured HIP graph
with 512 experts, K=20, and 30% resident experts. The old raw selector took a 41.73 us
median; the bias-aware selector took 46.82 us, a 5.09 us delta per predicted layer. This
isolates selector work: it excludes the lookahead GEMV, host callback, and disk reads.
PCIe bandwidth remains unavailable from this VM's AMD-SMI counters.

## Bottleneck isolation

On 2026-10-04, I ran a compute-only arm with the same 32k workload and `FT_PREFETCH=1,20`,
but replaced `stage_prefetch` with a no-op. It still ran the lookahead router GEMV and
bias-aware candidate selection; it did not copy predictions to the host tier or schedule
expert reads. The off control measured 19.00 and 19.06 tok/s; compute-only measured 17.92
and 15.96 tok/s. This is a one-pair signal, not a precise estimate, but it shows that disk
reads are not required for the slowdown. In the separate real-prefetch run, K=1 measured
15.81 and 16.14 tok/s against 18.68 and 19.12 off. K=20 with a `p_min` of 1.1 (no valid
predictions, while still running the probability-floor path and host handoff) measured
13.78 and 15.78 tok/s. These small samples varied substantially, so treat their exact
percentages as directional.

AMD-SMI sampled 99% peak GFX utilization and 89.6% peak VRAM occupancy in every arm; the
two full profile windows averaged 65-76% GFX because startup and prefill are included.
During decode samples GFX was typically 98-99%. This puts lookahead work on an already
busy GPU. The host-tier ensure stall fraction stayed roughly 73-85% in off and compute-only
windows, so the no-op predictor did not relieve disk-tier misses.

A captured HIP microbenchmark used the model-shaped FP16 GEMV ([1, 2560] by [512, 2560],
kernel config [2, 1024, 2]) with synthetic weights and a 30% resident mask. The GEMV alone
took 15.43 us. The full bias-aware predictor took 43.73 us at K=1, 49.35 us at K=5, and
50.67 us at K=20. Against the same benchmark's raw selector, the bias-aware selection
added only 1.24 us at K=1, 0.08 us at K=5, and 1.77 us at K=20. Most cost is therefore the
additional target-router GEMV and the selection pipeline, not the bias margin itself.
Reducing K from 20 to 1 saves about 7 us per predicted layer in this microbenchmark, while
the GEMV remains; K=5 saves little versus K=20.

The evidence points to GPU-side prediction competing with saturated decode as the primary
cost, with host staging / read scheduling an additional cost that is not cleanly isolated
by these short end-to-end samples. A productive optimization would fuse the target-router
GEMV with bias-aware top-k/residency filtering, or run prediction only on selected layers.
Simply shrinking K to 5 is unlikely to help compute; K=1 reduces some selection work but
cannot remove the extra GEMV. Keep prefetch disabled for throughput until an optimized
predictor demonstrates a repeatable win.

## Fused selector prototype

The first fusion step keeps the existing target-router GEMV, but combines resident-bias
application, top-k selection, and filtering of already-resident experts into one Triton
kernel. This replaces the previous bias kernel, framework top-k, resident gather, and
masking operations. On the RX 6800, model-shaped synthetic FP16 inputs measured:

| K | Unfused predictor | Fused predictor | Saved per prediction |
| ---: | ---: | ---: | ---: |
| 1 | 44.03 us | 21.55 us | 22.48 us (51%) |
| 5 | 49.74 us | 24.40 us | 25.34 us (51%) |
| 20 | 50.96 us | 34.71 us | 16.25 us (32%) |

An end-to-end matched run compared off, fused compute-only K=5 (staging suppressed), and
fused real-prefetch K=5. TG samples were 16.60/17.02 tok/s off (16.81 mean), 16.22/16.78
(16.50 mean) compute-only, and 16.31/16.43 (16.37 mean) with staging. This suggests the
fusion removed most of the predictor-only penalty, but neither predictor arm beat off in
this run. There were only two samples per arm; the 0.3-0.4 tok/s gap is within the range
of earlier run-to-run variation. GFX peaked at 99% and VRAM at 89.6% in all three arms.
The benchmark server was stopped after the run.

The fused selector uses a deterministic lowest-index tie break. PyTorch may choose a
different expert when low-precision router scores tie at the top-k boundary; for this
prefetch-only choice, either tied expert is eligible. The GPU test checks top-k eligibility
instead of relying on PyTorch's tie ordering.

## CPU predictor and read-pool follow-up

Moving lookahead prediction to the CPU avoids extra GPU kernels, but has not produced a
repeatable TG win. With generation bias 1, prefill bias 0, and the same warmed 32k workload,
the CPU K=5 arm averaged 17.10 tok/s across two paired runs, versus 17.32 off. CPU K=10
using the shared disk pool measured 16.10 versus 16.89 off. A separate two-worker pool for
speculative reads made K=10 effectively even: 17.07 versus 17.01 off. K=10 with prediction
on every second layer measured 16.81 versus 18.16 off. These are two-sample comparisons;
the pair-to-pair spread is large, so small differences are not meaningful.

K=10 did improve cache counters: stalls fell from about 75% to 55-61%, and the number of
misses per 4,800 admissions fell from about 7,100 to 3,900-4,600. However, prefetch wait
time was only 0.1-0.2 seconds per 4,800 admissions. At K=20, stalls fell to 35-38% and
misses to 2,600-3,300, but only 4,400-6,700 of roughly 18,000-22,000 speculative reads
were used. The CPU K=20 arm averaged 14.12 tok/s versus 18.25 off, with 0.5-1.2 seconds
waiting on prefetches per 4,800 admissions. Lower miss counts alone are not a useful TG
target when the guesses create extra reads and waits.

The separate prefetch pool is available as opt-in `FT_TIER_PREFETCH_READ_WORKERS=N`; its
default is 0, preserving the original shared-pool behavior. `FT_PREFETCH_LAYER_STRIDE=N`
limits prediction to every Nth source layer and defaults to 1. The stride-2 experiment did
not improve TG. Raw CPU profiles are under `/tmp/daslab-prefetch-cpu-spin-20261004`,
`/tmp/daslab-prefetch-cpu-spin-repeat-20261004`, `/tmp/daslab-prefetch-cpu-spin-k10-20261004`,
`/tmp/daslab-prefetch-cpu-spin-k10-isolated-20261004`,
`/tmp/daslab-prefetch-cpu-k10-stride2-20261004`, and
`/tmp/daslab-prefetch-cpu-k20-isolated-20261004` on the test machine.

## Follow-up: router/gate fusion and K=5 read isolation

On 2026-10-04, an optional side reduction was added to the RX 6800's router GEMV: its first
expert tile also computes the shared-expert sigmoid gate from the same input, removing the
separate gate kernel at decode. This is mathematically safe before routed experts mutate the
input, and the GPU kernel plus Qwen4Exp decode-path tests passed (4 passed). It did not show a
TG win. No-prefetch runs were noisy: 16.63/19.12 tok/s without the fusion and 16.38/16.01
with it. With gate fusion enabled, shared-pool CPU K=5 measured 16.04/16.21 versus
17.83/20.21 off. Keep the option opt-in as `FT_FUSE_ROUTER_GATE=1`; the default is off.

K=5 CPU prediction with an isolated two-worker read pool also failed to beat off: 16.03/16.31
versus 17.82/20.35 tok/s. The prefetch arm reduced misses from about 7,500 to 5,800 per
4,800 admissions, but remained slower. These paired runs are noisy, but the repeated direction
matches the earlier K=5/K=8 results: fewer host misses are not translating into faster decode.
Profiles are under `/tmp/daslab-router-gate-fusion-off-20261004`,
`/tmp/daslab-router-gate-fusion-on-20261004`,
`/tmp/daslab-prefetch-cpu-k5-routergate-fusion-20261004`, and
`/tmp/daslab-prefetch-cpu-k5-isolated-20261004` on the test machine.

A 4,096-slot host pool (10.16 GiB pinned, up from 5.08 GiB at 2,048 slots) reduced off-arm
misses to about 4,100 per 4,800 admissions and stall rate to 55%, versus about 7,500 misses
and 72-82% stalls at 2,048 slots. CPU K=5 made almost no further counter improvement at this
size (about 4,000 misses, 55% stalls) and averaged 16.98 tok/s against 20.19 off. CPU K=1
averaged 16.60 against 17.65 off. The off samples themselves varied widely, so the larger
pool's TG effect needs a repeat, but neither predictor setting showed a win. The 4,096-slot
allocation filled the guest's 4 GiB swap; steady-state swap-in/out was near zero, roughly
19-22 GiB remained available, and stopping the server released the pinned pool and restored
36 GiB available RAM. Profiles are under `/tmp/daslab-hostcache-4096-cpu-k5-20261004` and
`/tmp/daslab-hostcache-4096-cpu-k1-20261004`.

An opt-in `FT_PREFETCH_CPU_ONLY_ON_MISS=1` refinement now skips CPU prediction if every
expert demanded by the current layer is already in the host pool. Its admission tests pass in
both host-node and spin modes. At 4,096 slots it skipped prediction on roughly 45% of calls,
but K=5 still measured 18.32 tok/s versus 19.12 off (17.60/19.05 versus 17.05/21.19 by
prompt position). This also did not produce a repeatable TG win. The miss-gated profile is
under `/tmp/daslab-hostcache-4096-cpu-k5-missgated-20261004`.

The GPU reached 98-99% GFX utilization during decode in these runs, with roughly 89.5% VRAM
occupied. This points to compute/critical-path contention, not storage bandwidth, as the
constraint on adding prediction work. A skipped-expert-softmax micro-optimization was also
tested once but looked slower and was reverted; it is not included in the working tree.

## Async predictor overlap check

On 2026-10-04, an async K=5 predictor was measured with `FT_PREFETCH_ASYNC=1` and a 4,096-slot
host pool. It computes the target router GEMV on the auxiliary stream while the current layer
continues, then stages the candidates after an event. The off arm measured 19.31/20.47 tok/s
(19.89 mean); async K=5 measured 15.95/17.13 tok/s (16.54 mean, -16.9%). The prompts,
generation bias (1), prefill bias (0), cache size, and two-sample layout matched between arms.
There were no server errors. The asynchronous scheduling therefore did not hide enough
predictor or read-path work to offset its remaining GPU/host overhead in this run. Peak GFX
was 99%, VRAM peaked at 89.6%, and swap remained unchanged; stopping the server restored
about 36 GiB host memory availability. Raw output is under
`/tmp/daslab-async-prefetch-retry-20261004` on the test host.

An attempted `rocprofv3 --kernel-trace` run failed during ROCm graph startup with an
unspecified launch failure and left no trace files. Its orphaned worker was cleaned up before
the async run; port 8141 and the GPU were confirmed free before retrying the benchmark.

Other promising approaches, in descending implementation complexity:

- Increase the GPU expert-cache budget and measure its trade against TurboQuant KV capacity.
  Host-cache growth cuts disk-tier misses, but did not establish a TG win. Removing GPU-tier
  misses directly is a stronger next experiment if some context headroom can be traded for
  resident experts.
- Profile and optimize the IQ1_M expert GEMM/dequant path. Decode is already near full GFX
  utilization, so reducing work on the existing critical path offers more headroom than
  adding another predictor kernel.
- Reduce serialized demand-read latency: stage predictions in isolated scratch slots so
  reads can overlap current-layer admission without racing the shared LRU/slot allocator.
  The current isolated read pool reduced misses but did not improve TG.
- Fuse the target-router GEMV with bias-aware selection. The selector alone is already fused
  and faster in isolation, but removing the extra GEMV is the remaining kernel-fusion
  opportunity; a tiled partial-top-k design still needs a cross-tile merge.
- Try CPU/hybrid expert execution for a controlled subset of misses to use spare host compute
  and avoid moving those expert rows to the GPU. This needs a layer-level TG A/B because CPU
  GEMM may be slower than the current disk-to-GPU path.
- Replace the target GEMV with a cheaper predictor/proxy calibrated from route traces. This
  has more quality risk and should follow work on the admission critical path.

## Verification and artifacts

- `uv run pytest tests/models/test_route_bias.py -q`: 5 passed; GPU tests skipped locally.
- The same test file on the remote RX 6800/ROCm: 17 passed, including the fused selector
  on fp16, bf16, and fp32 for K=1/5/20.
- Current local regression set: 12 passed, 65 GPU-dependent skipped. Remote RX 6800 checks
  passed for the router/gate fusion (4 passed) and miss-gated admission behavior (2 passed).
- `py_compile` and `git diff --check` passed. Ruff was unavailable in the local environment.
- The follow-up cause-isolation profiles are on the remote machine under
  `/tmp/daslab-prefetch-cause-20261004` and `/tmp/daslab-prefetch-compute-only-20261004`.
- Fused-selector end-to-end profiles are under `/tmp/daslab-prefetch-fused-20261004`.
- The model-shaped predictor microbenchmark is
  [`bench_prefetch_predictor.py`](../../benchmarks/route_bias_profile/bench_prefetch_predictor.py).
- Raw profiles are on the remote machine under
  `/tmp/daslab-prefetch-bias-aware-20261004` and
  `/tmp/daslab-prefetch-bias-aware-k5-20261004`.
- The benchmark harness and selector microbenchmark are
  [`run_prefetch.py`](../../benchmarks/route_bias_profile/run_prefetch.py) and
  [`bench_prefetch_selector.py`](../../benchmarks/route_bias_profile/bench_prefetch_selector.py).

The fused selector is a promising kernel-level improvement, but real prefetch still has no
demonstrated TG win. Keep prefetch disabled for throughput pending a repeatable gain. The next
work should target true routing fusion and the serialized admission/read path, not simply
increase K.

## Decode route-weight/reduction fusion

On 2026-10-04, the GGUF decode path's final `routes * topk_weights` followed by `sum(top_k)`
was replaced by one deterministic Triton kernel. It rounds each weighted route to the route
output dtype, then accumulates routes in fp32, matching the two-operation reference within
one low-precision ULP. The kernel passed HIP tests for fp16, bf16, and fp32, including graph
capture/replay.

On the RX 6800, a HIP-graph microbenchmark at `[tokens=1, top_k=10, hidden=2560]` measured
16.11 us for the original two PyTorch operations and 5.09 us for the fused kernel (3.17x for
this slice). A matched full-model run at 32k input measured 15.95/18.42 tok/s with the old
reduction and 16.66/20.88 tok/s fused, +9.2% on the two-sample means (17.19 to 18.77 tok/s).
Both prompt-position samples improved, but end-to-end TG is noisy and this is one paired run;
repeat before treating the exact gain as stable. `FT_GGUF_FUSED_ROUTE_REDUCE=0` restores the
reference path. The server was stopped after the run and the GPU is free. Raw profiles are
under `/tmp/daslab-weighted-reduce-retry-20261004` on the test host; the microbenchmark is
[`bench_weighted_route_reduce.py`](../../benchmarks/route_bias_profile/bench_weighted_route_reduce.py).

A later three-run serving repeat used the same RX 6800 and IQ3_XXS Flash-Next checkpoint,
with a 32,451-token AIME prompt, TurboQuant 4-bit KV, generation bias 0.8, prefill bias 0,
and disk-tier graphs. Route-reduction fusion off measured 22.05/22.53/22.63 tok/s; on
measured 22.17/22.68/23.11 tok/s. The medians differ by only 0.65% and the ranges overlap.
Greedy output hashes varied within both arms. This does not reproduce the earlier +9.2%
mean, so the fused kernel remains a substantial isolated slice optimization without a
demonstrated serving TG gain. Reproduce with `bench_decode_moe.py`, `--prompt-repeats 720`,
`--measure-runs 3`, and `FT_GGUF_FUSED_ROUTE_REDUCE=0` or `1`.

An additional previous-token route predictor was tried as a way to avoid the extra target-router
GEMV. With bias 1 and a 4,096-slot host cache, it measured 16.79/20.35 tok/s against 18.46/21.05
off (-6.0% in the means). Miss/stall counters were inconsistent, so the predictor implementation
was removed rather than kept as an opt-in optimization.

## Other optimization candidates

- The IQ3_XXS gate/up + SwiGLU fusion is implemented and measured below. It is a modest
  full-model win by itself, but it does not make K=5 lookahead prefetch beat prefetch-off.
- Revisit IQ1_M/IQ3_XXS dequant and MMV layouts with hardware counters. Sweeping GGML MMV_Y
  over 1/2/4/8 produced no measurable gain, so layout tuning alone is not a strong bet.
- Trade some TurboQuant KV reservation for a larger GPU expert cache. Host-cache growth
  reduced stalls but did not raise TG; removing a GPU-tier miss is more promising, though it
  directly reduces maximum context.
- Investigate disk/host admission only if a trace shows it on the decode critical path. CPU
  prediction, asynchronous GPU prediction, and isolated read pools reduced some miss counters
  but did not beat prefetch-off TG.
- Test decode batching or speculative decoding for multi-request throughput. The RX 6800 is
  already near 99% GFX utilization at batch 1, so these are throughput/latency tradeoffs, not
  free headroom for a single agentic stream.

## IQ3_XXS gate/up + SwiGLU fusion

The IQ3_XXS decode path now has an opt-out fused MMV kernel. It computes gate and up dot
products together, rounds each to the activation dtype as the separate matvec did, and emits
SwiGLU directly. This removes the 2I fp16 gate/up tensor and a separate activation launch.
`FT_GGUF_FUSED_IQ3_SWIGLU=0` selects the reference path; the fused path is the default for
SwiGLU + IQ3_XXS gate/up layers. The parity test also exercises HIP graph capture/replay.

On the RX 6800 (`gfx1030`, PyTorch 2.11.0+rocm7.1, HIP 7.1.52802), a captured graph at
`hidden=2560`, `intermediate=1024`, `top_k=10` measured 63.94 us for separate IQ3_XXS matvec
plus SwiGLU and 55.24 us fused (1.16x). A focused HIP test passed, including ten quant blocks
per row and graph replay.

At 32,762 prompt tokens with the IQ3_XXS Flash-Next checkpoint, TurboQuant 4-bit KV, and
route bias 0.8, separate-path decode measured 17.21/17.23 tok/s (17.22 mean); fused decode
measured 17.36/18.54 tok/s (17.95 mean, +4.2%). With fused SwiGLU and bias-aware lookahead
`FT_PREFETCH=1,5`, TG was 16.50/17.96 tok/s (17.23 mean, -4.0% vs fused prefetch-off).
These are two-sample directional A/Bs; the fused K=5 arm did not beat the unfused separate
path. Prefetch should remain disabled for single-request throughput.

The model-shaped graph benchmark is
[`bench_iq3_swiglu_fusion.py`](../../benchmarks/route_bias_profile/bench_iq3_swiglu_fusion.py).
The end-to-end harness was `/tmp/bench_flashnext_32k.py` on the test host, with `--target
32768 --runs 2`; the serving server was stopped after each arm and the GPU is free.

## Next approaches

- Port llama.cpp's CPU IQ3_XXS and IQ4_NL dot kernels into the host MoE executor. The current
  executor does not accept these expert-bank types; CPU execution could move prediction or
  expert work off the saturated GPU, but this is a substantive kernel/type-dispatch port.
- If staying GPU-side, fuse the lookahead router GEMV with bias-aware resident top-k so the
  predictor avoids writing and rereading all logits. This only removes selection overhead;
  it cannot eliminate the extra GEMV, which was the main predictor cost in the earlier profile.
- Trace disk admission and expert staging under the same decode workload before adding more
  read workers. Existing counters show lower miss counts do not necessarily mean lower waits
  or faster TG; investigate parallel reads/overlap only if the trace shows serialized host or
  disk work on the critical path.
- The paired IQ3_XXS gate/up dot kernel now shares each Q8 activation-block load. On the
  Windows HIP 7.2 RX 7900 XTX (`gfx1100`), at hidden=2560, intermediate=640, top_k=10, it
  measured 13.91 us versus 16.46 us for the existing fused kernel (1.18x); four seeded
  packed-weight runs were bit-identical to the existing fused output. On the Linux ROCm
  7.1.52801 RX 6800 (`gfx1030`), it measured 45.40 us versus 35.78 us (0.79x), so the new
  kernel is opt-in with `FT_GGUF_IQ3_PAIRED_DOT=1` and only selected on gfx1100. This is a
  kernel microbenchmark, not yet a full-model TG result. See
  [`bench_iq3_moe.hip`](../../benchmarks/windows_hip/bench_iq3_moe.hip).

An additional paired-dot variant uses `__expf` for the fused SwiGLU exponential. On the RX
7900 XTX, three seeded model-shaped runs (500 replays x 11 timing trials each) measured
25.14-25.24 us for fast-exp paired versus 25.88-25.97 us for paired with `expf` (about
2.9% faster); the existing fused kernel measured 31.99-32.39 us. Across the three random
weight/activation inputs, fast-exp changed zero or one fp16 output out of 6,400, with maximum
absolute error at most 0.00049. On the RX 6800 it measured 45.43 us versus 45.57 us for
paired `expf`, while both paired variants remained slower than the 35.81 us existing fused
kernel. The `__expf` variant is benchmark-only and is not dispatched in FreeToken: it has a
small incremental speedup and non-bit-exact output, and still needs validation on real model
activations plus end-to-end quality/TG before any runtime use.

A ROCprofiler-SDK 1.1.0 counter capture on the RX 6800 (ROCm 7.2, gfx1030) compared the
first dispatch of the dynamic fused, static fused, and static paired kernels at the same
shape. Static fused and static paired had nearly identical `SQ_INSTS_VALU` (8.31M),
`SQ_INST_CYCLES_VMEM` (1.03M), `GL2C_MC_RDREQ` (196.2K), `GL2C_MISS` (98.2K), and
`GRBM_GUI_ACTIVE` (~95-96K). Their unprofiled medians were also effectively tied: 35.75 us
for static fused and 35.90 us for static paired. The dynamic fused dispatch issued more VALU
instructions (19.5M) and VMEM issue cycles (10.3M), but still transferred the same number of
external read requests; unprofiled dynamic and static fused timings were both about 35.8 us.
This one-dispatch capture is diagnostic, not a timing result, and does not establish a precise
stall breakdown. It does show that paired-dot does not reduce the dominant weight traffic on
gfx1030, consistent with retaining the existing fused fallback there.

## Exact-demand prefetch probe

An opt-in decode path computes the current layer's exact route before the shared expert,
then starts host-tier reads for the selected non-GPU experts so they can overlap shared-expert
work. At 32,762 input tokens, two TG samples were 16.23/17.52 tok/s (16.87 mean); a subsequent
prefetch-off control measured 16.67/18.69 (17.68 mean). A stats-enabled repeat measured
16.03/16.92 (16.47 mean). These small samples do not show a win.

The counters explain the limit. Off had 4,448/4,800 and 4,500/4,800 stalled ensures, with
9,000 and 8,547 expert misses and 5.122/5.052 s in disk reads. Exact-demand consumed every
prefetch (9,435/9,435 and 7,976/7,976), with no ensure classified as stalled, but still spent
4.414/4.468 s waiting on prefetches and 4.447/4.568 s inside host callbacks per 4,800 ensures.
It saves only about 0.7 s of read wait per 100 decode tokens and does not improve TG. The
shared-expert interval is therefore too short to hide most reads. `HostExpertCache.ensure()`
also previously skipped periodic stats on its all-hit early return; logging now covers that
case. The focused host-tier tests passed. Test host server was stopped; GPU is free.

## IQ4_NL down-projection and lookahead A/B

The one-warp-per-output-row setting (`GGML_CUDA_MMV_Y=1`) was swept at 1, 2, 4, 8, and 16
rows per block on the RX 6800 using the model-shaped IQ3_XXS/IQ4_NL MoE graph. Y=2 and Y=4
were effectively tied with Y=1; Y=8 was about 0.6% slower and Y=16 about 3.1% slower. The
compile-time sweep hook was discarded.

An IQ4_NL nibble lookup using the portable `__byte_perm` intrinsic was bit-exact, but took
236.36 us versus 30.50 us on the RX 6800 and 124.10 us versus 14.82 us on the RX 7900 XTX.
Replacing it with AMD's native byte permute made it exact and cut the RX 6800 down-GEMV from
30.57 to 30.06 us (1.3-1.7% across three seeds), but regressed the RX 7900 XTX from 14.71
to 17.11 us (14%). The alternate lookup and benchmark were discarded; neither variant
justifies replacing the existing table path.

An opt-in `FT_GGUF_FUSED_DOWN_REDUCE=1` path fuses IQ4_NL down-projection, route weighting,
and route reduction. The kernel computes one output row across all selected experts, avoiding
the `[tokens, top_k, hidden]` intermediate and a separate reduction launch. On the RX 6800,
a captured graph with 256 experts, hidden=2560, intermediate=640, top_k=10, random packed
weights with finite scales, and a reference-output check measured 86.47 us for the fused MoE
layer versus 88.51 us for the existing path (2.3% faster). The GPU test covers reference
parity and graph replay; `tests/kernels/test_gguf_mmq.py` passed all 9 tests remotely. The
option remains off by default pending repeatable end-to-end evidence.

A row-tiled variant that computed two or three output rows per CTA was bit-identical on the
RX 6800, but only 0.8% faster at two rows and 3.0% slower at three rows on the isolated
weighted-down wrapper. The tile variants were discarded; one row per CTA remains the
default.

At 32,762 prompt tokens, TurboQuant 4-bit KV, IQ3_XXS Flash-Next, bias 0.8, 36,864 KV reserve,
and memory ratio 0.96, the fused kernel with prefetch off measured 19.68/20.29 tok/s (19.99
mean). This matches the earlier prefetch-off control (19.96 mean) but does not establish a
TG gain over it; an intervening old-kernel pair was unusually low at 17.83/19.47. With fused
down/reduce and GPU K=5 lookahead after ensure, TG was 19.07/20.44 (19.76 mean); K=10 was
18.54/19.82 (19.18 mean). K=5 with two isolated prefetch readers was 19.22/19.81 (19.52
mean). CPU K=5 after ensure and miss-gated CPU K=5 were slower still at 17.66/18.08 and
16.94/18.18 tok/s respectively.

K=5 reduced stalled host-tier ensures only slightly (about 85%); K=10 reduced them to 75-77%,
but the added coverage did not improve TG. This reinforces that miss/stall counters are not
the objective: speculation overhead and/or residual device contention still outweigh the
latency hidden. The fused down/reduce kernel creates a small operator-level speedup, but no
prefetch configuration has yet meaningfully beaten prefetch off. Benchmarks used the RX 6800
at `192.168.1.61`; the harness stopped each server after its run.

## Isolated scratch capacity and predictor GEMV tile sweep

To avoid speculative reads evicting demand entries in the primary host LRU, an opt-in
`FT_TIER_PREFETCH_SCRATCH=64` partition was tested with GPU K=5 lookahead after ensure.
The corrected scratch LRU recycled consumed predictions: across two 4,800-ensure windows,
it prefetched 2,245/1,641 experts and 1,703/1,225 were subsequently used. The first two TG
samples were 16.96/20.23 tok/s; a three-sample repeat was 19.17/20.08/19.89 (19.72 mean).
A same-code prefetch-off control measured 19.54/19.09/19.10 (19.24 mean). Across all five
scratch samples the mean was 19.27 tok/s, effectively tied with off, with enough run spread
that the scratch repeat's 2.5% apparent gain is not a demonstrated improvement. Ensure
stalls remained 82-86%, so keeping speculative rows out of the demand LRU did not solve the
critical-path miss delay. The option remains experimental and off by default.

A model-shaped HIP graph sweep of the `[1, 2560] x [512, 2560]` FP16 lookahead GEMV tested
16 tile configurations, checking both logits and selected prefetch candidates against the
reference for each. The existing `[block_n=2, block_k=1024, warps=2]` configuration was
best: 14.67 us for GEMV and 20.40 us for the complete K=5 predictor. The next complete
predictor results were 20.85 us (`4,1024,2`) and 20.94 us (`2,2048,2`), so the production
tile is already near the measured optimum. The fused predictor contributes about 1.0 ms
per token across 48 layers at these microbenchmark timings; there is little remaining
headroom in tile tuning alone. The reproducible sweep is
`benchmarks/route_bias_profile/bench_prefetch_predictor_configs.py`.

## Decode PCIe gather timing and copy-engine overlap prototype

The existing `FREETOKEN_ROCM_DECODE_TRACE` helpers were not connected to
`Engine.forward_batch`, so setting the documented flag emitted no trace. The engine now
claims the first decode for tracing, bypasses graph replay for that diagnostic forward,
and records HIP events around `copy_missing`. On a cold first decode with the 32k benchmark,
all 10 routed experts missed the GPU cache in every one of 48 layers; mapped-host gather
time averaged 1.53 ms/layer (73.6 ms summed for that cold token). This is not steady-state.
The warmed run's host-tier stats showed 9,763 GPU-missing experts over 4,800 layer ensures
(2.03 per layer), including 7,373 disk misses; the rest were already in the host pool.

A production-kernel microbenchmark with the model's Q4_0 bank geometry measured 0.234 ms
for the current mapped-host gather of two experts. Direct per-row H2D DMA into a separate
GPU staging buffer took 0.259 ms alone; DMA plus D2D scatter took 0.270 ms, so staging is
not a standalone latency win. However, overlapped with 16 repetitions of a warmed FP16
2048x2048 GEMM, the two-expert case took 12.71 ms with the current gather versus 11.27 ms
with direct DMA to staging (11.3% lower total time). For five experts the paired result was
15.49 versus 12.06 ms (22.2% lower); at ten experts DMA lost, 20.89 versus 22.53 ms. A
second run reproduced the K=2 and K=5 direction. This suggests a useful crossover: DMA
staging can return SM time for realistic small miss batches, while a larger batch favors
the single gather kernel. It is a synthetic overlap result, not an end-to-end TG win.

After warming rocBLAS explicitly, the overlap check repeated with similar results: for K=2,
current gather versus DMA-stage wall time was 12.71/11.27 ms over 16 repetitions; for K=5,
15.49/12.06 ms. The individual copy-stream times were 4.74/4.05 ms at K=2 and 10.84/11.77
ms at K=5. Thus DMA itself is not consistently shorter, but it lets the GEMM finish sooner
because the mapped-host gather competes for compute units. At K=10 the DMA path remained
slower overall. The overlap test uses a warmed 2048x2048 FP16 GEMM as a contention proxy;
real-model overlap and TG still need to validate the idea.

## Direct GPU admission for one-layer lookahead

On 2026-10-05, an opt-in `FT_PREFETCH_GPU_DMA=1` path was added for Flash-Next graph decode.
After the current layer's MoE GEMM, it uses `lru_ensure` to reserve GPU-cache slots for the
next layer's raw, resident-biased top-K candidates. A host callback queues a worker that
waits for disk-tier reads, packs rows into a reusable pinned buffer, DMAs one contiguous
block per bank, and scatters all banks into the reserved slots with the existing fused
multi-bank copy kernel. The target layer's captured graph waits before its own LRU ensure.
The experiment is limited to LRU, one-layer lookahead, K <= 64, and p_min=0; CPU/async
prediction and spin admission are not supported.

### Correction: scatter had been failing silently

The TG wins reported in the first version of this section were invalid. The DMA path
allocated its scatter count as a 0-D tensor, but `fast_index_copy_multi_jit` requires a
one-element vector. Every predicted scatter therefore raised a tensor-dimension error;
the worker saved the exception without surfacing it, while the LRU map still marked the
reserved slots resident. That made the model read uninitialized expert rows and produced
repeated `!` tokens. The old byte-verification attempt also performed device synchronizations
from the worker's default stream while the graph stream was blocked, which could hang.

The count is now `[1]`, GPU prefetch exceptions are re-raised on the scheduler thread, and
the verifier uses preallocated pinned readback buffers on the DMA stream. On 192.168.1.61,
the corrected verifier passed for IQ3_XXS Flash-Next with TurboQuant 4-bit, 32k context,
generation bias 0.8, and K=5. The full fixed probe completed at bias 0.8 with 20/20 QA and
8/8 tool checks; the six greedy outputs no longer collapsed into repeated punctuation.
The old `27.4-28.1 tok/s` DMA results must not be used: those runs did not scatter rows.

A valid, single-long-request A/B after four short warmups, using the same IQ3_XXS checkpoint,
TurboQuant 4-bit KV, bias 0.8, and a 32,762-token prompt, measured:

| Path | Long-prompt first forward (s) | TG (tok/s) |
| --- | ---: | ---: |
| Prefetch off | 80.64 | 19.37 |
| Correct GPU DMA, K=1 | 80.12 | 16.09 |
| Correct GPU DMA, K=5 | 81.93 | 15.46 |

These are one sample per long-prompt arm, so treat the exact TG values cautiously; both
correct DMA samples are slower than the matched off sample, while prefill is effectively
unchanged. The DMA implementation is therefore correctness-fixed but not a demonstrated
performance win. Keep it opt-in and do not advertise the earlier speedups. Logs are on
`192.168.1.61` under `/tmp/daslab-coder-baseline-perf-dma-fixed-off`,
`/tmp/daslab-coder-baseline-perf-dma-fixed-on`,
`/tmp/daslab-coder-baseline-perf-dma-fixed-k1`, and
`/tmp/daslab-coder-baseline-quality-bias08-dma-fixed4`.
