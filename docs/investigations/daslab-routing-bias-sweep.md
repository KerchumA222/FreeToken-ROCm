# DASLab routing-bias sweep

Started 2026-10-03 local time / 2026-10-04 UTC. Completed 2026-10-04. The
sweep covered 18 two-trial arms, including repeated zero controls, plus a
separate 25-check calibration pilot.
No slider implementation or production inference code has changed.

## Purpose and configuration

Calibrate decode and prefill routing margins for possible speed/fidelity presets,
not a universal intelligence scale. Checkpoint:
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`, local IQ1_M GGUF shards
at `/home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/`.
Hardware: AMD RX 6800 (16 GiB VRAM) at `192.168.1.61`. The server used
`/home/ajkerchum/ft-mtp` as in the [previous capability test](daslab-bias-1-review.md).

All arms reserve 262,144 KV tokens with `turboquant_4bit_nc`, memory ratio 0.90,
1,404 automatically sized GPU expert slots, 2,048 host slots, disk PLE, one
running request, graph batch size 1, and `FT_ADMIT_SPIN=0`. Expert remapping,
integer accumulation, and QSA GEMM are off. Each arm starts a fresh server.

`FT_ROUTE_BIAS` is an additive resident-expert router-logit margin, not a
percentage. It affects selection, while selected experts retain weights derived
from their original logits. `FT_ROUTE_BIAS_PREFILL` applies the same operation
to larger batches. The current helper uses decode bias for up to eight rows,
including small extend/tail batches, and prefill bias above that boundary.
The serving model calls this helper before expert dispatch in both phases.

Decode and prefill axes are isolated first, followed by combinations. Planned
coarse margins are 0, 0.5, 1, 2, 4, and 8. Repeated zero controls surround the
experiments. Decode refinement tests 3, then 2.5 or 3.5 based on its score;
prefill refinement tests the midpoint preceding its first non-clean coarse point.

## Protocol

[Case definitions](../../benchmarks/route_bias_cases.py) contain 25 unique,
checkable probes: eight coding questions, eight reasoning questions, eight
archive facts, and one tool request. Each sweep arm runs two matched trials.
Thus 50/50 means two repetitions of 25 checks, not 50 independent questions.
These are elementary probes, not a broad coding/intelligence benchmark.

Coding and reasoning requests are about 8k input; retrieval is about 32k.
Tool requests are about 5k and only inspect the generated call, never execute it.
Answers must be JSON with exact keys, values, and types. Malformed output gets
no operational credit; correct values visible inside malformed output are
reported separately rather than treated as proof of forgetting.

Generation is greedy with requested `reasoning_effort=low`, a 2,048-token cap
including reasoning for answer groups, and 1,024 for tools. Scored requests honor
EOS. An unbiased calibration pilot passed all 25 checks without truncation.
Prompt definitions and output budgets are fixed after that pilot. A scorer
type-equality bug was corrected; all saved responses will be rescored uniformly.
Seven scorer/answer-key tests pass via:

```bash
uv run pytest tests/benchmarks/test_route_bias_cases.py -q
```

Every arm first runs four 300-forward short warmups, then two fixed-length
32k timing requests with EOS ignored. Both timing requests have 32,664 actual
input tokens. TG uses 299 sampled-forward intervals and excludes prefill.
The second timing request reuses its prompt prefix; its prefill latency is not
an uncached prefill benchmark. The first timing request is uncached after warmup.
Scored retrieval has 32,662 input tokens; trial markers near the beginning ensure
fresh long-prefill work instead of reusing the timing prompt or previous trial.

Warmup workload/order is matched, not the exact resident expert set: bias can
change generated tokens and hence cache composition. Arms run sequentially,
not randomized or teacher-forced. Earlier review and TG figures use other
prompts/protocols and are not direct controls for these timings.

## Decode results

Prefill bias is zero throughout this table.

| Decode margin | Coding /16 | Reasoning /16 | Retrieval /16 | Tool /2 | Total /50 | 32k TG trials, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0, calibration pilot only | 8/8 | 8/8 | 8/8 | 1/1 | 25/25 | 8.75, 10.38 |
| 0.5 | 16 | 16 | 16 | 2 | 50 | 15.08, 13.27 |
| 1 | 16 | 16 | 16 | 2 | 50 | 16.54, 16.21 |
| 2 | 16 | 16 | 16 | 2 | 50 | 22.92, 22.15 |
| 2.5 | 15 | 14 | 16 | 2 | 47 | 23.88, 25.08 |
| 3 | 8 | 6 | 16 | 2 | 32 | 24.91, 25.66 |
| 4 | 0 | 0 | 0 | 1 | 1 | 25.60, 26.02 |
| 8 | 0 | 0 | 0 | 0 | 0 | 26.02, 26.22 |
| 0, middle control | 16 | 16 | 16 | 2 | 50 | 8.76, 8.75 |

At margin 4, both coding trials repeat questions in reasoning until the cap;
both reasoning trials also hit the cap. The first retrieval response contains
all eight correct values but emits malformed, duplicated JSON. Its second
retrieval trial hits the cap. Only one of two exact tool checks succeeds.
At margin 8, six of eight scored requests hit their caps and none pass.
These failures are not server crashes. The middle zero control recovered all
50 checks. Refinement puts the first observed losses between margins 2 and 2.5:
2.5 makes three genuine answer errors (GCD, a sum, and SQL NULL semantics),
without malformed JSON or truncation. At 3, one coding answer has malformed
JSON despite correct visible values; one reasoning answer has arithmetic errors
and the other hits its cap. Retrieval and tools still pass at both margins.
No quality guarantee is established for margin 2. The final unbiased control
also passed all 50 checks, matching the middle control.

## Prefill results

Decode bias is zero throughout this table. First-forward latency includes
uncached prompt processing and first sampling; it is not isolated kernel time.

| Prefill margin | Coding /16 | Reasoning /16 | Retrieval /16 | Tool /2 | Total /50 | Uncached 32k first forward, s | 32k TG trials, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0, middle control | 16 | 16 | 16 | 2 | 50 | 85.04 | 8.76, 8.75 |
| 0.5 | 16 | 16 | 16 | 2 | 50 | 85.26 | 9.38, 9.34 |
| 1 | 16 | 16 | 16 | 2 | 50 | 84.14 | 9.39, 9.38 |
| 2 | 16 | 16 | 16 | 2 | 50 | 73.53 | 8.63, 8.94 |
| 3 | 16 | 16 | 16 | 2 | 50 | 79.03 | 7.61, 8.99 |
| 4 | 16 | 8 | 8 | 2 | 34 | 68.16 | 7.94, 8.61 |
| 8 | 3 | 0 | 8 | 1 | 12 | 64.70 | 8.40, 7.55 |

At 0.5 and 1, neither trial truncates or emits malformed JSON. Neither point
establishes a meaningful uncached prefill speedup from these single timings.
At 2, both trials pass without truncation or malformed JSON. Its 73.53-second
uncached timing is shorter than the middle and final zero controls (85.04 and
89.79 seconds). Since each is a single fresh timing request and the curve is
non-monotonic, this does not establish a repeatable prefill speedup. At 4, the
first retrieval response contains all eight correct values
inside a markdown JSON fence despite "No markdown". Allowing only that outer
fence raises the diagnostic score to 42/50; strict scoring is unchanged. The
second reasoning response is prose, omits multiplication and the scheduling
question, and answers only the other six. Both failures return normally rather
than hit the cap. Thus losses concern instruction following and completeness,
not demonstrated incorrect archive values. At 8, coding trial 0 gives five
incorrect Boolean answers in valid JSON and describes the questions as garbled;
its prompt hash matches the passing margin-2 prompt exactly. Other failed
responses reject the input as noise or omit the requested call. All requests
return normally, without truncation. Archive values remain visibly correct in
both trials, with one returned as plain text instead of JSON. This distinguishes
task/instruction loss from a claim that these eight facts were forgotten.
Refinement at 3 passes all 50 checks, without malformed JSON or truncation.
The observed prefill last-clean/first-loss bracket is therefore 3 to 4, not a
universal safe threshold. Its 79.03-second timing is slower than margin 2's
73.53-second sample: the curve is not monotonic under matched warmup workload
but differing generated trajectories/cache contents. The final zero control
also returns 50/50.

### Does prefill bias seed the decode GPU cache?

No, not on the disk-tier path used here. At prefill start, `begin_prefill()`
snapshots the existing GPU slot map. Routed experts for each layer are staged
in reusable double buffers; the persistent decode resident set is not changed
to admit those prefill misses. `release_prefill_layer()` reports how many
requested rows came from experts already in the GPU cache. The decode path
separately calls `ensure_experts()` to populate the persistent cache. Therefore
the log's “% of rows from the GPU cache” is a prefill hit rate against the
pre-existing resident set, not a count of experts newly made resident for later
generation. Prefill bias can choose current residents more often and reduce
prompt I/O, which fits the TTFT results; it does not directly prime new experts
for decode.

## Combined profiles

| Decode margin | Prefill margin | Coding /16 | Reasoning /16 | Retrieval /16 | Tool /2 | Total /50 | Uncached 32k first forward, s | 32k TG trials, tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.5 | 16 | 15 | 16 | 2 | 49 | 90.35 | 18.95, 16.60 |
| 1 | 1 | 16 | 16 | 16 | 2 | 50 | 87.68 | 18.76, 16.81 |
| 2 | 2 | 16 | 16 | 16 | 2 | 50 | 81.81 | 21.51, 23.38 |

The combined 1/0.5 profile measures 17.77 tok/s on average, about 8.5% above
decode 1/prefill 0 (16.38 tok/s). The combined 1/1 profile measures similarly,
17.78 tok/s, and passes 50/50. The 1/0.5 arm makes one real arithmetic error
(GCD 1 instead of 21), despite both isolated axes passing. At decode 2,
prefill 2 does not improve TG: it averages 22.45 tok/s, versus 22.53 for decode
2/prefill 0. The one-time first-forward sample is shorter (81.81 vs 91.65
seconds). These are measured differences across natural continuations, not
proof that prefill bias improved decode-cache residency. Different KV states
can change generated activations, routes, and later cache admissions, but this
sweep captured no per-step decode hit trace to test that indirect path. Joint
settings need their own validation, and the quality curve should not be assumed
monotonic.
The 1/1 and 2/2 profiles pass both trials without truncation or malformed JSON.
The 2/2 profile reaches about 2.6 times the middle control's TG, but decode 2
alone reaches the same TG. The final zero control returned 8.45 and 8.60 tok/s
(the middle control was 8.76 and 8.75). This suggests that high-bias losses are
setting-dependent, although these small probes cannot identify a universal
failure threshold.

## Useful work, not just tokens per second

These are summed wall-clock times of the eight scored requests per arm,
including prefill and generation, but excluding server startup, warmups, and
fixed-length timing requests. They are measured natural continuations, not
equal output-token counts or a fixed-work kernel comparison.

| Decode / prefill | Strict checks /50 | Scored-request wall time, s |
| --- | ---: | ---: |
| 0 / 0, middle control | 50 | 645.90 |
| 0.5 / 0 | 50 | 527.06 |
| 1 / 0 | 50 | 458.87 |
| 2 / 0 | 50 | 411.19 |
| 2.5 / 0 | 47 | 400.10 |
| 4 / 0 | 1 | 646.53 |
| 0 / 2 | 50 | 649.39 |
| 0 / 4 | 34 | 792.45 |
| 1 / 0.5 | 49 | 464.89 |
| 1 / 1 | 50 | 450.12 |
| 2 / 2 | 50 | 429.30 |

Decode 2 is the fastest fully correct tested profile by this wall-time measure,
about 36% shorter than the middle control. Its roughly 2.6x TG improvement is
not a 2.6x task speedup: unbiased prompt processing remains substantial.
Prefill 2 alone lowers the isolated timing request's first-token latency but
does not lower this suite's total wall time. Combining it with decode 2 also
does not beat decode 2 alone here. Decode 2.5 makes 47/50 checks in 400 seconds,
slightly shorter elapsed time than decode 2, but completes fewer checks and has
lower correct-checks per second (0.117 vs 0.122). At high biases, extra
generated thinking or wrong output can erase the apparent throughput win.

## Candidate slider presets

Start with named, checkpoint-specific profiles, not a linear conversion from a
slider percentage to an arbitrary logit margin:

| Candidate | Decode / prefill | Interpretation |
| --- | --- | --- |
| Highest routing fidelity | 0 / 0 | No deliberate resident-expert preference; still the pruned/quantized model |
| Balanced | 0.5-1 / 0 | Clean elementary probes, modest speed/fidelity tradeoff; choose and validate a fixed point |
| Fast, experimental | 2 / 0 | Last clean tested decode point and fastest fully correct scored workload here |
| Prefill acceleration, opt-in | 2 / 2 | Clean combined probes, similar TG; single TTFT benefit but no total-work win here |

Keep prefill bias off in the initial everyday slider. Do not expose decode
margins above 2 or prefill margins at/above 4 as reliable work modes based on
this evidence. Passing probes do not establish quality parity: real code-review
tests already showed mixed findings at lower biases, and a larger repeated
coding/agentic evaluation is required before choosing production defaults.

## Slider implementation constraints

- Decode routing fidelity and reasoning effort are different controls. More
  thinking tokens do not automatically repair biased routing or a looping answer.
- Prefill bias changes cached representations. Lowering the slider afterward
  does not repair a prefix computed with a higher bias; cache namespaces or
  invalidation/recomputation are needed.
- Current biases are process-global and decode graphs capture their behavior.
  Supporting per-request settings needs request state, KV-prefix ownership,
  and graph-safe dispatch for mixed batches.
- Any presets should be checkpoint-, hardware-, context-reservation-, and
  cache-budget-specific. A passing small suite is not a quality certificate.

## Artifacts

Persistent raw artifacts are at [analysis.json](/home/ajkerchum/daslab-routing-bias-sweep-2026-10-04/analysis.json);
the archive directory is `/home/ajkerchum/daslab-routing-bias-sweep-2026-10-04`
and the sweep's scratch copy was `/tmp/daslab-bias-sweep.n24x9f`. They include
per-arm prompts, full responses, timing records, server logs, summaries, exact
commands, and uniform rescoring. The checkout contains
[the probe definitions](../../benchmarks/route_bias_cases.py) and
[their tests](../../tests/benchmarks/test_route_bias_cases.py).

Serving source SHA-256 at completion:

| File | SHA-256 |
| --- | --- |
| `freetoken/moe/fused_q4_0.py` | `4ee869f0d65d61f9cc821380c06fbf54f2b013b1f890d85b55c8aedb96ac1af6` |
| `freetoken/kernel/triton/moe_prefill.py` | `fff6fe29aa323c39e4a394b94d1567770d62280a2503ff88d3c8b827f623de06` |
| `freetoken/moe/route_bias.py` | `f980c89293b7d77a0c68374742d77eacf5c963e32a3b91795fc96c7d93bc5a5b` |
| `freetoken/models/qwen4_exp/gguf.py` | `f47cef3d14a20a78fc475ae0f4757df0522330fff860307dd0bed91507c1fa0b` |

The launcher completed successfully. The final remote process check found no
FreeToken server, and the RX 6800 returned to its idle baseline (17,182,720 of
17,163,091,968 bytes used). The scorer suite passed all seven tests.

## Decode bottleneck profile: generation bias 1 vs 2

Follow-up profiling used the same IQ1_M GGUF, TurboQuant 4-bit KV, 262,144
reserved tokens, 32,664-token prompts, one running request, and prefill bias 0.
Each arm had four short 300-forward warmups followed by two matched 300-forward
32k requests. GPU telemetry came from `amd-smi monitor`; guest block-device
reads came from timestamped `iostat`; graph-captured MoE counters reported
selected-expert misses per layer and decode call. The counters add a small
amount of diagnostic device work, so treat the TG values as instrumented.

| Generation bias | 32k TG samples, tok/s | Decode miss rate | Misses per layer call | GFX activity | UMC activity | Guest disk during measured decode |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | 17.25, 19.31 (mean 18.28) | 10.0%, 7.6% | 1.00, 0.76 of 10 routed experts | 88%, 88% mean | 38%, 45% mean | 20-30 MB/s mean; <10% device utilization |
| 2 | 22.87, 23.32 (mean 23.10) | 2.7% on the first uncached 32k request | 0.27 of 10 routed experts | 88% mean | 49% mean | 5.6 MB/s mean; 1.9% utilization |

Bias 2 reduces misses by roughly 73% on the first 32k request and is about
26% faster across the two TG samples. At bias 1, expert-cache misses are still
on the critical path: the strong bias-1-to-2 speedup tracks a large reduction
in misses. Disk does not look saturated: even at bias 1 the guest reported
low device utilization and sub-millisecond read latency. The RX 6800's GFX
activity stayed high, while its UMC activity stayed below 50% on average, so
these measurements do not point to saturated VRAM bandwidth either.

Best current diagnosis: bias 1 is mixed, with a material expert-miss/offload
penalty; after bias 2 removes most misses, GPU-side expert execution and its
per-expert launch/dispatch latency are the likely ceiling. This is not a clean
roofline result: `amd-smi` reported PCIe bandwidth as `N/A`, and UMC activity is
only a utilization proxy, not measured GB/s. The counters also do not distinguish
a host-pool hit from a disk-tier miss. A profiler trace around `copy_missing`
and the expert MMVQ kernels, or a supported PCIe byte counter, is needed to
separate transfer latency from GPU kernel time conclusively.

The bias-1 profile was repeated with timestamped disk sampling and captured
miss counters for both 32k requests. In the initial bias-2 run, the final
request's counter flush raced server shutdown, so its bias-2 miss rate above is
from the first uncached request only. Raw server logs, per-request counters,
GPU CSV, disk samples, and timing JSON are on `192.168.1.61` under
`/tmp/daslab-bias-profile-20261004b` and `/tmp/daslab-bias-profile-20261004c`.
The server and telemetry processes were stopped afterward; the RX 6800 returned
to idle with 16 MB VRAM in use.
