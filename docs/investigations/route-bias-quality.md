# Flash-Next route bias: coding and tool-use quality

Part 6 of the serial Flash-Next Coder investigation. This report audits the
quality evidence available for decode route biases 0, 0.8, 1, and 2 under the
pinned/packed RX 6800 configuration. No model job was started for this part:
the locally available executable suite is the 24-question probe, which the
prior report explicitly rates as a gross-regression check, and the larger
available evaluations do not match the requested MTP and cache configuration.
No coding-quality benchmark result can therefore be attributed to this exact
configuration from this investigation.

## Target comparison

The intended controlled comparison fixes the DASLab physically pruned
`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M` checkpoint, RX 6800 (`gfx1030`),
`FT_ROUTE_BIAS_PREFILL=0`, packed GPU and host pools, all host experts pinned
and prewarmed, memory ratio 0.96, 128k TurboQuant KV reservation, and fixed MTP
depth 3. Sampling is greedy. Only decode bias changes. Quality tasks should be
identical across arms, scored with the same independent test oracle, and
throughput should be measured in separate matched/interleaved runs.

## Local evaluation inventory

- `benchmarks/route_bias_cases.py` defines eight elementary code/reasoning
  checks, eight retrieval facts, and a filler prompt. It is not executable
  coding evaluation: generated code is not run, and the cases do not constitute
  a substantial programming task set.
- `benchmarks/bench_gguf_iq2xs_model_quality.py` is a single 64-token
  `merge_intervals` generation/logit comparison for kernel changes, not a
  scored suite or route-bias evaluation.
- `docs/investigations/daslab-pruned-flash-next.md` documents a prior 20-item
  simple QA and eight tool-call-format checks. Calls were inspected, not
  executed; scoring was lenient substring matching. It is explicitly described
  as a sanity check, not a coding benchmark or repository review.
- `docs/investigations/daslab-routing-bias-sweep.md` preserves a larger 25-case
  probe (two trials, 50 checks per arm), including eight code questions and one
  tool-call-format case per trial. The tool request was inspected but not
  executed. The sweep used the earlier 1,404-GPU-slot, 2,048-host-slot,
  256k-reservation disk-tier setup, no MTP, and non-interleaved arms. It is
  useful adjacent evidence, not a matched result for this pinned/packed MTP
  configuration. The sweep has bias 0 and 1 and 2 but no 0.8 arm.
- No HumanEval, MBPP, SWE-bench, LiveCodeBench, or other locally cached
  executable coding suite was found on the host. No equivalent suite is
  provided in this checkout.

An isolated execution tool (`bwrap`) exists on the host, but that alone does
not provide a reviewed benchmark, pinned task set, hidden tests, or a trusted
scoring harness. Running a few generated snippets in such a sandbox would not
repair those validity gaps. No model-generated code was run.

## Evidence from earlier quality work

These results do not form a controlled four-bias comparison:

| Evidence | Biases | Tasks / scoring | Result and limit |
|---|---|---|---|
| Pinned/packed plain-decode probe in `flash-next-pinned-expert-pool.md` | 0, 0.8, 1, 2 | 24 short factual/code questions; exact answer score | 23/24 at every bias; same missed item. Explicitly gross-regression only. No MTP. |
| Pinned/packed fixed MTP depth-3 probe in the same report | 0, 0.8 | Same 24-question probe | 23/24 for both, same miss as plain decode. Does not establish parity. MTP output at bias 0 differed from plain bias-0 output. |
| Earlier 25-case route-bias sweep, `daslab-routing-bias-sweep.md` | 0, 0.5, 1, 2 (plus other margins) | Two trials x 25 checks: 16 code, 16 reasoning, 16 retrieval, 2 tool formatting checks; exact JSON scoring | Each of 0, 0.5, 1, 2 scored 50/50. These are elementary checks with two repeated trials, not 50 independent tasks; no MTP and different cache/KV configuration. |
| Independent repository reviews, `daslab-bias-05-review.md`, `daslab-bias-1-review.md`, `daslab-unbiased-256k.md`, `daslab-backend-review.md` | 0, 0.5, 0.8, 1 | One natural read-only repo review per configuration; findings independently checked against source | Every arm produced useful findings and each also missed issues or made incorrect claims. Review paths and output lengths differed; single stochastic reviews cannot isolate bias. Bias 2 has no repository-review result. |

The repository-review reports show mixed coverage, not a monotonic quality
curve. For example, each of biases 0, 0.5, and 1 found some real audit defects
and missed others; their findings differed. The 0.8 review also found useful
issues while making incorrect technical claims. Different exploration paths,
file counts, and task trajectories prevent interpreting those differences as
caused by bias. None is an executable code-generation test.

## Throughput evidence on the target configuration

The prior `flash-next-pinned-expert-pool.md` records short-prompt fixed-depth-3
MTP decode samples with prefill bias 0, packed pools, pinned/prewarmed host
experts, memory ratio 0.96, and 128k TurboQuant KV:

| Decode bias | TG samples (tok/s) | Mean (tok/s) |
|---:|---|---:|
| 0 | 33.82, 33.60, 33.95 | 33.79 |
| 0.8 | 45.82, 46.64, 45.79 | 46.08 |
| 1 | 44.18, 42.30, 45.23 | 43.90 |
| 2 | 46.99, 46.55, 48.29 | 47.28 |

These were three samples per arm in the earlier study, not documented as
interleaved matched trials. Bias 2 is fastest in those samples; bias 1 is
non-monotonic relative to 0.8. Timing spread and changing generated tokens,
expert routes, and cache histories limit causal precision. The earlier report
also records 32k-context fixed-depth-3 MTP at bias 0.8 only (44.89 and 41.07
tok/s). No new throughput workload was started here, so no fresh interleaved
comparison or uncertainty estimate is available.

## Conclusion

Evidence establishes that higher decode bias can improve measured decode
throughput in this model/configuration family. It does not establish that
bias 0.8, 1, or 2 preserves coding or tool-use quality relative to exact
routing under fixed MTP depth 3. The equal 23/24 probes are too small to support
equivalence; the separate 50-check sweep is not the requested configuration
and also has limited task breadth. Repository reviews at biases 0 through 1
are informative examples but too stochastic and non-matched to rank settings.
Bias 2 has no quality evaluation in the available repository-review evidence.

No quality-preserving bias recommendation follows. Keep any speed/quality
choice explicitly experimental until the same substantial coding and executed
tool-use suite can be run across all four settings with repeated tasks and
independent scoring. The documented throughput figures can guide which arms
to include, but cannot serve as quality evidence.

## Reproduction and artifacts

No model outputs, code, tests, or new benchmark artifacts were generated for
this part. Existing source artifacts and commands are indexed in
`flash-next-pinned-expert-pool.md`, `daslab-routing-bias-sweep.md`, and the
repository-review reports cited above. The intended fixed-MTP throughput
runner is `benchmarks/run_flash_next_coder.sh mtp`, with `BIAS=0`, `0.8`, `1`,
or `2`, `RUNS=3`, and model paths set as described by the pinned-pool report.
That runner does not score code or tool use.

The RX 6800 was idle before inspection (no serving process; 29 GiB free RAM,
4 GiB swap with 97 MiB used). No workload or server was launched, so no host
cleanup was required. Worktree changes remain uncommitted and this investigation
added only this report.
