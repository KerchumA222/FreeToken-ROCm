# DASLab Flash-Next: unbiased routing and 256k context

Tested on 2026-10-02. The requested configuration fits and handles actual prompts
above 128k. The unbiased repository review found more valuable audit issues in
this sample, but inference is substantially slower. This is not proof of general
coding-quality improvement or long-context parity with FP16 KV.

## Configuration

Checkpoint, serving source, and RX 6800 hardware match the
[previous DASLab evaluation](daslab-pruned-flash-next.md). The GGUF metadata
advertises `qwen4exp.context_length = 262144`; the test does not extrapolate beyond
its declared context window. KV remains `turboquant_4bit_nc` in every arm.

Three fresh performance servers isolate the two requested changes:

| Setting | Control | Unbiased 128k | Requested configuration |
| --- | ---: | ---: | ---: |
| Requested max sequence / KV reservation | 131,072 | 131,072 | 262,144 |
| Decode routing bias | 0.8 | 0 | 0 |
| Prefill routing bias | 0 | 0 | 0 |
| Resolved allocated KV tokens | 131,200 | 131,200 | 262,272 |
| Logged KV storage | 1.63 GiB | 1.63 GiB | 3.26 GiB |
| GPU expert slots / 12,288 | 2,061 | 2,061 | 1,404 |
| GPU expert coverage | 16.8% | 16.8% | 11.4% |

All use memory ratio 0.90, automatic GPU expert sizing, 2,048 host expert slots,
disk PLE, one running request, graph batch size 1, and `FT_ADMIT_SPIN=0`.
Integer accumulation, expert remapping, and QSA GEMM remain off. Only test
configuration and evaluation artifacts changed; no production code changed.

The extra 128k allocation costs about 1.63 GiB and 657 GPU expert slots (31.9%).
Physical pruning does not make all retained experts resident on this GPU.
Doubling capacity does not itself change the quantization precision per token.

## Performance protocol and results

Each arm runs one excluded warmup, three warmed short requests, then the same
32k prompt. The 256k arm additionally runs a roughly 160k prompt. Prompts use the
same tokenizer/template and repeated filler as the earlier performance harness.
Generation is greedy with EOS ignored, deliberately fixing the amount of timed
decode work rather than scoring the continuation's quality. Bias can change
generated tokens and hence expert accesses; this is not a teacher-forced kernel
microbenchmark.

The callback records sampled-forward timestamps, not logits or forced tokens.
TG is timed forward intervals per second. The long requests log zero reused
prefix tokens. Time to first sampled forward includes prefill and the first
sampling step; it is not time to first visible API text. Arms run sequentially
in control/128k/256k order, not randomized or interleaved.

| Measurement | 128k, bias 0.8 | 128k, bias 0 | 256k, bias 0 |
| --- | ---: | ---: | ---: |
| Short TG, mean of 3 trials | 19.09 tok/s | 15.47 tok/s | 13.84 tok/s |
| Short TG trial range | 18.44-19.76 | 15.24-15.60 | 13.79-13.88 |
| TG after 32,762 input tokens, 1 trial | 16.30 tok/s | 10.00 tok/s | 9.18 tok/s |
| 32k time to first sampled forward, 1 trial | 77.94 s | 75.92 s | 86.93 s |
| TG after 163,832 input tokens, 1 trial | Not supported | Not supported | 8.95 tok/s |
| 163,832-token time to first sampled forward | Not supported | Not supported | 361.10 s |

Removing bias at 128k reduces short TG by 18.9% and measured 32k TG by 38.6%.
Doubling the reservation at bias 0 costs a further 10.6% short TG and 8.2% at
32k. Together the changes reduce short TG by 27.5% and 32k TG by 43.7% versus
the matched control. Prefill is essentially unchanged between the two 128k arms
in this single trial; the 256k arm is 14.5% slower than unbiased 128k. These
single long-request timings do not establish variance or causality at kernel level.

## Claude Code review

The [unedited new review](daslab-unbiased-256k-review-output.md) is saved separately.
The [previous review and assessment](daslab-backend-review.md) provide the comparison.

Claude Code 2.1.287 uses the same repository-review user prompt and the same
read-only permissions, medium-effort request, and system review constraints.
Only Read/Glob/Grep are available; its one attempted Bash call is rejected.
Prior audits and review reports are excluded, and findings are not seeded.
The source snapshot matches the previous run exactly: backend HEAD
`718566cbcc83247656fb8c295de7e58fbe16892d`, identical tracked-file hashes/status.
There are no edits, shell commands, subagents, or external model calls.

FreeToken capacity rises from 128k to 256k and Claude's `--autocompact` rises
from `100k` to `200k`. Increasing the server's capacity alone would not change
the client's compaction threshold. Medium effort is requested, not independently
verified in saved request bodies for this custom model alias.

| Review metric | Previous: 128k / bias 0.8 | New: 256k / bias 0 |
| --- | ---: | ---: |
| Claude runtime excluding startup | 21.65 min | 38.14 min |
| Read calls | 43 | 47 |
| Largest actual request input, streamed API usage | 80,792 tokens | 61,823 tokens |
| Total API output tokens including reasoning | 15,285 | 16,913 |
| Median scheduler decode log sample | 14.50 tok/s | 8.24 tok/s |
| Compaction events | 0 | 0 |
| Terminal result | success / end_turn | success / end_turn |
| Backend source unchanged | Yes | Yes |

Both completed without early termination. The earlier 0.96-memory failed attempt
is not the successful control. The larger threshold was configured, but these
reviews did not themselves demonstrate sustained agent work above 128k.
The model selected different files/turns; one stochastic review per setting cannot
isolate routing bias's effect on quality. The requested 40-source-read guideline
is not a hard tool-call limit. The model's own source-file count is not authoritative.
Claude's custom-model dollar estimates are not actual charges for local inference.

Independent static checking found these useful differences:

- The new review correctly identifies audit suppression for PHI-only updates.
  `MyRxContext.cs:179` compares snapshots after redaction, so changing only a
  redacted field leaves the snapshots equal and skips the row. The old model
  review missed this; the previous independent assessment identified it separately.
- The new review correctly identifies unredacted audit snapshots for encrypted
  fields omitted from the hard-coded name list. For example, `InsuranceInfo.MemberName`,
  `IdNumber`, and `IdCard.PhotoUrl` are encrypted entity properties but are not
  redacted by `MyRxContext.cs:275`. This describes application audit JSON contents,
  not proof about infrastructure storage encryption or compliance.
- Its partial-import concern is source-supported: the importer saves separate
  batches (`NcpdpDataImportJob.cs:333`) while search selects `Max(DataVersion)`
  and caches results by that unchanged version. Concurrent search/import could
  therefore serve/cache an incomplete newest dataset. No concurrency regression
  test was executed.
- Both reviews identify relationship-audit omissions, missing audit-log cleanup,
  HTTPS metadata enforcement, and conditional CORS concerns.
- The new review still repeats the incorrect permanent partition-accumulation
  concern. [.NET 10's limiter](https://github.com/dotnet/runtime/blob/v10.0.0/src/libraries/System.Threading.RateLimiting/src/System/Threading/RateLimiting/DefaultPartitionedRateLimiter.cs#L189)
  evicts idle partitions. Suggested idle/capacity APIs must be checked rather than
  copied; the earlier suggested `IdleTimeoutMs` property is absent from the
  [actual options class](https://github.com/dotnet/runtime/blob/v10.0.0/src/libraries/System.Threading.RateLimiting/src/System/Threading/RateLimiting/FixedWindowRateLimiterOptions.cs).
- The old review found the omitted `PhoneNumber` write surface; the new one did
  not. Coverage is mixed, not uniformly improved. New enum/framework-validation
  and DEA-format recommendations were not independently runtime-validated here.

No backend tests or fixes were run. Legal/compliance severity labels in generated
output are not endorsed. The new audit findings are encouraging qualitative
evidence, not a benchmark score or proof that bias caused the old misses.

## Long-context quality sanity check

A separate greedy chat request contains 162,945 actual input tokens, three exact
key/value facts at approximately one-quarter, one-half, and three-quarters through
repetitive filler, and instructions to return only their JSON mapping. It uses
`reasoning_effort=low`, a 1,500-token output cap, and honors EOS.

The model returned the exact mapping:

```json
{"KITE":"cobalt-7391","HARBOR":"saffron-2856","ORBIT":"cedar-9047"}
```

Strict JSON parsing and whole-object equality passed, not just substring scoring.
The request took 443.05 seconds end-to-end and reported 136 output tokens.
This confirms simple retrieval above 128k in this configuration. It is one easy
synthetic prompt, not a code-review task at 160k, a multi-needle suite, or a filled
256k quality evaluation. There is no matched long-context FP16 KV comparison:
these runs cannot attribute capability changes specifically to TurboQuant rather
than pruning, routing, sparse attention, or ordinary generation variability.

## Artifacts and cleanup

Local artifacts: `/tmp/daslab-unbiased-256k.mDXO8D`. `review/` holds exact CLI/server
configuration, transcripts, final result, statistics, and before/after integrity
manifests. `daslab-unbiased-perf-{old,unbiased128,unbiased256}/` holds exact server
commands, logs, prompts, forward timestamps, and `perf.json`. The 256k directory
also contains the retrieval response and exact-match result. `comparison.json`
combines performance records. Transcripts include private repository source/config;
do not publish them unredacted.

Helpers are `run_review.py`, `run_perf.py`, `perf_base.py`, and
`run_perf_after_review.py`. The performance helpers also remain in remote `/tmp`.
All three performance arms and the Claude run exited successfully. All our
servers/tunnels were stopped; a final check found no FreeToken process and
17,135,828,992 of 17,163,091,968 GPU bytes free. Serving source hashes match
the prior evaluation. No commit was made.
