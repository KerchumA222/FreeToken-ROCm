# DASLab pruned model: Claude Code backend review

Run on 2026-10-02. Verdict: a useful first-pass review, not a reliable standalone
audit. It produced a coherent architecture summary, actionable source-backed
findings, a framework-behavior false positive, and an invented configuration API.

The [unedited model review](daslab-backend-review-output.md) is retained separately.
No findings were supplied to the model and no backend changes were made.

## Setup

Checkpoint and hardware match [the earlier evaluation](daslab-pruned-flash-next.md):
DASLab's two-shard IQ1_M mixed-precision, physically pruned Flash-Next checkpoint
on the RX 6800 at `192.168.1.61`, serving from `/home/ajkerchum/ft-mtp`.

Claude Code 2.1.287 ran locally against `/home/ajkerchum/backend`, commit
`718566cbcc83247656fb8c295de7e58fbe16892d`. Requests used an SSH tunnel to the
local FreeToken Anthropic endpoint, a dummy API key, and no cloud fallback.
Claude's reported dollar cost is an estimate for an unknown custom model, not an
Anthropic bill for this local inference.

The user prompt exactly matches the previous saved review sessions:

> Review this repository: explore its structure and code, then write a review covering architecture, notable bugs or risks, and the top improvements you'd recommend. Cite files and line numbers.

The successful run used TurboQuant `turboquant_4bit_nc`, bias 0.8 for decode and
0 for prefill, 131,072 reserved KV tokens, disk PLE, 2,048 host expert slots,
automatic GPU expert sizing, one request, and the `FT_ADMIT_SPIN=0` fallback.
Integer accumulation, remapping, and QSA GEMM were disabled.

Claude used safe/restricted mode with only Read, Glob, and Grep; shell, edits,
subagents, external tools, hooks, and MCP were unavailable. Prior audit/review
reports were excluded. Extra system instructions requested bounded exploration
and exclusion of build artifacts. Medium effort was requested through Claude's
CLI; this was not separately verified in captured request bodies. The earlier
saved baseline allowed Bash, so this is not a controlled quality A/B.

## Attempts and outcome

1. The initial minimal/bare-mode setup exposed only Read, despite requesting
   Glob/Grep. It was stopped and retained, not scored as a model-quality failure.
2. The unrestricted-length read-only run at memory ratio 0.96 read substantial
   source and entered Claude's automatic compaction. After a long generation,
   ROCm aborted with `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, reporting 0 MB free,
   and the backend worker exited. No final review was returned. This establishes
   a resource failure in that run, not that compaction or the checkpoint alone
   caused it.
3. A fresh run at memory ratio 0.90, with bounded source exploration and requested
   medium effort, completed successfully. GPU expert slots fell from 2,448 to
   2,061; the requested context reservation stayed 128k. No production code or
   timeout guard was changed. Both headroom and prompt settings changed, so
   this cannot isolate which change allowed completion.

Successful-run results:

| Metric | Result |
| --- | ---: |
| Claude runtime, excluding server startup | 1,298.969 s (21.65 min) |
| Read calls | 43 |
| Glob / Grep calls | 7 / 4 |
| Shell attempts | 1, rejected; none executed |
| Final request input tokens, streamed API usage | 80,792 |
| Final request output tokens, including reasoning | 7,281 |
| Total API output tokens across the run | 15,285 |
| Compaction events | 0 |
| Median scheduler decode throughput log sample | 14.5 tok/s |
| Final status | success, `end_turn`, process exit 0 |

The median log sample is descriptive, not an end-to-end TG benchmark. Input token
usage accumulates repeated history across requests and is not unique source tokens.
The 128k setting is cache capacity; the run did not fill 128k with a single prompt.

Tracked-file SHA-256 manifests, HEAD, and Git status match before and after.
All our serving processes and the SSH tunnel were stopped. A final remote check
showed 17,135,828,992 of 17,163,091,968 GPU bytes free.

## Independent assessment

Static inspection supports these useful findings; no backend test suite was run:

- Relationship changes are excluded from the audit entity list:
  `MyRxContext.cs:35`, `UpdateProfileByIdEndpoint.cs:94`, and
  `RemoveProfileEndpoint.cs:39`.
- Profile create/update request types omit `PhoneNumber`, although the model
  and response DTO expose it. The review's stronger "permanently null" claim
  is not established: another writer could populate existing data.
- `CleanupDatabaseAsync` does not truncate `AuditLogs`
  (`MyRxWebApplicationFactory.cs:22`).
- The fixture's direct `CreateDbContext` lacks the API's retry/split-query
  options (`PostgresTestContainerFixture.cs:30`). This is a test configuration
  difference, not proof of a production transaction failure.
- Production/staging CORS policies specify origins without permitting methods
  or headers (`CorsExtensions.cs:31`). The browser impact depends on whether
  callers are cross-origin.
- HTTPS metadata enforcement is disabled unconditionally (`Program.cs:60`).
  That permits HTTP; it does not prove the deployed issuer actually uses HTTP.

Important corrections:

- The claimed permanent rate-limiter partition leak is false as stated.
  [.NET 10's implementation](https://github.com/dotnet/runtime/blob/v10.0.0/src/libraries/System.Threading.RateLimiting/src/System/Threading/RateLimiting/DefaultPartitionedRateLimiter.cs#L189)
  has a heartbeat that removes/disposes idle partitions. High-cardinality active
  traffic is a different, unmeasured resource concern.
- The recommendation to set `IdleTimeoutMs` or partition limits on
  `FixedWindowRateLimiterOptions` invents properties that are absent from
  [the .NET 10 options class](https://github.com/dotnet/runtime/blob/v10.0.0/src/libraries/System.Threading.RateLimiting/src/System/Threading/RateLimiting/FixedWindowRateLimiterOptions.cs).
- The per-request `MaxAsync(DataVersion)` observation is real, but calling it
  a full-table query ignores the existing index and lacks an execution plan.
- A test-only signing key and an unused interface are not production security
  bugs. Several items marked "Proven" are design observations or conditional risks.
- Compliance conclusions and deployment exposure were not established by this
  source review. The generated report's legal/compliance wording is not endorsed.

The model also missed a more direct audit bug: modified rows compare old/new
snapshots *after* redaction (`MyRxContext.cs:179`). Changing only `FirstName`, for
example, leaves both serialized values as `[REDACTED]` (`MyRxContext.cs:275`), so
the equality check suppresses the audit row. This is a static counterexample,
not an executed regression test or a finding credited to the model.

Bottom line: it can sustain a real multi-turn code review and find actionable
issues, but needs human validation for framework APIs, severity, and completeness.
No matched IQ3 review rerun or coding-suite evaluation was performed here.

## Artifacts

All attempts are under `/tmp/daslab-backend-review.GuvOIL` locally. `fulltools/`
contains the failed 0.96 run; `headroom/` contains the successful 0.90 run.
Each retains server logs, the stream transcript, exact server/Claude arguments,
and backend integrity manifests. `headroom/review.md` and `result.json` contain
the final output/status. The runner is `run_review.py` in the parent directory.
These transcripts contain repository source/configuration; treat them as private.
