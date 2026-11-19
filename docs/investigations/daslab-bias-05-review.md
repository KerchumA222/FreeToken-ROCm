# DASLab Flash-Next: capability check at bias 0.5

Tested on 2026-10-03. The 256k-capacity, TurboQuant, decode-bias-0.5
configuration completed a substantive read-only Claude Code review of `~/backend`.
It found useful real issues, but missed important audit bugs and made several
incorrect technical claims. This is a successful agentic-workload sanity check,
not proof of quality parity with unbiased routing or a standalone security audit.

The [unedited output](daslab-bias-05-review-output.md) is preserved separately.
Prior results are in the [bias-0/256k comparison](daslab-unbiased-256k.md) and
[bias-0.8/128k review](daslab-backend-review.md).

## Matched setup

Same DASLab physically pruned Flash-Next IQ1_M mixed-precision GGUF on the
RX 6800 at `192.168.1.61`, serving from `/home/ajkerchum/ft-mtp`.
The server and Claude arguments match the previous bias-0/256k review, with
only `FT_ROUTE_BIAS` changed from `0` to `0.5`. Prefill bias remains zero.
KV dtype is `turboquant_4bit_nc`, sequence limit/reservation are 262,144,
memory ratio is 0.90, and automatic sizing leaves 1,404 GPU expert slots.
Host expert slots are 2,048; disk PLE, one running request, graph batch size 1,
and `FT_ADMIT_SPIN=0` are retained. Integer accumulation, remapping, and QSA
GEMM are off.

Claude Code 2.1.287 uses the same repository-review prompt, safe/restricted mode,
Read/Glob/Grep-only tools, requested medium effort, and 200k autocompaction
threshold. Prior audit/review reports are excluded and findings are not seeded.
No shell, edits, subagents, MCP, or cloud-model fallback is available. Requests
use a dummy API key through a local SSH tunnel. The CLI warns that the custom
model name is unrecognized; its price estimates are not actual cloud charges.
The requested effort was not independently verified in HTTP request bodies.

Backend HEAD is `718566cbcc83247656fb8c295de7e58fbe16892d`. HEAD, status,
and tracked-file SHA256 manifests match both before/after this run and the
previous bias-0 review, so source changes do not explain differing findings.

Exact runner command:

```bash
python3 /tmp/daslab-bias05-review.b1tPle/run_review.py
```

`review/configuration.json` contains the complete server environment and exact
server/Claude command lines; the runner contains the unchanged review prompt.

## Outcome and performance

| Metric | Previous bias 0 / 256k | Bias 0.5 / 256k |
| --- | ---: | ---: |
| Client runtime excluding startup | 38.14 min | 29.12 min |
| Read tool calls | 47 | 48 |
| Glob / Grep calls | 5 / 3 | 7 / 0 |
| Largest actual input, streamed API usage | 61,823 | 73,028 tokens |
| Total API output including reasoning | 16,913 | 16,528 tokens |
| Median scheduler decode log sample | 8.24 | 10.72 tok/s |
| Compaction events | 0 | 0 |
| Final status | success / end_turn | success / end_turn |
| Backend unchanged | Yes | Yes |

The new runtime is about 24% shorter and median logged TG about 30% higher.
These are descriptive comparisons: the reviews choose different files, reasoning,
and continuations, not fixed-work benchmarks. Read counts include non-source
files and failed reads; this run requested one nonexistent file, then discovered
and read the correct file. Both runs exceeded the soft 40-source-read guideline.
No Bash attempt occurred in the new run. There was no premature terminal response,
server failure, or compaction. The largest prompt remained below 128k, so this
does not demonstrate capability near a full 256k window.

For fixed-prompt speed, the separate [TG benchmark](daslab-bias-05-tg.md) measured
11.98 tok/s after 32,762 input tokens at this 256k/bias-0.5 configuration.
Scheduler medians here are not substitutes for that decode-interval measurement.

## Independent static assessment

No backend tests or fixes were run. Findings were checked against source and,
where needed, official framework documentation after the model generated them.

Useful findings retained:

- The audit redaction list omits encrypted insurance/ID-card fields such as
  `MemberName`, `IdNumber`, and `PhotoUrl` (`MyRxContext.cs:24-32,275`,
  `Models/InsuranceInfo.cs:17-19`, `Models/IdCard.cs:10`). Those values are
  serialized unredacted into audit JSON. This is source-backed; deployment
  exposure and the report's legal/compliance conclusions are not established.
- Profile create/update request types omit `PhoneNumber`, while the entity and
  response DTO carry it (`Models/PatientProfile.cs:28,47`). This is an API write
  surface gap, not proof that no other writer can populate the field.
- Failed RxNorm integer parses are still appended with `int.MinValue`
  (`RxNormImporter.cs:131-164`). That is a real data-validation defect.
- `CleanupDatabaseAsync` omits `AuditLogs`; KMS converters block on per-field
  remote calls; HTTPS metadata enforcement is disabled unconditionally. These
  observations are real, but test contamination, performance severity, and
  deployed transport exposure were not runtime-tested.
- The PHI logger gates regex masking on keywords, so a bare sensitive value
  without an indicator can pass through (`PhiRedactingLoggerProvider.cs:67-85`).
  Actual production log exposure was not demonstrated.

Errors and overstatements:

- The claimed KMS empty-string sync/async inconsistency is false. `Encrypt`
  calls `EncryptAsync` through `Task.Run`, so the async empty-string check
  applies to both (`AwsKmsEncryptionService.cs:25,60-61`).
- The report calls `DbSet.AddRangeAsync` a deprecated pre-v3 API. It is still
  supported in [EF Core 10](https://learn.microsoft.com/en-us/dotnet/api/microsoft.entityframeworkcore.dbset-1.addrangeasync?view=efcore-10.0).
- Its CORS diagnosis is conditionally useful for cross-origin browser clients,
  but suggested `AllowMethods`/`AllowHeaders` names are nonexistent on
  [CorsPolicyBuilder](https://learn.microsoft.com/en-us/dotnet/api/microsoft.aspnetcore.cors.infrastructure.corspolicybuilder?view=aspnetcore-10.0).
  The actual APIs are `WithMethods`/`WithHeaders`, or `AllowAnyMethod`/`AllowAnyHeader`.
- Its spatial-index concern merits profiling, but the claimed mandatory
  `near (@)` operator and proposed `~` fix are wrong for this cube-based index.
  [PostgreSQL documents](https://www.postgresql.org/docs/current/earthdistance.html)
  `earth_box` with cube containment `@>` plus an exact-distance check.
  A full-table scan on every miss was not established: other indexes exist and
  no EXPLAIN plan was collected.
- It claims remove-then-add prevents crashes for duplicate sentinel RXCUI keys.
  The code removes existing database rows, not duplicates within the incoming
  batch (`RxNormImporter.cs:199-216`), so that safety claim is unsupported.
- Its audit Action example contradicts the source: Modified entities map to
  `PUT`, not the `POST` it claims for the HealthInfoId update. Mapping actions
  from entity state rather than request method is real, but its example is wrong.
- Issuer validation does not replace audience validation; the proposed
  environment-dependent issuer rule is not an established fix.

Coverage compared with the earlier reports:

| Finding | Bias 0.8 / 128k | Bias 0 / 256k | Bias 0.5 / 256k |
| --- | --- | --- | --- |
| Unredacted encrypted audit fields | Missed | Found | Found |
| PHI-only updates suppressed after redaction | Missed | Found | Missed |
| Relationship changes excluded from audit list | Found | Found | Missed |
| PhoneNumber write API omission | Found | Missed | Found |
| False permanent limiter-partition leak claim | Present | Present | Absent |

The PHI-only update bug remains directly visible at `MyRxContext.cs:179-180`:
both old and new snapshots redact the changed value to the same marker before
comparison, suppressing the update row. The new model does not report it.

Bottom line: bias 0.5 retained useful capability in this workload and improved
speed, with mixed coverage and clear hallucinations. One stochastic review per
setting cannot determine whether bias caused the misses or whether pruning makes
bias more damaging. This test provides no matched FP16-KV or unpruned comparison.

## Artifacts and cleanup

Private local artifacts: `/tmp/daslab-bias05-review.b1tPle/review/`, including
configuration, full stream transcript, result, unedited review, server/tunnel logs,
integrity manifests, and `statistics.json`. Helpers are `run_review.py` and
`stats.py` in the parent directory. Transcripts contain private repository source
and must not be published unredacted.

The client exited 0. The runner stopped its own server and tunnel; a final
remote process check found no FreeToken process. ROCm SMI showed 17,182,720
bytes used of 17,163,091,968 VRAM bytes. The server remains stopped. No production
code or backend files changed; no commit was made.
