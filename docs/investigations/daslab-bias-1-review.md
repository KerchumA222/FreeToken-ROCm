# DASLab Flash-Next: capability check at bias 1

Tested on 2026-10-03. Bias 1 completed the same read-only Claude Code backend
review successfully, with useful audit findings and no early termination or
compaction. Logged TG was higher than at bias 0.5, but the model explored fewer
files and missed important issues. This is one qualitative workload, not proof
that bias 1 preserves quality or is preferable to lower bias.

The [model output](daslab-bias-1-review-output.md) is preserved separately.
Compare the [bias-0.5 assessment](daslab-bias-05-review.md) and
[bias-0/256k assessment](daslab-unbiased-256k.md).

## Setup

The runner copies the bias-0.5 protocol with only `FT_ROUTE_BIAS` changed to `1`:
same DASLab physically half-expert Flash-Next IQ1_M mixed-precision GGUF, RX 6800
at `192.168.1.61`, and `/home/ajkerchum/ft-mtp` serving checkout. Prefill bias
remains zero. KV is `turboquant_4bit_nc` with 262,144 sequence limit/reservation,
memory ratio 0.90, 1,404 automatically sized GPU expert slots, 2,048 host slots,
disk PLE, one running request, and graph batch size 1. `FT_ADMIT_SPIN=0` is
retained; remapping, integer accumulation, and QSA GEMM are off.

Claude Code 2.1.287 uses the identical repository-review prompt and system
constraints, requested medium effort, 200k autocompaction threshold, and
Read/Glob/Grep-only safe/restricted mode. No shell, edits, subagents, MCP,
seeded findings, or prior audit reports are available. The model is local through
an SSH tunnel and dummy API key; custom-model cost estimates are not cloud bills.
Medium effort is requested, not independently verified in captured HTTP bodies.

Backend HEAD, Git status, and tracked-file hashes match the previous bias-0
snapshot and remain unchanged after the review:
`718566cbcc83247656fb8c295de7e58fbe16892d`.

Exact command:

```bash
python3 /tmp/daslab-bias1-review.d6Z69U/run_review.py
```

The full server environment, server args, and Claude args are retained in
`review/configuration.json` beneath that artifact directory.

## Results

All three runs below reserve 256k KV capacity and use TurboQuant.

| Metric | Bias 0 | Bias 0.5 | Bias 1 |
| --- | ---: | ---: | ---: |
| Client runtime excluding startup | 38.14 min | 29.12 min | 16.75 min |
| Median scheduler decode log sample | 8.24 tok/s | 10.72 tok/s | 13.69 tok/s |
| Read tool calls | 47 | 48 | 31 |
| Largest actual input, streamed API usage | 61,823 | 73,028 | 43,411 |
| Total API output including reasoning | 16,913 | 16,528 | 11,890 |
| Compactions | 0 | 0 | 0 |
| Final result | success | success | success |

Bias 1 has about 28% higher median logged TG than bias 0.5 and finishes about
42% sooner. The runtime reduction is not a pure speedup: it reads 35% fewer
files, generates fewer tokens, and handles smaller prompts. Different natural
trajectories also change expert accesses. These scheduler medians are not
fixed-prompt TG-after-32k measurements; no extra fixed-work benchmark was run.

The new run makes three Glob and two Grep calls, with no Bash attempts.
One Read attempts a nonexistent generated `obj/` file despite instructions to
ignore build artifacts. It fails, then the review continues. This is an
instruction-following slip, not a serving failure. The final request terminates
with `end_turn`, the client exits 0, and backend integrity checks pass.
The run never fills 128k or 256k actual input, so it does not test near-full
window capability or compaction behavior under sustained agent work.

## Independent source assessment

No backend tests or fixes were executed. Useful source-backed findings include:

- Encrypted insurance/ID-card fields omitted from the audit redaction list,
  including `InsuranceInfo.MemberName`, `IdNumber`, card URLs, and `IdCard.PhotoUrl`.
  `MyRxContext.SerializeEntityForAudit` reads entity property values and leaves
  names outside `PhiPropertyNames` unredacted.
- `UserPatientProfile` is absent from `PhiEntityTypes`; unlinking a profile or
  changing its relationship is not audited as a change to that entity.
- Keyword-gated log masking can miss a concrete pharmacy-search message:
  `zip=` is not `ZipCode`, so a message containing only the ZIP/radius can bypass
  the regex branch. This supports a masking gap, not a legal determination that
  every pharmacy ZIP query is PHI.
- Synchronous per-field KMS calls, unconditional `RequireHttpsMetadata=false`,
  and differing null-userId guards are visible in source. Dominant performance
  cost, deployed HTTP exposure, and exploitability were not demonstrated.

Coverage of known review findings:

| Finding | Bias 0 | Bias 0.5 | Bias 1 |
| --- | --- | --- | --- |
| Unredacted encrypted audit fields | Found | Found | Found |
| PHI-only update audit suppression | Found | Missed | Missed |
| Relationship changes excluded from audit list | Found | Missed | Found |
| PhoneNumber write API omission | Missed | Found | Missed |

The missed PHI-only update bug is particularly direct: `MyRxContext.cs:180-183`
redacts old/new values before comparing their JSON, so changing only a redacted
field can produce equal snapshots and suppress the audit row.

Corrections and limitations:

- The report implies old pharmacy-cache versions accumulate without expiration.
  `SearchPharmaciesByZipCodeEndpoint.cs:17,113` gives entries a five-minute TTL.
  No explicit size cap is a legitimate capacity question, but unbounded lifetime
  across import cycles is not established.
- The claim that unauthenticated requests necessarily consume rate-limit permits
  ignores `UseAuthorization()` before the limiter and the global fallback policy
  (`Program.cs:102-105,139-143`). FastEndpoints' later position alone does not
  establish that behavior; no HTTP regression test was run.
- Suggested `BufferedKmsCipher`, batch encryption, and authorization changes were
  not verified as available APIs or drop-in fixes. The absence of a local DEK
  cache does not itself establish measured thread starvation or dominant latency.
- The review describes all PHI mutations as atomically audited, overlooking its
  own excluded-entity finding and the missed redacted-snapshot comparison.
  Atomicity also depends on the caller supplying an ambient transaction.
- Profile unlinking intentionally retains the profile. An orphan cleanup design
  may be useful, but legal retention/erasure conclusions are not endorsed.
  Deleting a profile still shared by another user would require additional checks.

The prior bias-0.5 KMS empty-string false claim and deprecated-AddRangeAsync
claim do not recur. Neither does the earlier permanent limiter-partition leak
claim. Absence of a claim is not proof the model evaluated and corrected it.

Verdict: this sample did not fall apart at bias 1. It retained useful capability
and faster decode samples, with narrower coverage and misses. The evidence does
not establish monotonic quality degradation with bias, quality parity, or a
general benefit from bias 1. Those require repeated, fixed-task scoring rather
than one independently explored review per setting.

## Artifacts and cleanup

Private artifacts: `/tmp/daslab-bias1-review.d6Z69U/review/`, including exact
configuration, stream transcript, raw final review, result, server/tunnel logs,
integrity manifests, and `statistics.json`. Helpers are `run_review.py`,
`stats.py`, and `safe_review.py`. The report scan found no credential values
requiring redaction. Transcripts still contain private repository/configuration
data and must not be published unredacted.

The runner stopped its server and tunnel. A final remote check found no FreeToken
process; ROCm SMI showed 17,182,720 bytes used of 17,163,091,968 VRAM bytes.
The server remains stopped. No backend or production inference code changed;
no commit was made.
