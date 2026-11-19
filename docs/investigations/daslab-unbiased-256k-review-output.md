# Unbiased 256k DASLab model's unedited backend review

Generated on 2026-10-02 by Claude Code using the DASLab pruned checkpoint, TurboQuant, bias 0, and 256k reserved capacity. This is model output, not a validated audit. See [the comparison](daslab-unbiased-256k.md) for assessment and test limitations.


# Repository Review — MyRxPassport `backend` (.NET 10 / Aspire)

A HIPAA-context patient-profile API: FastEndpoints service, EF Core + Npgsql persistence, Keycloak JWT auth, a separate Aspire orchestration host, an SFTP NCPDP importer, a Roslyn source generator for field-level encryption, and Testcontainers-backed integration tests. I reviewed ~35 source files across all six projects.

## Architecture — what works well

The layering is coherent and the risky invariants are deliberately centralized:

- **Global auth by default.** `FallbackPolicy` requires an authenticated user on every route (`Program.cs:100-105`), and the anonymous exceptions (`/health`, `/ready` at `Program.cs:160-179`, dev `MapOpenApi` at `Program.cs:146-152`) explicitly opt out with a comment explaining why. Multi-tenancy is disciplined: every profile query filters `UserId` from the JWT (`GetProfilesEndpoint.cs:18-19`, `RemoveProfileEndpoint.cs:31`, etc.).
- **Transaction discipline.** All mutation endpoints go through `TransactionExtensions.ExecuteInSerializableTransactionAsync` (`TransactionExtensions.cs:28-49`), which wraps work in `CreateExecutionStrategy()` — compatible with `EnableRetryOnFailure` (`Program.cs:46`) — and clears the change tracker per retry attempt (`TransactionExtensions.cs:39`) so a retried delegate can't double-apply staged changes. This is the correct fix to the classic EFCore/Npgsql "user-initiated transactions" pitfall.
- **Audit trail at the context level.** `MyRxContext.SaveChangesAsync` (`MyRxContext.cs:142-240`) intercepts all PHI-entity mutations, builds audit rows before the save (so original values are still available), reads database-generated keys after it (`GetEntityId`, line 229 vs. line 253-257), and saves the audit rows through `base.SaveChangesAsync` inside the same ambient transaction — atomicity of data + audit is genuinely well done.
- **Field encryption via codegen.** `[Encrypted]` marker (`IEncryptionService.cs:13-16`) + `EncryptedFieldConverterGenerator` (`EncryptedFieldConverterGenerator.cs:55-83`) generating `HasConversion` calls applied in `OnModelCreating` (`MyRxContext.cs:68`). Dev/staging split between `LocalEncryptionService` and `AwsKmsEncryptionService` (`Program.cs:80-92`).
- **Enum persistence contract is documented** and defended (`RelationshipType.cs:6-13`, `Other = 100`), and cascade-delete is made explicit for `HealthInfo` children (`MyRxContext.cs:99-137`).

## Proven bugs

**1. PHI-only updates produce *no audit entry* — HIPAA-critical.**
`MyRxContext.cs:179-197`: for `EntityState.Modified`, an audit row is written only if `oldJson != newJson` — but both JSONs are built with `redactPhi: true`, which replaces every PHI field with `"[REDACTED]"` (`SerializeEntityForAudit`, `MyRxContext.cs:275-277`). A PUT that changes only PHI (`FirstName`, `LastName`, `SocialSecurityNumber`, street address, etc. — everything except `State`) serializes to *identical* JSON, so the update is silently un-audited. `UpdateProfileByIdEndpoint.cs:83-92` is the common case. This defeats the audit trail's purpose: the mutation happened, committed atomically, and left no record.

**2. Plaintext PHI leaks into audit rows for entities whose encrypted field names are missing from the redaction list.**
`PropertyValues` hold the C#-side (decrypted) values — the encryption value converters (`EncryptedFieldConverter.cs:8-9`) apply only when EF Core generates SQL, not to change-tracker values. So `SerializeEntityForAudit` writes plaintext unless the *property name* is in `PhiPropertyNames` (`MyRxContext.cs:24-32`). Gaps:

- `InsuranceInfo` (`InsuranceInfo.cs:9-31`): `InsuranceCompany`, `MemberName`, `IdNumber`, `PayerId`, `PlanType`, `CardFrontUrl`, `CardBackUrl`, `RxId`, `RxBin`, `RxPcn`, `RxGrp` are encrypted but absent from the list (only `GroupNumber` is present).
- `IdCard.PhotoUrl` (`IdCard.cs:9-10`) is encrypted but not redacted.
- The list itself contains vestigial names (`CardNumber`, `PolicyNumber` at `MyRxContext.cs:30-31`) that match no current model property — evidence the list has drifted from the models.

The redaction list should be derived from the same `[Encrypted]` metadata the generator already walks (`EncryptedFieldConverterGenerator.cs:62-66`), or replaced with "redact everything except an allowlist."

**3. Unvalidated enum input can corrupt the persistence contract.**
`CreateAndAssignProfileRequest.Relationship` and `UpdateProfileRequest.Relationship` (`CreateAndAssignProfileEndpoint.cs:45-46`, `UpdateProfileByIdEndpoint.cs:47-48`) carry no value validation, and the enum is stored as a raw integer column (per `RelationshipType.cs:6-13`). A client sending `{"Relationship": 57}` persists a value that silently reinterprets under any future enum change — exactly the failure mode the doc comment warns about. FastEndpoints' `[Validate]`/`In(...)` would enforce the contract at the DTO.

**4. `IAuditLoggingService` is dead code.**
The interface at `AuditLoggingService.cs:1-28` has no implementing class and no call sites anywhere in the repo. Its documented purpose (auditing non-DI events like auth failures) is unimplemented — `LogFailedEvent` in particular implies unauthorized-access attempts should be audited, but nothing does.

**5. DEA-number redaction regex can't match real DEA numbers.**
`PhiRedactingLoggerProvider.cs:104`: `\b[A-Z]{2}[A-JNP-Z]\d{6}\b` requires a *letter* in the third position, but DEA registration numbers are two letters followed by seven digits (the third character is the check *digit*). Any log line flagged by the `"DEA"` keyword still passes real DEA numbers through. (Related, by design but risky: all regex redaction in `RedactPhi` at line 87-107 only runs if the message contains a `PhiKeywords` hit at line 77-85 — an SSN or phone interpolated into an error message whose text contains no keyword is not masked.)

## Risks worth flagging (not proven bugs)

- **Partial-import visibility race:** the pharmacy search picks `Max(DataVersion)` (`SearchPharmaciesByZipCodeEndpoint.cs:51-64`) while `NcpdpDataImportJob` saves batches incrementally (`NcpdpDataImportJob.cs:330-333`). Mid-run, searches serve — and cache for 5 min, line 113 — an incomplete newest dataset. Importers should mark a version "complete" only after the final batch.
- **Rate limiter partition growth:** `PartitionedRateLimiter` at `PharmacySearchRateLimiterMiddleware.cs:28-41` is created without an idle timeout/`OnlineCapacity` config and partitions are keyed partly by client IP (line 66) — unbounded partition accumulation over a long-lived process. Also, because the middleware runs before route dispatch (line 51 matches on path only), requests that will later fail authorization still consume permits for that IP bucket.
- **`RequireHttpsMetadata = false` for all environments** (`Program.cs:60`), with a comment conceding it should be `true` in production. As written, Keycloak discovery is permitted over HTTP even in production if the connection string is misconfigured.
- **Staging/Production CORS policies** (`CorsExtensions.cs:31-38`) specify only origins — no methods or headers are allowed, so browser preflights carrying `Authorization` will fail; if a web client is intended, this is likely broken; if the API is deliberately non-browser, the policies are dead weight.
- **KMS sync bridge:** `AwsKmsEncryptionService.cs:60-64` blocks a thread per encrypt/decrypt from inside SQL generation. The mutual-recursion trap is correctly avoided (contrast the intentional delegation in `LocalEncryptionService.cs:15-17`), but a batched profile insert becomes N serialized KMS round-trips. Also `LocalEncryptionService.cs` uses CBC with no integrity tag (malleable, padding-oracle-shaped) — dev-only, but worth stating.
- **Test auth is looser than prod auth:** the factory disables issuer/audience/lifetime validation and signs with an all-zero HMAC key (`MyRxWebApplicationFactory.cs:63-71`, `TestHelpers.cs:54`); tests will pass auth behavior that production rejects. Reasonable, but worth knowing.
- **`RemoveProfileEndpoint.cs:38-39` detaches the relationship but leaves the `PatientProfile` (and its PHI) in the database** — commented as intentional ("right now we only remove the relationship"), but the orphan is never reclaimed, and `UserPatientProfile` mutations aren't audited (`MyRxContext.cs:35-40` excludes it).
- `CleanupDatabaseAsync` (`MyRxWebApplicationFactory.cs:28-50`) truncates patient tables but not `AuditLogs`, so audit rows from prior tests persist — fine today since nothing asserts on them, brittle if audit behavior is ever tested end-to-end.

## Top improvements

1. **Fix the audit gaps first (highest HIPAA impact):** derive PHI redaction from `[Encrypted]` property metadata rather than a hand-maintained string list (`MyRxContext.cs:24-32` vs. `EncryptedFieldConverterGenerator.cs:62-66`), and stop suppressing `Update` rows when the redacted JSONs compare equal (`MyRxContext.cs:183`) — store per-field changed-field names or compare before redaction (`MyRxContext.cs:180-181` already builds both; diff first, then redact).
2. **Validate `RelationshipType` on the wire** (`CreateAndAssignProfileEndpoint.cs:45`, `UpdateProfileByIdEndpoint.cs:47`) to protect the integer persistence contract.
3. **Add idle timeout / capacity to the rate limiter partitions** (`PharmacySearchRateLimiterMiddleware.cs:29-41`) and apply limiting only to authenticated, routed requests.
4. **Make `RequireHttpsMetadata` environment-dependent** (`Program.cs:60`) and reconcile the CORS policies with the actual client (`CorsExtensions.cs:31-38`).
5. **Make imported data versions atomic** — e.g., an "import complete" flag on the version, filtered by `SearchPharmaciesByZipCodeEndpoint.cs:80` — to prevent partial-dataset serving and caching.
6. **Repair the DEA regex and remove the keyword gate** in `PhiRedactingLoggerProvider.cs:77-107`, or switch to structured redaction (`LogAndGetArgs`-level) instead of post-hoc message regexes.
7. **Implement or delete `IAuditLoggingService`** (`AuditLoggingService.cs:9-28`) — the "log failed access attempts" capability is currently aspirational only.
8. **Reduce KMS chattiness:** batch/caches aren't possible per-value with current design, but consider caching per-request or moving PHI field encryption to the envelope-with-local-AES-GCM pattern (local key wrapped by KMS) so SQL generation stops doing one blocked KMS call per field.

