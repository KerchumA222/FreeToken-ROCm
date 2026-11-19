<!-- Unedited model output; credential scan found no values to redact. Claims are not endorsed; see daslab-bias-1-review.md. -->



# Repository Review — MyRxPassport backend (.NET 10 / Aspire)

## 1. Architecture

The solution is well organized around a dependency-injected FastEndpoints app (`backend.ApiService`) with a real separation of concerns:

- **Entry point** `backend.ApiService/Program.cs:1-187` wires everything in a deliberate order: service defaults → PHI logging wrap (`:22`) → problem details → DB context with `EnableRetryOnFailure` (`:39-48`) → Keycloak JWT (`:54-77`) → env-selected encryption service (`:80-92`) → global `FallbackPolicy` (`:102`) → rate limiter middleware (`:143`) → anonymous health probes (`:160-178`).
- **Audit-at-the-database-layer** is a genuinely clever design: `MyRxContext.SaveChangesAsync` is overridden (`MyRxContext.cs:142-240`) so every PHI mutation atomically writes an `AuditLog` row inside the same ambient transaction, with entity IDs resolved post-save (`MyRxContext.cs:229`).
- **Transaction safety** is centralized in `TransactionExtensions.cs:28-49`: work runs through `CreateExecutionStrategy()` (correctly compatible with `EnableRetryOnFailure`, as required by CLAUDE.md:53), and the change tracker is cleared per retry attempt (`:39`), which is exactly what a retrying execution strategy needs.
- **Field encryption** via a CodeGen source generator (`backend.EncryptionSourceGen/EncryptedFieldConverterGenerator.cs`) that scans for `[Encrypted]` string properties on `DbSet` models and emits value converters applied at `MyRxContext.cs:68`. The dev/prod split (`LocalEncryptionService.cs`, `AwsKmsEncryptionService.cs`) and the documented "async must not delegate to sync wrappers" discipline (`AwsKmsEncryptionService.cs:55-64`) look deliberate and correct.
- **Multi-tenancy** via `UserPatientProfile` join (`UserPatientProfile.cs:5`) is filtered by JWT `NameIdentifier` in each endpoint (e.g. `GetProfilesEndpoint.cs:15,19`), per the CLAUDE.md convention.
- **Health probes** (`Program.cs:159-178`) correctly call `.AllowAnonymous()` under the global fallback policy, with matching tests.

Overall the layering is sound; the issues below are mostly about PHI-handling consistency and per-request cost of encryption.

## 2. Notable bugs and risks

### A. Proven: audit redaction list is out of sync with the model fields (plaintext PHI in audit rows)

`MyRxContext.cs:24-32` lists redact names by string. The audit JSON is serialized from `PropertyValues` (`MyRxContext.cs:264-281`), and EF Core value converters convert only at DB-serialization time — so the change tracker holds **plaintext** values. Compare against the actual models:

- `InsuranceInfo.cs:17` `MemberName` — a person's name, **not in `PhiPropertyNames`** → stored plaintext in `OldValuesJson`/`NewValuesJson`.
- `InsuranceInfo.cs:9-10` `CardFrontUrl`/`CardBackUrl` — insurance card photos (PHI) are not redacted.
- `InsuranceInfo.cs:15` `InsuranceCompany`, `IdNumber`, `PayerId` — same.
- `IdCard.cs:10` `PhotoUrl` — a patient photo URL is not redacted.
- Conversely, `"CardNumber"`/`"PolicyNumber"` (`MyRxContext.cs:30`) don't exist on any model — dead entries suggesting the two lists drifted apart.

This is a HIPAA-compliance bug in the audit trail itself, not a speculative one: the audit entries for `InsuranceInfo`/`IdCard` mutations (both are in `PhiEntityTypes`, `MyRxContext.cs:35-40`) will contain unredacted PHI fields.

### B. Proven: `UserPatientProfile` mutations are never audited

`UserPatientProfile` is absent from `PhiEntityTypes` (`MyRxContext.cs:35-40`), so:
- `RemoveProfileEndpoint.cs:39` (unlinking a user from a profile) records nothing.
- `UpdateProfileByIdEndpoint.cs:94` changing `Relationship` records nothing (only the `PatientProfile` part is audited).

Access-linkage changes are the exact kind of event an audit trail is supposed to capture; the fix in commit 2736dc6 evidently didn't cover this entity.

### C. Inconsistent authorization guards

`GetProfilesEndpoint.cs:15` and `GetProfileByIdEndpoint.cs:17` use `userId` from claims with **no null check**, while `CreateAndAssignProfileEndpoint.cs:62-66`, `RemoveProfileEndpoint.cs:18-22`, `AddMedicationEndpoint.cs:39-43`, and `UpdateMedicationEndpoint.cs:47-51` all return 401. A valid token lacking a `NameIdentifier` claim yields a silent empty list / 404 instead of 401 — inconsistent and, worse, a null-to-query comparison instead of a hard failure.

### D. `RequireHttpsMetadata = false` applies in every environment

`Program.cs:60` carries the comment "this should be true for production" but is not environment-conditional. In prod this weakens Keycloak discovery/issuer validation. One-line fix: gate on `builder.Environment.IsDevelopment()`.

### E. Per-field, per-row synchronous KMS calls in query paths

`EncryptedFieldConverter.cs:8-9` routes **all** encrypt/decrypt through the sync wrappers; for prod that means `AwsKmsEncryptionService.cs:60-64` — `Task.Run(...).GetAwaiter().GetResult()` per field. `GetProfileByIdEndpoint.cs:20-33` reads a profile with ~9 encrypted strings (plus encrypted child fields in `InsuranceInfo.cs:9-33`, 10+ fields each), i.e. dozens of KMS round-trips *per request*, each on a blocked thread. This is the dominant performance risk in the codebase and a thread-starvation hazard. AWS's own recommended pattern for this is envelope/batch cryptography (KMS Encrypt/Decrypt with AAD + a local DEK cache via the AWS KMS tools libraries); nothing here caches DEKs.

### F. PHI log redaction has a keyword gate that misses real call sites

`PhiRedactingLoggerProvider.cs:56-75` applies its masking regexes **only if a `PhiKeywords` token appears in the message**. But e.g. `SearchPharmaciesByZipCodeEndpoint.cs:69` logs `"Cache hit for zip=12345, radius=..."` — the formatted message contains no matching keyword ("zip=" ≠ "ZipCode"), so the ZIP code is logged unredacted. Any log line that prints a PHI value without its keyword in the text slips through. This is a structural weakness, not a hypothetical: the current pharmacy-search logging demonstrates it. A structured-data redactor (mask `LogContext`/extra fields before formatting) would be robust.

### G. Minor / structural risks

- **Rate limiter consumes quota before FastEndpoints auth runs.** `Program.cs` orders `UsePharmacySearchRateLimiter()` (`:143`) before `UseFastEndpoints()` (`:153`), and `AuthSchemes("Bearer")` is enforced inside FastEndpoints' own middleware — so failed/unauthenticated search requests still burn permits from the IP partition (`PharmacySearchRateLimiterMiddleware.cs:71`). Also documented fleet-wide dilution (`:15-18`), and the process-local state diverges from the Redis Aspire already provisions (`backend.AppHost/Program.cs:3`).
- **Unbounded pharmacy cache.** `SearchPharmaciesByZipCodeEndpoint.cs:113` sets cache entries keyed per zip5×radius×DataVersion-ticks with no bound or eviction on new versions (`:64`) — memory growth across import cycles; the comment itself says the key must change per import, so old entries become dead weight.
- **Orphaned profiles.** `RemoveProfileEndpoint.cs:38` comments that only the link is removed; detached `PatientProfile`s are never deletable via the API — a retention/HIPAA right-of-erasure concern.
- **`ValidateAudience = false`** (`Program.cs:71-76`) accepts any token from the issuer regardless of audience — workable with Keycloak but worth tightening (validate `azp`/`client_id` claim) before it's a risk.
- Dev-only AES-CBC-without-MAC (`LocalEncryptionService.cs:20-53`) and a committed dev key in `appsettings.Development.json` are acceptable for the dev branch only; the prod path is env-gated (`Program.cs:80-92`), so no cross-contamination found.
- `/ready` swallows all exceptions (`Program.cs:172`) — fine for probes but hides causes during staging outages.

### What's notably *correct*

I verified several traps the codebase calls out, and they are handled right: `Database.BeginTransactionAsync` is only called inside `CreateExecutionStrategy()` (`TransactionExtensions.cs:33-42` vs Npgsql option `:46`); the async encryption methods don't call the sync wrappers (`AwsKmsEncryptionService.cs:23-53` vs `:60-64`); audit rows are written via `base.SaveChangesAsync` to avoid re-entry (`MyRxContext.cs:235-236`); enum renumbering is avoided via the `Other = 100` migration contract.

## 3. Top recommended improvements (ordered)

1. **Make audit redaction model-driven, not string-list-driven.** Fix the current leak first (add `MemberName`, `InsuranceCompany`, `PhotoUrl`, `CardFrontUrl`, `CardBackUrl`, `IdNumber`, `PayerId` to `MyRxContext.cs:24-32` — or better, reuse the `[Encrypted]`/a new `[Phi]` attribute as the single source of truth for both encryption and audit redaction, extending the `EncryptionSourceGen` (`EncryptedFieldConverterGenerator.cs:62-77` already scans attributes). Also add `UserPatientProfile` to `PhiEntityTypes`.
2. **Replace the keyword-gated logger redactor with structured masking** (mask on the pre-format `TState`/context-data side, or ban raw PHI in log call args entirely) — the current gate (`PhiRedactingLoggerProvider.cs:67-71`) demonstrably misses `SearchPharmaciesByZipCodeEndpoint.cs:69,74`.
3. **Cut KMS round-trips**: introduce a DEK-cache/envelope layer (AWS KMS tools / batched `Encrypt`+`Decrypt`, or a `BufferedKmsCipher`) behind `IEncryptionService` so value-converter traffic (`EncryptedFieldConverter.cs:8-9`) stops being one KMS call per field per row.
4. **Gate `RequireHttpsMetadata` on environment** (`Program.cs:60`), and standardize the `userId`-null guard across all endpoints (adopt the 401 pattern used by the other endpoints — extract it into a shared base class or DI component, since it's copy-pasted across ~25 endpoint files).
5. **Move rate-limit/cache state to the Aspire-provisioned Redis** (`backend.AppHost/Program.cs:3` provisions it; app code doesn't use it), fixing both the fleet-wide limit dilution and the unbounded `IMemoryCache` (`SearchPharmaciesByZipCodeEndpoint.cs:64,113`).
6. **Give profile unlinking a retention path**: either cascade-delete the orphaned `PatientProfile` (`UserPatientProfile.cs:8`) behind a hardening confirmation, or add an explicit purge mechanism for orphans — today detached profiles are unreachable but never erasable.

The first item is the only one that is unambiguously a *current* compliance bug; items 2-6 range from real performance risks (3) to consistency and design gaps (4-6).
