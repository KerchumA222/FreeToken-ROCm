# DASLab model's unedited backend review

Generated on 2026-10-02 by Claude Code using the DASLab pruned checkpoint served by FreeToken. This is model output, not a validated audit. See [the assessment](daslab-backend-review.md) for corrections and test limitations.


# Repository Review: MyRxPassport `backend` (.NET 10 / Aspire / FastEndpoints / EF Core)

Six-project monorepo: `backend.ApiService` (FastEndpoints API), `backend.AppHost` (Aspire orchestration: Postgres, Redis, Keycloak), `backend.ServiceDefaults`, `backend.DataQImporter` (one-shot SFTP→NCPDP import), `backend.EncryptionSourceGen` (codegen for field encryption), `backend.UnitTests` (xUnit + Testcontainers). The architecture is coherent: model-centric DI, a context (`MyRxContext`) that owns audit-stamped `SaveChangesAsync`, value converters for field-level encryption, serializable-transaction wrappers, and a PHI-redacting logging layer. Below are issues I could verify in current source, then recommended improvements.

## Architecture notes (what works well)

- **Transaction discipline.** `TransactionExtensions.ExecuteInSerializableTransactionAsync` (`backend.ApiService/Extensions/TransactionExtensions.cs:28-49`) runs work through `CreateExecutionStrategy()` and clears the change tracker per attempt, which is exactly the right way to stay compatible with `EnableRetryOnFailure` (`Program.cs:46`). Endpoints consistently use it.
- **Audit-at-the-context-layer.** `MyRxContext.SaveChangesAsync` (`MyRxContext.cs:142-240`) stages audit rows *before* saving (to capture original values), then writes them in the same ambient transaction (line 232-237). This makes data+audit atomic in the transaction-wrapper path.
- **Auth model.** Global `FallbackPolicy` requires auth on everything (`Program.cs:100-105`), health probes explicitly `.AllowAnonymous()` (`Program.cs:160-178`), and "no access" is mapped to 404 via `KeyNotFoundExceptionHandler` (`Infrastructure/KeyNotFoundExceptionHandler.cs`) — deliberately indistinguishable from not-found.
- **The encryption-converter codegen** (`backend.EncryptionSourceGen/EncryptedFieldConverterGenerator.cs`) and the persistence-contract discipline on `RelationshipType` (`Models/RelationshipType.cs:1-12` comment) show care about the two classic EF Core traps (int enums, converters).
- **Test factory mirrors prod DB options** (`backend.UnitTests/TestInfrastructure/MyRxWebApplicationFactory.cs:90-95`, incl. `EnableRetryOnFailure`) and clears the IMemoryCache between tests (line 44-50).

## Bugs and risks

### Proven

1. **`RequireHttpsMetadata = false` is unconditional, in every environment.** `Program.cs:60` — the comment acknowledges it should be true for production, but nothing flips it. In production the Keycloak issuer metadata can be pulled over plain HTTP. A one-line env check is a clear fix.

2. **Audit gap for relationship changes.** `UserPatientProfile` is not in `PhiEntityTypes` (`MyRxContext.cs:35-40`). Consequently: assigning a profile to a user (`CreateAndAssignProfileEndpoint.cs:86-91`), changing `Relationship` (`UpdateProfileByIdEndpoint.cs:94`), and unlinking a profile (`RemoveProfileEndpoint.cs:39`) produce **no audit row** even though they are HIPAA-relevant access-granting operations. The profile itself is audited, but the linkage/relationship is invisible to the audit trail.

3. **`PhoneNumber` is dead data on the API surface.** It exists in the model (`PatientProfile.cs:27-28`, column added at `Migrations/20250929044650_AddPhoneNumberToPatientProfile.cs:13`) and in the DTO (`PatientProfile.cs:47`), but no request type sets it (neither `CreateAndAssignProfileRequest` nor `UpdateProfileRequest`), and `UpdateProfileByIdEndpoint.cs:83-94` doesn't touch it. Every response `PhoneNumber` is permanently null.

4. **The shared test-container `CreateDbContext` silently diverges from production.** `PostgresTestContainerFixture.cs:30-37` omits `EnableRetryOnFailure`/`SplitQuery`, unlike both `Program.cs:44-48` and `MyRxWebApplicationFactory.cs:90-95`. Any test using this fixture directly won't exercise the retrying execution strategy — the exact CLAUDE.md "keep it in sync" rule is broken for this fixture.

5. **`CleanupDatabaseAsync` never truncates `AuditLogs`.** `MyRxWebApplicationFactory.cs:28-43` truncates every domain table but leaves `AuditLogs` rows (and its identity sequence) across tests — audit-related integration tests can see prior tests' rows.

6. **Unbounded rate-limiter partition growth.** `PharmacySearchRateLimiterMiddleware.cs:28-41` creates a `PartitionedRateLimiter` keyed by user-name-or-IP with no partition cap and no idle timeout, so each unique client IP allocates a permanently-retained limiter. Over a public-facing period that's a slow memory leak.

7. **CORS staging/production policies can't work for browser callers.** `CorsExtensions.cs:31-38` registers `WithOrigins(...)` with no `AllowHeaders`/`AllowMethods`, so preflight for `Authorization` and `PUT/DELETE` fails cross-origin. Harmless only if the frontend is strictly same-origin.

8. **Base `appsettings.json` defaults KMS to the *staging* key alias** (`appsettings.json:16`, `alias/backend-staging-application-key`). Any environment that forgets a `KeyId` override encrypts under the wrong envelope silently at first write. A required-value-per-env check would fail fast instead.

9. **`IAuditLoggingService` is dead.** `Services/AuditLoggingService.cs:1-30` declares an interface, but nothing in the repo implements or consumes it (grep for implementors/`Get`-service usage returns zero hits). The advertised "business-level audit events" path does not exist.

10. **Search endpoint still queries the DB on every cache hit.** `SearchPharmaciesByZipCodeEndpoint.cs:51-60` runs `MaxAsync` for `DataVersion` before checking the cache, so the "cache hit" path pays a full-table max query (`IX_NcpdpProviders_DataVersion` index helps, but it's still per-request work). Also `PharmacySearchRateLimiterMiddleware.cs:32-39`: state is per-instance — the file itself notes fleet-multiplied limits (lines 15-18).

11. **Test-suite JWT signing key is 32 zero bytes** (`TestHelpers.cs:54`, factory line 63). Fine for tests only — just confirm it never reaches a non-test config path (it doesn't today).

### Speculative / design-level risks

12. **PHI logging redaction is keyword-gated.** `PhiRedactingLoggerProvider.cs:67` only applies regex masking when the formatted message contains a `PhiKeywords` token (`PhiRedactingLogger.cs:37-47`). A PHI *value* logged without its keyword (e.g. an SSN inside a generic error message) passes through unmasked. Regex-based masking is also inherently lossy for free-text names/addresses. Also note: `DataQImporter` never calls `WrapWithPhiRedaction()` at all (`backend.DataQImporter/Program.cs:14-20` has no equivalent of `Program.cs:22`) — that program's logging only touches pharmacy data, but it's an easy inconsistency to trip on later.

13. **Field encryption is string-only and partial.** `EncryptedFieldConverter.cs:5` is `string?→byte[]?`, so `[Encrypted] BirthDate` is impossible today: `BirthDate` (`PatientProfile.cs:18`) is stored in plaintext, and there's no `+4`-style blind search/hashing — while `Gender` and ZIP are encrypted. Under HIPAA, DOB is a quasi-identifier, so this is a compliance-relevant storage gap.

14. **AWS KMS sync wrappers block on the thread pool.** `AwsKmsEncryptionService.cs:60-64` intentionally `Task.Run(...).GetResult()` from EF Core value converters. The mutual-recursion hazard is correctly commented/avoided, but every encrypted field is one KMS round-trip: `PatientProfile.cs:8-28` has 8 encrypted fields, so each profile create/update is ~8-9 blocked KMS calls. On a cold thread pool this is latency- and contention-prone (and KMS has throughput/cost).

15. **Audit entries compare/serialize with locale-sensitive `value?.ToString()`** (`MyRxContext.cs:277`) and store full old/new JSON snapshots per Update (`AuditLog.cs:40,46`) — audit rows grow with entity size; `GetEntityId` (`MyRxContext.cs:253-257`) returns 0 when an entity lacks an int `Id`.

16. **`LocalEncryptionService` (dev) has no integrity tag** (CBC w/o HMAC, `LocalEncryptionService.cs:20-53`) — fine for dev, but it's the same `IEncryptionService` contract as prod, so any future accidental prod fallback would store unauthenticated ciphertext.

## Top improvements (ranked)

1. **Fix the auth config for real deployments:** env-conditional `RequireHttpsMetadata` (`Program.cs:60`); consider validating `aud`/`iss` once Keycloak clients are formalized (`Program.cs:71-76`).
2. **Close the audit gap:** add `UserPatientProfile` handling (or a dedicated relationship audit) in `MyRxContext.cs:PhiEntityTypes` so link/relationship/unlink operations are auditable like the entities themselves.
3. **Make `PhoneNumber` reachable** (add it to create/update requests and `UpdateProfileByIdEndpoint.cs`), and decide policy for `BirthDate` (encrypt/hash or explicit "not PHI per policy" comment) given the HIPAA context.
4. **Sync the test DB config:** add `EnableRetryOnFailure`/`SplitQuery` to `PostgresTestContainerFixture.CreateDbContext` and truncate/reset `AuditLogs` in `CleanupDatabaseAsync` (`MyRxWebApplicationFactory.cs:28-43`).
5. **Bound the rate limiter:** set `IdleTimeoutMs`/partition limits on `FixedWindowRateLimiterOptions` (`PharmacySearchRateLimiterMiddleware.cs:33-40`); since Aspire already provisions Redis (`backend.AppHost/Program.cs:3`), move the limiter (and possibly search cache) out of process for multi-instance ECS (`PharmacySearchRateLimiterMiddleware.cs:15-18`).
6. **Reduce KMS pressure:** cache per-request DataKeys / batch encrypt (envelope scheme) instead of one KMS call per field via blocking sync wrappers; or accept the current design explicitly and size the pool/timeout for it.
7. **Harden config defaults:** require `AwsKms.KeyId` explicitly per environment (options validation), so the staging alias in `appsettings.json:16` can't be silently reused; move it into the staging file only.
8. **Fix CORS policy intent** (`CorsExtensions.cs:31-38`): either add `AllowHeaders("Authorization","Content-Type")` + `AllowMethods(...)` or document that the API is same-origin/first-party only.
9. **Delete or implement `IAuditLoggingService`** (`Services/AuditLoggingService.cs`) — it's an unimplemented public contract today.
10. Small cleanups: drop the unused `geocodingStats` (`NcpdpDataImportJob.cs:254`), give DataQImporter the same DB retry options as the API (`backend.DataQImporter/Program.cs:25`), and (nice-to-have) cache the latest `DataVersion` in-process with a short TTL so cache hits don't query the DB (`SearchPharmaciesByZipCodeEndpoint.cs:51-64`).

Overall: the transaction/audit/encryption scaffolding is unusually disciplined for a HIPAA-adjacent .NET app, and the test infrastructure is deliberately prod-mirrored. The highest-value work is around (a) the auth/config defaults leaking through to production, (b) audit coverage of relationship changes, and (c) the KMS-per-field encryption cost model.

