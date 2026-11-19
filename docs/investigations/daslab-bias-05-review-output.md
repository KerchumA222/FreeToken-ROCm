<!-- Unedited model output. Claims and suggested fixes are not endorsed; see daslab-bias-05-review.md for independent assessment. -->



# Repository Review — MyRxPassport backend (.NET 10 / Aspire)

This is a HIPAA-PHI-sensitive patient profile API: FastEndpoints + EF Core/PostgreSQL with field-level encryption (a source generator that emits value converters), an audit-log override in the context, Keycloak JWT auth with a global fallback policy, an Aspire host orchestrating Postgres/Redis/Keycloak, plus two importers (RxNorm, DataQ/NCPDP over SFTP). Overall architecture is coherent — the transaction wrapper, audit hook, and encryption converter plumbing are well-designed and unusually well-commented. The issues below are what I could ground in the current source.

## Architecture notes

- **Transaction discipline is centralized and correct.** `TransactionExtensions.ExecuteInSerializableTransactionAsync` (`backend.ApiService/Extensions/TransactionExtensions.cs:28-49`) runs work through `CreateExecutionStrategy()` (required because `EnableRetryOnFailure` is on, `Program.cs:46`) and clears the change tracker before each retry attempt — the standard Npgsql pitfall is handled explicitly. All mutating profile endpoints use it (e.g., `UpdateProfileByIdEndpoint.cs:64-99`).
- **Audit trail via SaveChangesAsync override** (`MyRxContext.cs:142-240`) writes audit rows atomically in the same ambient transaction and reads generated keys post-save (`MyRxContext.cs:227-235`), which is subtle but correct.
- **Ownership enforcement** is consistent: every endpoint filters `UserPatientProfiles` by the JWT `NameIdentifier` (e.g., `GetProfileByIdEndpoint.cs:25`, `UpdateMedicationEndpoint.cs:61`, `RemoveProfileEndpoint.cs:31`) and the global `FallbackPolicy` requires auth on every route with anonymous exceptions only for probes (`Program.cs:100-105`, `:150-178`).
- Encryption is applied through a build-time source generator (`backend.EncryptionSourceGen/EncryptedFieldConverterGenerator.cs`) scanning `[Encrypted]` properties; the KMS sync/async split with the mutual-recursion warning comment (`AwsKmsEncryptionService.cs:55-64`) guards a previously-fixed hang.

## Proven bugs and risks

### 1. Audit trail stores plaintext PHI for `InsuranceInfo` and `IdCard` (most serious)

`MyRxContext.SerializeEntityForAudit` redacts only names in `PhiPropertyNames` (`MyRxContext.cs:24-32`). But `InsuranceInfo` has encrypted fields `InsuranceCompany`, `MemberName`, `IdNumber`, `PayerId`, `CardFrontUrl`, `CardBackUrl`, `PlanType`, `RxId`, `RxBin`, `RxPcn`, `RxGrp` (`Models/InsuranceInfo.cs:9-33`) — only `GroupNumber` is in the redaction set; the list contains non-existent names `CardNumber`/`PolicyNumber`. Likewise `IdCard.PhotoUrl` (`Models/IdCard.cs:9-10`, encrypted) is not redacted, and `EmergencyContact.Relationship` (`Models/EmergencyContact.cs:15`) is not either. So any PUT on insurance/ID-card endpoints writes decrypted PHI (payer IDs, insurance-card photos, member names) into `AuditLogs.OldValuesJson/NewValuesJson` (`MyRxContext.cs:171-206`). The redaction list and the `[Encrypted]`/DTO field sets have silently drifted — derive redaction from the encrypted property set (or a shared constant) instead of a hand-maintained list.

### 2. `RequireHttpsMetadata = false` applies in all environments

`Program.cs:60` sets it unconditionally with the comment "this should be true for production". In staging/prod, token-metadata retrieval may fall back to plaintext HTTP depending on the Keycloak connection string. Make it environment-dependent. Related: `ValidateAudience = false` (`Program.cs:75`) accepts any token from the realm regardless of audience — acceptable for Keycloak's bearer-only setup, but worth tightening (an introspection endpoint or `ValidateIssuer` at minimum) for a PHI service.

### 3. Staging/Production CORS policies will break browser preflights

`CorsExtensions.cs:31-38`: both non-dev policies call only `.WithOrigins(...)` — no `.AllowMethods(...)`/`.AllowHeaders(...)`. ASP.NET's CORS middleware will then only admit simple GET/HEAD, so cross-origin `PUT`/`DELETE`/`POST` with `Content-Type: application/json` (all the API's verbs) fail preflight in staging/prod. Add methods and `Content-Type` (FastEndpoints also serves error/problem bodies) to both policies.

### 4. The pharmacy search never uses its spatial index

The `AddSpatialExtensions` migration creates a GIST index (`Migrations/20251119221742_AddSpatialExtensions.cs:21-26`) and a helper function `earth_distance_meters` (`:30-38`), consumed via `HasDbFunction` (`MyRxContext.cs:72-74`) in the LINQ of `SearchPharmaciesByZipCodeEndpoint.cs:85-91`. PostgreSQL uses GIST indexes only via the `near` (`@`) operator, not through an arbitrary function-call predicate — so each cache miss does a full-table scan evaluating the distance function per row (the cache in `:51-113` mitigates repeat queries, and Redis provisioning in `backend.AppHost/Program.cs:3` is unused). With the current NCPDP table size it works, but rewrite the predicate to an `ST_DWithin`-style operator (or an EF Core SQL fragment using `~`) to make the index effective.

### 5. KMS round-trips per encrypted field per row, on blocked pool threads

Value converters call the *synchronous* encrypt/decrypt (`Services/Encryption/EncryptedFieldConverter.cs:8-9`), and for production each call is `Task.Run(...).GetResult()` blocking (`AwsKmsEncryptionService.cs:60-64`). `GetProfileByIdEndpoint.cs:20-33` fetches a profile with a fully `AutoInclude`d `HealthInfo` tree (`MyRxContext.cs:129-134`) — that's roughly one KMS Decrypt per encrypted property per entity (PatientProfile has 8 encrypted fields; Medication 2; InsuranceInfo 12), i.e. dozens of synchronous AWS calls per request. Batch decryption, a per-request cache, or envelope encryption with a local data key would fix both latency and thread-pool starvation (with `EnableRetryOnFailure`, a slow KMS also risks retry storms on timeouts). Also note the inconsistency: `AwsKmsEncryptionService.cs:25` special-cases `""` only on the async path, so `Encrypt("")` from the converter makes a KMS call storing non-empty ciphertext, while the async path stores empty — mixed-path values still decrypt correctly, but the asymmetry invites future bugs.

### 6. `MyRxContext` audit override fires in DataQImporter's context too, and `AuditLogs` rows persist across integration tests

`NcpdpDataImportJob.cs` mutations are safe today because `NcpdpProvider` is not in `PhiEntityTypes` (`MyRxContext.cs:35-40`), but note `MyRxContext.cs:236` uses `AuditLogs.AddRangeAsync` (the deprecated pre-v3 API; prefer `AddRange` on the collection property). Separately, `MyRxWebApplicationFactory.CleanupDatabaseAsync` (`backend.UnitTests/TestInfrastructure/MyRxWebApplicationFactory.cs:22-51`) truncates everything *except* `AuditLogs` — intentional for the audit-survival contract, but any audit-focused integration test asserting "the only entry is X" will be contaminated by prior tests in the same container. Also, unlike `Program.cs:46`, the importer's DbContext (`backend.DataQImporter/Program.cs:23-25`) omits `EnableRetryOnFailure` — fine today since the importer opens no manual transactions, but it breaks the "factory mirrors prod, prod failures surface in tests" convention the CLAUDE.md calls out.

### 7. RxNorm importer stores garbage rows on parse failures

`RxNormImporter.cs:131-164` (and the same pattern in each `ImportRxn*`): when `int.TryParse` fails, the record is still appended with the `int.MinValue` sentinel and inserted. For `RxnConso` (RXCUI is the PK) multiple bad lines collide on the sentinel PK; the `UpsertRxnConsosAsync` remove-then-add (`:199-217`) prevents a crash but you still persist one corrupt row. `continue` after logging the parse failure.

### 8. Minor correctness gaps spotted while reading endpoints

- `UpdateProfileByIdEndpoint.cs` cannot update `PhoneNumber`, though `PatientProfile`/`PatientProfileDto` carry it (`Models/PatientProfile.cs:28`) — an API surface gap; the field is otherwise write-nowhere.
- `AddProviderEndpoint.cs:17-19` and `AddEmergencyContactEndpoint.cs:25-27` accept free-text `Type`/`Relationship` (`Models/Provider.cs:11`, `Models/EmergencyContact.cs:14` both have "TODO: enum") — enum them before the value becomes part of any persistence contract (the CLAUDE.md rule about `RelationshipType` ints would then apply).
- Audit `Action` is hardcoded per state (`MyRxContext.cs:170`, `:189`, `:204`) rather than taken from the actual HTTP method; a `POST` that updates (AddMedication's HealthInfo side-effects) records `POST` for the profile's HealthInfoId change — cosmetically wrong in the trail.
- `PharmacySearchRateLimiterMiddleware.cs:28` keeps limiter state in a process-static; effective limits scale per ECS instance (acknowledged honestly in its doc comment `:15-18`) — fine, but move to Redis (already provisioned in AppHost) if the fleet grows.

## Speculative risks (not proven)

- If `DataQImporter` ever runs on a fresh database before `backend.ApiService` startup migrations (`Program.cs:122` is the only `Database.Migrate()`), it will fail on missing tables; the AppHost graph (`backend.AppHost/Program.cs:20-23`) only `WaitFor`s Postgres, not the API project.
- The PHI logger's keyword gate (`PhiRedactingLoggerProvider.cs:67-85`) skips regex masking for messages that contain PHI *values* but no keyword (e.g., a bare `123-45-6789` interpolated into a debug line). Cheap fix: run the value regexes unconditionally, or scope them to the message tail.

## Top improvements, ranked

1. **Fix the audit-redaction drift (#1)** — plaintext insurance-card data in audit logs is a HIPAA violation, not just a risk. Drive `PhiPropertyNames` from the same source as the `[Encrypted]` marker (the generator already resolves both in one pass, `EncryptedFieldConverterGenerator.cs:62-66`).
2. **Make Keycloak settings environment-correct (#2)** — `RequireHttpsMetadata` and issuer validation should be `!IsDevelopment()`.
3. **Fix staging/prod CORS (#3)** — likely broken today for any browser client; add methods/headers.
4. **Batch or localize decryption (#5)** — the current per-field KMS sync calls put request latency and billing directly on PHI read paths.
5. **Adopt the spatial operator for pharmacy search (#4)**, and align the importer DbContext/`Migrate()` with the API conventions (#6/#7) as hygiene fixes.

The transaction/audit/encryption core is genuinely solid work — the fixes above are mostly about list drift, environment-dependent auth configuration, and the un-indexed geospatial hot path.
