# Artifact Lifecycle — architecture (multi-layer feature)

**Status:** implemented at the B-D8 implementation SHA (`T-IGX-036-Q`), draft PR, **not merged** before MCP-SERVER-X P8 (OD-PDC-SEQ-01); no certification claimed  
**Pair:** [plan/ARTIFACT_LIFECYCLE.md](../plan/ARTIFACT_LIFECYCLE.md)  
**Decision:** [`ADR_PDC_08_ARTIFACT_LIFECYCLE_TAXONOMY.md`](../../maintainers/architecture/ADR_PDC_08_ARTIFACT_LIFECYCLE_TAXONOMY.md) (ADR-PDC-08, Accepted by OD-PDC-ADR-01) and OD-PDC-SCOPE-04 = A  
**Kind:** a feature that coordinates domain owners. It is not a new domain: ownership of every artifact class stays with the domain that owns it.

## Purpose

Give every artifact a defined class, owner, identity, retention and access path without creating a global artifact storage engine. Before this feature the execution `ArtifactStore` was in-memory only, retention fields had no consumer, nothing spilled large tool output, and several types were named `ArtifactRef`.

## Taxonomy: four classes, four owners

| Class | Owner | Persistence |
| --- | --- | --- |
| `business` | Collaborative Work (`intergrax/collaborative_work`) | Collaborative Work repositories and `ArtifactContentStore` |
| `execution_evidence` | evidence plane (`intergrax/runtime/nexus/artifacts`) | execution `ArtifactStore` (in-memory, SQLite) |
| `context` | UCL (`intergrax/runtime/context_lifecycle`) | UCL repositories |
| `tool_output` | tool runtime (spill-to-reference) | execution `ArtifactStore`, ephemeral retention |

`intergrax/runtime/nexus/artifacts/taxonomy.py` declares the table and a consistency gate (one distinct owner per class). The execution store refuses `business` and `context` artifacts, so it cannot grow into a global engine. No global artifact storage engine, registry or scheduler is introduced.

## Shared reference contract

`intergrax/contracts/artifact_ref.py` keeps the v1 pointer `ArtifactRef` for run results and adds `DurableArtifactRef` (`durable_artifact_ref.v1`):

- **Mandatory content digest** (`sha256:<hex>`), validated at construction. There is no default and no empty value.
- **Producer identity** (`ArtifactProvenance`), **execution lineage** (`ArtifactLineage`: run, task, attempt, execution, trace, parent artifacts addressed by identity and digest), **tenant and workspace scope** (`ArtifactScope`) and a **retention class**.
- `reconstruct_artifact_lineage` rebuilds the ancestor chain from references and fails on a missing, altered or cyclic parent.
- **Migration:** `ArtifactRef.to_durable_ref` takes the digest from supplied content, an explicit digest or a platform-format checksum, and raises `ArtifactDigestRequiredError` when none is known. `Artifact` (the stored execution artifact) derives its digest from its bytes and rejects a supplied digest that does not match. The legacy `sha256=""` of the run artifact bundle is gone for sandbox files and is a typed error when projecting a bundle.

## Other artifact reference contracts

Only `DurableArtifactRef` carries a mandatory digest. The other reference vocabularies are pointers or projections and none of them embeds `DurableArtifactRef`:

| Contract | Source | Relation to `DurableArtifactRef` | Digest |
|----------|--------|----------------------------------|--------|
| `ArtifactRef` (`artifact_ref.v1`) | `intergrax/contracts/artifact_ref.py` | Projects through `to_durable_ref` | Optional (`checksum`); required at projection (`ArtifactDigestRequiredError`) |
| `ObservabilityArtifactReference` (`observability_artifact_reference.v1`) | `intergrax/contracts/observability_artifact_reference.py` | Neither embeds nor projects; reference-only metadata for export envelopes | Optional `sha256`; at least one of four reference fields |
| `EvidenceArtifactVersionLink` (`evidence_artifact_version_link.v1`) | `intergrax/contracts/evidence_artifact_reference.py` | Neither embeds nor projects; links evidence to a `WorkArtifactVersionRef` locator (tenant, workspace, work item, artifact and version ids) | None |
| `ReliabilityDiagnosticArtifactRefs` | `intergrax/contracts/enterprise_reliability/diagnostics/artifact_refs.py` | Neither embeds nor projects; opaque ERL reference strings | None |
| `ExecutionArtifactMetadataRecord` | `intergrax/contracts/execution_artifact_read.py` | Neither embeds nor projects; safe read-side metadata of a stored execution artifact | None |

## Versioning, durable store, retention

- The execution `ArtifactStore` is append-only: `put` adds a version, nothing is overwritten, `get` returns the latest, `get_version` and `list_versions` return history.
- `SQLiteArtifactStore` follows the persistence-plane convention (`db_path`, WAL, `DURABLE_SINGLE_HOST`). Versions, retention class, expiry, producer, lineage and legal holds survive a restart; a tampered row fails its digest check on load.
- Retention class, TTL and legal hold are implemented by `retention.py` and the stores, **as library behaviour**: the Legal host (`applications/legal_application/host/retention_wiring.py`, `factory.py`) and the Local Workspace background worker (`applications/local_workspace_application/host/artifact_retention.py`, `background_worker_factory.py`) compose an artifact store, an audit recorder and the periodic sweep; the other shipped hosts do not, and the remaining composition gaps are in Declared exceptions. `AUDIT_EVIDENCE` is never expirable. The sweep is a handler that a worker root registers on the existing `TaskExecutionRegistry` when it is given an artifact store; it skips evidence and legal hold and the store refuses their deletion as well. A sweep deletes only the version it selected (`expected_version`; a version written after the selection is never destroyed) and refuses to run without an audit recorder unless it is built with `allow_unaudited_deletion=True`. Reads honour the TTL: an expired version that is neither audit evidence nor under legal hold is not found, whether or not a sweep has run. Compaction operates on context fragments only and never touches the store.

## One governed access port

`governed_access.py` is the single port in front of every store:

1. tenant check (the request tenant must equal the caller tenant; a mismatch never reaches a store);
2. authorization through the existing governance owner (`AgentRuntimeGovernancePort`: capability grant, policy, decision);
3. the operation on a storage-only read source (`sources.py`: execution store, Collaborative Work content);
4. digest verification of what is returned;
5. one `GovernanceAuditEvent` per operation outcome through the existing audit recorder, carrying actor, tenant, execution identity and artifact id.

Stores contain no security logic. The port adds no policy engine, no registry and no authority. Capabilities: `artifact.read`, `artifact.download`, `artifact.legal_hold`, `artifact.delete`. A stored workspace must be matched by the request on read and on hold, release and delete. The port honours a decision returned by the governance port (a DENY or approval-required return denies) and records an outcome event with check `backend_error` when an authorized operation fails unexpectedly. The capabilities are tenant-wide: they are not bound to a run or principal (declared exception below).

## Governed secure download (OD-PDC-SCOPE-04 = A)

`issue_download_url` is the governed read port plus a short-lived provider URL: authorization, tenant check and audit first, then one `presigned_url(..., method="GET")` with a TTL clamped to the port maximum. No presigned URL is issued outside this port in the artifact lifecycle; a gate scans product code, and the agent-callable `storage.presigned_url` tool fails closed instead of signing. The raw tools `storage.get`, `storage.put`, `storage.delete` and `storage.exists` and the workspace tools `workspace.export_artifact` and `workspace.import_artifact` (which take a caller-chosen storage key) refuse every key under `intergrax/collaborative-work/artifact-content/` (the physical Collaborative Work content keys; normalized, so `..`, `.`, repeated slashes and backslashes do not bypass it, and compared case-insensitively without trailing dots and spaces, because case-insensitive and dot-stripping stores address the same physical key through such spellings); the filesystem object store additionally refuses absolute, drive-qualified and `..` keys. Every other key is tenant-scoped by the tools: `ToolWiringContext.tenant_id` (optional, default `None`) is validated as one safe path segment and the tool prefixes the key with `tenants/<url-encoded tenant>/` (`intergrax/tools/providers/storage/service.py`, `_scoped_key`; OD-AF-28 R1); a blank or missing tenant, an unsafe tenant segment or a key that addresses the `tenants/` namespace root is denied and audited, so the tools fail closed. The remaining limit: the tenant is one value fixed in the wiring context by the host, not derived per call from the caller or principal, so the tools are only as tenant-correct as the host's context.

## Spill and context references

`ToolOutputSpiller` writes tool output above a threshold to the execution store (`tool_output`, ephemeral retention, producer and lineage set) and returns a self-verifying `ArtifactReferenceToken` plus a short preview. A context reference is a mandatory context fragment carrying that token, so fragment compaction never drops it, and `ArtifactReferenceResolver` resolves it through the governed port and re-checks the digest.

## Declared exceptions (PDC-P7, IA-D8 audit, repair ticket T-IGX-041-H)

What this document does **not** claim. Each row stays open until its reopen condition holds.

| Exception | State | Reopen condition |
| --------- | ----- | ---------------- |
| Retention and TTL are enforced only by the Legal and Local Workspace compositions | **Partly composed** (verified in code): Legal passes `artifact_store`, audit recorder and `artifact_sweep_tenant_ids` to `queue_worker_wiring.py` (`legal_application/host/factory.py`, `retention_wiring.py`); Local Workspace registers the sweep handler and schedules a sweep per covered tenant (`local_workspace_application/host/artifact_retention.py`). Other shipped hosts remain library only | a composition ticket (store, governance port, audit recorder, sweep trigger) after an Operator decision that host composition of D8 is a PDC-X claim |
| Nothing produces `AUDIT_EVIDENCE` | the evidence and legal-hold guards protect no artifact that the platform itself classifies as evidence | the same composition ticket (an evidence producer) |
| The D8 runtime is dormant in shipped hosts; spill has no product resolver | `ToolOutputSpiller`, `ArtifactReferenceResolver`, `reference_fragment` and `CollaborativeWorkContentSource` have no non-test caller; spill must stay off until a read tool ships with it | the same composition ticket, shipping the `artifact.reference` read tool together with spill |
| Raw storage tool tenant scope is bound to the host-set `ToolWiringContext.tenant_id`, not to the caller or principal | the tools prefix every key with `tenants/<tenant>/` and fail closed without a tenant (OD-AF-28 R1); the tenant is one per-context value set by the host, with no per-call principal binding | an Operator decision on the storage tool contract |
| `artifact.read` and the other capabilities are tenant-wide | no run or principal binding in `ArtifactAccessContext` | an Operator decision on the authorization model |
| Hardening debt | sweep starvation by protected rows, one poisoned row aborting a sweep, naive datetimes in the stores, legal-hold trail, ancestor tenant check, retention-class downgrade, trailing-newline digests, bundle builder symlinks | the next D8 loop |

**Note (EQO-A remediation, as of 2026-11-16; Operator decision DP-57: the exceptions stay PDC-D8 reopen conditions).** The status line above is point-in-time: the D8 lane was merged to `development` as PR #501, publication SHA `ffcf055a4267b3d8cdea2a58e20c2e5ce6b291da` (`PDC_SHA_LADDER.md`, row `Dn_PUBLICATION_SHA`), which is an ancestor of `2ab57e36d94eae98c962b3d7b09e5a540d8c70d2`. The declared exceptions above stay open as PDC-D8 reopen conditions; this note closes none of them and claims no certification. One correction to the third exception row: `ToolOutputSpiller` has one product call site, `intergrax/runtime/nexus/tools/plan_context_invocation.py` L68 (function `_spill_large_tool_output`), guarded by `state.context.artifact_store`; it is inert while `artifact_store` is `None`, which the row already states for the shipped hosts.

## Dedupe

`intergrax/contracts/task_artifacts.py` is the single definition of the task artifact contracts; `intergrax/applications/contracts/application_artifacts.py` is a COMPAT-X shim that re-exports them. The trace alias `ArtifactRef = TraceArtifactRef` is no longer bound; `TraceArtifactRef` is the only name (the replay plane's own type is `ReplayArtifactRef`), and the old import still resolves through a module-level `__getattr__` (COMPAT-X shim).

## Boundaries

`intergrax/` imports neither `agents/` nor `applications/`. Stores import no governance module (gated). Business and context artifacts keep their own owners and stores.
