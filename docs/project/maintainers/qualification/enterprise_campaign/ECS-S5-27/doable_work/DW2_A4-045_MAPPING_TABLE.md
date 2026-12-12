# DW2 A4-045: mapping table for the 12 unmapped artifact-reference classes

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-27-DW2.
Base revision: `6e0837090cf3301c1fb28e72c70fd3f24b846022` (origin/development). Class list: ECS-S5-21 `COR_DRV_CLS_RECORD.md` line 36 (12 classes, AUD-corrected from 15). Reproduce: `git grep -nE "^class <Name>\b" -- '*.py'`.

This table states what the code shows. It decides nothing: whether a class is mapped, kept as a domain vocabulary or retired is the owner's decision (PDC-X D8 owner) and is reserved.

## Target

`DurableArtifactRef` (`intergrax/contracts/artifact_ref.py:141`, `ADR-PDC-08`). Mandatory fields: `artifact_id`, `artifact_class`, `type`, `uri`, `content_digest` (sha256 format validated), `size_bytes`, `scope` (`tenant_id`), `producer`, `lineage` (`run_id`). Existing producers: `task_artifacts.py:159-204`, `nexus/artifacts/models.py:68-74` (`to_durable_ref`), `nexus/artifacts/sources.py:158`. No class below has a converter to `DurableArtifactRef` in code (`git grep DurableArtifactRef` finds only the three producer modules and `governed_access.py:161`).

## Table

Fields column: what the class carries. "Missing for DurableArtifactRef" lists the mandatory target fields with no counterpart. Non-test file counts come from `git grep -l "\b<Name>\b" -- '*.py'` minus `tests/`.

| # | Class (file:line) | Fields | Missing for DurableArtifactRef | Non-test files using it | Does code determine a mapping? |
|---|---|---|---|---|---|
| 1 | `ReliabilityDiagnosticArtifactRefs` (`intergrax/contracts/enterprise_reliability/diagnostics/artifact_refs.py:11`) | six optional opaque string refs (`evidence_ref`, `reconciliation_ref`, `resolution_ref`, `governance_ref`, `recovery_ref`, `source_transition_ref`), max 512 | all (no digest, size, scope, uri; it is a bundle of six links, not one artifact) | 7 | No. The module docstring says "opaque authoritative ERL artifact references ... refs only"; shape is a link bundle, one class cannot map to one `DurableArtifactRef`. Decision needed. |
| 2 | `ObservabilityArtifactReference` (`intergrax/contracts/observability_artifact_reference.py:27`) | `artifact_ref`, `sha256`, `safe_relative_path`, `schema_id`; at least one required; path traversal rejected | `artifact_class`, `type`, `uri`, `size_bytes`, `scope`, `producer`, `lineage`; `sha256` is optional and not in the `sha256:<hex>` form (`content_digest`) | 11 | No. `sha256` can feed `content_digest` only after a format change; all other mandatory fields are absent. Decision needed. |
| 3 | `PersistedTraceArtifactRef` (`intergrax/contracts/persisted_run_trace.py:68`) | `artifact_id`, `kind`, `size_bytes` | `artifact_class`, `type`, `uri`, `content_digest`, `scope`, `producer`, `lineage` (`artifact_id`->`artifact_id`, `size_bytes`->`size_bytes`, `kind`->`type` are the only name matches) | 1 | Partly. Same three-field shape as rows 4 and 11 and as `TraceArtifactRef` (`runtime/nexus/artifacts/models.py`); `ArtifactRef.to_durable_ref` (`models.py:68`) is the existing path for the trace ref. No digest is carried, so a mapping must source it from the store. Choice of path: owner. |
| 4 | `SharedArtifactRef` (`intergrax/contracts/shared_context.py:34`) | `artifact_id`, `kind`, `size_bytes` (default 0) | as row 3 | 2 | Partly, as row 3. `size_bytes` defaults to 0, so a mapped size would be unverified. Owner decides. |
| 5 | `OptimizationArtifactReference` (`intergrax/runtime/context_lifecycle/repository.py:250`) | `tenant_id`, `artifact_id`, `artifact_lookup_key_hash`, `artifact_content_hash`, `artifact_type`, `context_scope_id`, `workspace_id` | `artifact_class`, `uri`, `size_bytes`, `producer`, `lineage`; has `tenant_id`/`workspace_id` (= `scope`), `artifact_content_hash` (= digest, format not checked here), `artifact_type` (= `type`) | 8 | No. Closest field overlap, but the class is a UCL-ownership lookup key (`context_scope_id`, lookup-key hash); the docstring says it is "not authentication" and carries repository scope. Decision needed. |
| 6 | `CostEvidenceArtifactRef` (`intergrax/runtime/evidence/cost_evidence_contracts.py:56`) | `kind` (enum), `path`, `description` | all but `type` (`kind`) and a path-like `uri` | 4 | No. Evidence-report file pointer, no digest or size. Decision needed. |
| 7 | `EvalEvidenceArtifactRef` (`intergrax/runtime/evidence/eval_evidence_contracts.py:61`) | same shape as row 6 | same as row 6 | 4 | No (as row 6). Rows 6-10 are the same three-field shape with a per-module `kind` enum. |
| 8 | `EvidencePostureArtifactRef` (`intergrax/runtime/evidence/evidence_posture_contracts.py:64`) | same shape | same | 4 | No (as row 6). |
| 9 | `LiveCoreProbeArtifactRef` (`intergrax/runtime/evidence/live_core_probe_contracts.py:51`) | same shape | same | 3 | No (as row 6). |
| 10 | `TraceTimelineArtifactRef` (`intergrax/runtime/evidence/trace_timeline_contracts.py:62`) | same shape | same | 3 | No (as row 6). |
| 11 | `SerializedArtifactRef` (`intergrax/runtime/nexus/tracing/persistence_models.py:15`) | `artifact_id`, `kind`, `size_bytes`; `from_ref(TraceArtifactRef)` | as row 3 | 2 | Partly. Already derived from `TraceArtifactRef` (`from_ref`, line 21), so it is a serialization twin of that type. Whether it follows the trace ref's mapping: owner. |
| 12 | `ProofArtifactRef` (`intergrax/runtime/token_optimization/proofs/contracts.py:415`) | `path`, `sha256` (optional) | `artifact_class`, `type`, `uri`, `size_bytes`, `scope`, `producer`, `lineage`; digest optional | 4 | No. Proof-manifest file entry; digest optional and not in `sha256:` form. Decision needed. |

## Result

- Code determines no complete mapping for any of the 12 classes (no class has a converter to `DurableArtifactRef`, and none carries all mandatory target fields).
- Code gives a partial mapping basis for rows 3, 4, 11 (same shape as the trace ref, which already has `to_durable_ref`) and a field-level overlap for row 5.
- Rows 1, 2, 5, 6-10, 12: the code does not determine the mapping; the choice of mapped, domain vocabulary or retired is the owner's.

## What remains

Per-class choice (mapped, kept as a stated domain vocabulary, retired) for all 12 classes: PDC-X D8 artifact-reference owner via the reserved decision path. This table is the input for that decision; an independent check binds the owner's decision.
