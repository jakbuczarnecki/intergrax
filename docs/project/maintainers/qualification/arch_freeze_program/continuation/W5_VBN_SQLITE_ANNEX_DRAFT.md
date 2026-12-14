# W5 VBN SQLite annex - DRAFT supplement (dated 2026-12-14)

> **DRAFT. Not accepted, not independently audited, not a freeze claim, no PASS.** This is a supplement to the W2 draft [`ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md`](../../ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md), which is left unchanged (it still says 39). It is prepared early (AFS-PREP-G2) as input to AFS-W5-10 (VBN dossier final, "VBN sections 2.1-2.6 plus SQLite annex complete at the G2 tree"). It must be redone at the G2 tree; nothing here is evidence at G2.

| Item | Value |
| --- | --- |
| Measured at | `736a978d77fd479d4a3f9b4332d1116a08555a4d` (`origin/development`, 2026-12-14) |
| Dossier baseline | `332c5217c390202a911ad5592e88a8f366845587` (39 touchpoints) |
| Register | `tests/qualification/ebh_5/_sqlite_touchpoint_registry.py` |
| Method | Counts re-measured by reading the tuple `_SQLITE_TOUCHPOINTS` and calling `discover_sqlite_connect_paths_under_intergrax()`; the 14 rows read from the code of each file (schema, payload type, version handling), not from the register notes |

## 1. Re-measurement of the counts

| Measure | Dossier | Re-measured | Verdict |
| --- | --- | --- | --- |
| Register entries at the dossier SHA | 39 | 39 (`git show` of the register at `332c5217`, 39 records) | dossier correct |
| Register entries now | - | 53 (53 distinct paths) | 53 correct |
| Closed-world discovery of connect paths under `intergrax/` | 39 | 53; symmetric difference with the register is empty | consistent |
| Classification at dossier SHA | 5 adapter / 22 fixed substrate / 12 internal / 0 requires decision | now 5 / 24 / 24 / 0 | the 14 new rows are 2 fixed substrate + 12 internal |
| New rows | - | 14 = 53 - 39; all 39 old paths are still registered | correct |

The 39 and 53 are both right at their SHAs. The dossier is stale only in that it predates the 14 rows (the last register change is PR #1944, which set the count literal to 53).

## 2. The 14 new touchpoints

Common to all 14, verified by grep on each file: no `ALTER TABLE`, no migration code, no migration framework. Every schema is `CREATE TABLE IF NOT EXISTS`, which creates a missing table and leaves an existing table with a different shape unchanged. "Versioning" below means what the code reads or checks, not what a comment claims.

| # | File (under `intergrax/`) | Owner (by path and docstring) | What is stored | Schema version of the payload | Versioning and migration behaviour | Registry classification |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `runtime/governance/sqlite_execution_metrics_store.py` | Governance (OD-EBH5-04) | table `execution_metrics`: tenant, agent, run id, `metrics_json` | **No.** Fixed key set of `ExecutionMetrics` | Reader requires the exact key set and value types, else `ExecutionMetricsStoreCorruptRecordError` (fail closed on shape). No version, no migration | FIXED_SUBSTRATE |
| 2 | `runtime/governance/sqlite_stage_approval_store.py` | Governance (AHS-XP-07) | table `governance_stage_approvals`: digest of the approval reference, scope columns, approver, requester, timestamps, `revoked` flag | **No.** Column-only, no JSON | No version, no migration | INTERNAL |
| 3 | `runtime/adaptive/agent_design_search/sqlite_archive.py` | ADAS (LAB) | tables `adas_candidate_snapshots`, `adas_evidence_bundles`, `adas_deployment_states`; each with `payload_json` (pydantic `model_dump_json`) | **Partial.** `AgentCandidateRecord` embeds `envelope.schema_version = "1.0"` and `AgentCandidateEvidenceBundle` has `schema_version = "1.0"` (`contracts.py`, `ADAS_CONTRACT_SCHEMA_VERSION`); `AgentCandidateDeploymentState` has none | The field has a default and is never compared on read (grep: the constant is only defined and exported), so an older or foreign value is accepted. Models are `extra="forbid"`, so a changed shape fails validation. No migration | INTERNAL |
| 4 | `runtime/adaptive/agent_design_search/w2_store.py` | ADAS (LAB) | table `adas_w2_records` (kind, scope, identity, `payload`): `W2CompositeCandidate` and `W2SearchResult` JSON | **No.** Neither model has a `schema_version` | No version, no migration. `INSERT OR IGNORE` | INTERNAL |
| 5 | `memory/stores/sqlite_trusted_experience_store.py` | Memory (AHS-XP-03) | `trusted_experience` (`payload_json`), `trusted_experience_tombstones`, `trusted_experience_grants`, `trusted_experience_authorizations` | **Yes, for `payload_json` only:** `"trusted_experience.v1"` | Reader accepts a missing key (rows from before the version, read as v1) and the v1 value, refuses any other (`ValueError`). The other three tables are column-only and carry no version; there is no container version (`user_version` not used). No migration | INTERNAL |
| 6 | `memory/stores/sqlite_experience_consent_registry.py` | Memory (AHS-XP-03, W7D-7) | table `experience_consents`: ref, scope, granted by/at, `revoked_at` | **Container version:** `PRAGMA user_version = 1`; no JSON payload | Version 0 (legacy) is adopted as 1, any other value is refused at open (`ValueError`). No migration beyond adopting 0 | INTERNAL |
| 7 | `runtime/adaptive/agent_design_search/sqlite_experience_store.py` | ADAS (LAB) | table `adas_experience_procedures`: `payload_json` of a `ProcedureRecord` (memory contract dataclass) | **No.** `ProcedureRecord` has a record `revision` counter, not a schema version | Decoded with a `TypeAdapter`; an invalid payload raises (fail closed). No version, no migration | INTERNAL |
| 8 | `runtime/execution/budget/sqlite_accounting_store.py` | Execution (AHS-XP-02) | table `aggregate_accounting_events` (append-only, update and delete refused by triggers): scope, `kind`, `event_key`, `payload` JSON | **No.** The payload is a free mapping; the owner reads fields by key (`aggregate_accounting.py`) | Missing or wrong-typed keys raise `AggregateAccountingError` (corrupt payload, fail closed). No version; the append-only log cannot be rewritten by a migration without dropping the triggers | INTERNAL |
| 9 | `runtime/adaptive/agent_design_search/sqlite_aggregate_accounting.py` | ADAS (LAB) | tables `adas_budget_scopes`, `adas_budget_executions` (allowances, reservations, settlement) | **No.** Column-only | No version, no migration | INTERNAL |
| 10 | `runtime/adaptive/agent_design_search/sqlite_trial_journal.py` | ADAS (LAB) | tables `adas_trials` (`AdasTrialObservation` JSON) and `adas_economic_reports` | **No.** | `AdasTrialObservation(**data)` and the nested `AgentCandidateEvaluationResult.model_validate`; a missing or extra key raises. No version, no migration | INTERNAL |
| 11 | `runtime/adaptive/agent_design_search/promotion_journal.py` | ADAS (LAB) | table `adas_promotion_operations` (`PromotionOperation` JSON); unique effect slot | **No.** | `model_validate_json`; the state is read with `json_extract(payload_json, '$.state')` inside SQL, so the SQL depends on the JSON key name. No version, no migration | INTERNAL |
| 12 | `runtime/adaptive/agent_design_search/promotion_approvals.py` | ADAS (LAB) | table `adas_promotion_approvals` (`PromotionApproval` JSON, `revoked` flag) | **No.** | No version, no migration | INTERNAL |
| 13 | `runtime/adaptive/agent_design_search/promotion_registration.py` | ADAS (LAB) | table `adas_active_registrations` (`AgentActiveRegistration` JSON, append-only history by `entry`) | **No.** | `extra="forbid"` model; no version, no migration | INTERNAL |
| 14 | `runtime/replay/sqlite_replay_store.py` | Replay (EC-05..07) | tables `replay_run_records` (`RunRecordDTO` JSON) and `replay_artifacts` (`ArtifactDTO` JSON), tenant-bound | **No.** Both are plain dataclasses | Rows are rebuilt with `RunRecordDTO(**json)` / `ArtifactDTO(**json)`; an unknown or missing key raises and is mapped to `ReplayStoreCorruptRecordError` (fail closed). No version, no migration | FIXED_SUBSTRATE |

Not verified here: which of the 14 are composed in a production path (the register notes call rows 2, 3, 4, 7, 9-13 "no production persistence authority" or "not composed"; this annex did not trace composition), and the eight-question answers Q3-Q8 of the schema document for any row.

## 3. Findings (unversioned payloads, none classified away)

Each is a finding as stated. The register classification does not address versioning and is not changed by this list. No decision or register is touched by this draft.

| Id | Finding |
| --- | --- |
| F-01 | `execution_metrics.metrics_json` (row 1) has no schema version. Only the exact key set protects it. |
| F-02 | `governance_stage_approvals` (row 2) has no schema or container version. |
| F-03 | ADAS archive (row 3): `schema_version = "1.0"` exists in `AgentCandidateRecord.envelope` and `AgentCandidateEvidenceBundle` but is **never checked on read**; `AgentCandidateDeploymentState` has no version. A version field that is not enforced is not a versioning mechanism. |
| F-04 | `adas_w2_records.payload` (row 4) has no schema version. |
| F-05 | Trusted experience (row 5): only `trusted_experience.payload_json` is versioned; three sibling tables and the container carry no version. |
| F-06 | ADAS procedure payload (row 7) has no schema version (the `revision` field versions the record, not the format). |
| F-07 | `aggregate_accounting_events.payload` (row 8) has no schema version, and the log is append-only by trigger, so a future format change cannot be applied to existing rows. |
| F-08 | ADAS aggregate accounting tables (row 9) have no version. |
| F-09 | ADAS trial and economic report payloads (row 10) have no version. |
| F-10 | ADAS promotion operations, approvals and registrations (rows 11-13) have no version; row 11 additionally binds SQL to a JSON key (`$.state`). |
| F-11 | Replay run record and artifact payloads (row 14) have no version, in a store the register classes as FIXED_SUBSTRATE. |
| F-12 | None of the 14 has a migration path; `CREATE TABLE IF NOT EXISTS` leaves an existing table in its old shape. Only row 6 refuses an unknown container version at open and only row 5 refuses an unknown payload version on read. |

Count: 11 touchpoints have no version at all (rows 1, 2, 4, 7, 8, 9, 10, 11, 12, 13, 14), 2 are partly versioned (rows 3, 5) and 1 has a container version only (row 6).

## 4. Open points for AFS-W5-10

- Redo the whole annex at the G2 tree (the register may change again before G2).
- The 39 older rows were not re-read for versioning here; the dossier and [`EBH_5_SQLITE_ANNEX.md`](../../EBH_5_SQLITE_ANNEX.md) govern them, and the same versioning question applies to them.
- The dossier text still says 39; the final dossier must say the count it measured at G2.
