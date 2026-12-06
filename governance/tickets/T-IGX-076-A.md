# T-IGX-076-A — ARCH-FREEZE platform foundation

## Scope

Product implementation of the approved ARCH-FREEZE foundation. The platform must refuse a non-stable vector store in a strict host, run accepted work from a durable row visible to a second process, classify memory durability separately from atomicity and sharing, pin skill instruction and policy content, apply the existing MCP identity refusal on every strict composition and execution path, and keep an unknown external effect from starting another external operation.

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-076-A.md`](plans/PLAN_T-IGX-076-A.md).

Write set, by package:

- Vector refusal and removal of silent in-memory vector stubs: integration catalog status, Milvus and Weaviate stores, the host composition that opens a vector store.
- Out-of-process tasks: queue wiring, document-store task queue, Celery adapter, logical task execution.
- Session and memory admission: durability evidence, not a conditional-store type check.
- Skill instruction and policy pinning, without weakening platform, application, or client policy.
- MCP strict composition: existing identity assertion driven by host posture.
- External-effect recovery: existing ledger and reconciliation; no automatic compensation on an unknown result.
- Verification of mechanisms that already pass, plus one existing full gate. No new orchestration system.

## Plan digest

Plan digest: 2c70d92ea5b6ff7773d7bf83bdaaff61c49ab94069273e163a64e1b513a40275

## Approved

Approved: operator-delegate @ 2026-11-26T11:08:00+01:00
Delegation: operator chat commission 2026-11-26 to implement the approved ARCH-FREEZE foundation plan without a further planning round

## Test contract

One `uv run pytest` at a time. Package tests are named in the canonical plan. The closing step is one existing full gate after the packages land. Do not weaken tests. Do not mark freeze acceptance rows as passed in this ticket.

## Out of scope

Scenario Factory product code, new vendor integrations, live provider accounts, a second execution engine, a second identity system, a second policy engine, a second task queue, and a new memory subsystem. Kafka remains an unbuilt broker. Mongo organization memory stays refused until it meets the same evidence gate. Procedural memory is not a new store.

## Lifecycle state

in_progress

## Checkpoint — EC04-R01-UNBLOCK-01 (Package C + G)

Session: INTEGRAX | ENTERPRISE CAMPAIGN | PRE-FCS | EC04-R01-UNBLOCK-01 @ 2026-12-01T11:30:00+01:00 (baseline `dc91fed21fa93d8a6c0d4de4cb683ed34e3ddac5`, write-set exclusive; no Arch-Freeze duplicate edits).

Corrective: route `SQLiteSessionStorage` / `DocumentStoreSessionStorage` / `InMemorySessionStorage` session admission imports through `intergrax.runtime.execution.session_host_composition` (EE facade); preserve admission semantics.

Evidence @ `development` checkout:

- `uv run pytest tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py tests/unit/architecture/test_ebh_4_r1_r3_b6_r3_plugin_abi_gate.py -q` → 14 passed
- `uv run pytest tests/unit/applications/test_af_c_mem_package_c_session_durability_admission.py tests/unit/applications/test_fc2_memory_org_session_admission.py tests/unit/applications/test_mem_audit5a_production_provider_admission.py tests/unit/applications/test_mem_audit5a_r2_provider_identity_binding.py tests/unit/applications/test_rw_tenant_strict_unscoped_memory.py -q` → 47 passed, 1 failed (`test_ten_08b_strict_with_tenant_composes` — `ORG_STORE_NOT_DURABLE` on baseline HEAD before import delta; outside this write set)
- `uv run ruff check intergrax/applications/_shared/memory_provider_admission.py` → pass; `git diff --check` → pass
- Prior D4 26/26 evidence retained (import-only delta; no full Package 0 re-run)

## Checkpoints

### Package C item 7 — user profile multi-host admission (MEMORY-MULTIHOST-ADMISSION-02)

`validate_memory_platform_wiring_admission` rejects PRODUCT persistent user profile stores when `HostMeta.required_persistence_topology` is `SHARED_MULTI_HOST`: `SQLiteUserProfileStore`, `DocumentStoreUserProfileStore` (including CAS-capable backends), and other stores without an established shared atomic `save_profile` contract raise `PROVIDER_NOT_DURABLE`; qualification and durability evidence must still bind before this gate (not a qualification miss). Single-host SQLite with trusted evidence unchanged. Regressions: `test_product_multi_host_sqlite_with_trusted_evidence_rejects_without_shared_atomic_store`, `test_product_multi_host_document_store_user_profile_rejects_without_profile_save_atomicity` in `test_mem_audit5a_production_provider_admission.py`.

### Package C item 2-3 - MEM-FINAL-AUDIT-5B session restart qualification (MEMORY-RESTART-QUALIFICATION-01)

Session: INTEGRAX | INTELLIGENCE | FOUNDATION | MEMORY-RESTART-QUALIFICATION-01 @ 2026-12-01T12:04:22+01:00 (baseline `9437faf17b32d72c43822cb1f31663caf362e589`; write-set: `tests/unit/applications/test_mem_final_audit_5b_sqlite_production_restart_e2e.py`, this checkpoint).

Evidence: offline RESTART_REOPEN on `sqlite.session_storage` via `create_sqlite_session_storage(data_dir=...)` — session and message persisted, reopened storage recalls same tenant, session, and history; durability record `provider_id=sqlite.session_storage`, `capability=SESSION_STORAGE`, `proof_kind=RESTART_REOPEN`, `evidence_source=mem_final_audit_5b_session_restart_reopen`, bound to the same qualification run as the real user-profile harness (not copied from profile evidence).

Tests (sequential):

- `tests/unit/applications/test_mem_final_audit_5b_sqlite_production_restart_e2e.py` -> 5 passed
- `tests/integration/runtime/nexus/session/test_sqlite_session_storage_persistence.py` -> 1 passed
- `tests/unit/applications/test_mem_audit5a_production_provider_admission.py` -> 20 passed
- `tests/unit/applications/test_mem_audit5a_r2_provider_identity_binding.py` -> 12 passed
- `tests/unit/applications/test_af_c_mem_package_c_session_durability_admission.py` -> 5 passed
- `tests/unit/applications/test_fc2_memory_org_session_admission.py` -> 7 passed
- `uv run ruff check tests/unit/applications/test_mem_final_audit_5b_sqlite_production_restart_e2e.py` -> pass; `git diff --check` -> pass; `uv run python -m scripts.governance.igx_gov ticket` -> pass (`push-fast`).

Package C formal closeout not asserted; negative 5b scenarios (missing durability, mismatched run id) unchanged.
