# AFS-W2-09 Tenant campaign B record (NT-01..NT-16)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-09). Legacy ref: PT-T01.
Base: `development` at 4cc2afcb9 (AFS-W3-18 and AFS-W3-19 merged). First run at 6003cb0db; this revision re-measures the three HELD_OUT rows. Registry SSOT: `tests/unit/campaign_b/_pt_t01_matrix.py`.

## Run

Superseded: the first run (6003cb0db) and its single failure (`test_rag_retrieve.py::test_rag_retrieve_diagnostics_include_graph_trace_fields`, missing `langchain_core`) are history; that file is no longer mapped (NT-14 maps the step-metadata test and `test_rag_source_scope_seal.py`). The current run is under "Third revision" below.

## Scenario results

| NT | Finding | Disposition | Result |
|---|---|---|---|
| NT-01 | A4-044 | ACTIVE | PASS |
| NT-02 | A4-015 | ACTIVE | PASS |
| NT-03 | A4-026 | ACTIVE | PASS |
| NT-04a | A4-027 | ACTIVE | PASS |
| NT-04b | A4-026 | ACTIVE | PASS (`tests/unit/architecture/test_nt_ten_10_3_default_tenant_detector.py`: AST detector over field defaults, keyword, argument and `or` fallbacks across `intergrax`, `agents`, `applications`; seeded negative flags every pattern; live allowlist empty) |
| NT-05 | A4-037 | ACTIVE | PASS (`test_fc1_harness_strict_persistence_wiring.py`: `::test_reject_and_escalate_verdicts_are_recorded_through_materialization` (2 parametrized nodes), and the STRICT refusals `::test_strict_harness_runtime_refuses_missing_human_store_without_ack` and `::test_strict_worker_composition_refuses_missing_persistence`). First mapping was wrong (it named the tool-wiring store test). |
| NT-06 | A4-007 | ACTIVE | PASS (runtime refusal: `tests/unit/applications/test_a4007_caller_import_refusal.py`, NT-A7C-01..08 record `importlib.import_module` and assert the refusal and that the synthetic module was never imported, plus controls CTL-A7C-01..03, 05, 06; `tests/unit/scripts/test_a4007_migration_gate_allowlist.py`, NT-A7C-09, 10 and CTL-A7C-04 for the two gate entry points). Second mapping was wrong: `test_wa_agent_import_rule.py` and `test_wa_boundary_inversion_gate.py` are static gates that cannot see config-driven dynamic loaders. |
| NT-07 | A2-049 | ACTIVE | PASS (`tests/qualification/trace_x/test_trace_x_p6_nt07_new_file_not_self_inventoried.py`; RED against the import-time inventory, GREEN with the committed snapshot) |
| NT-08 | A6-007 | CONDITIONAL (PT-WD owns) | PASS (mapped test) |
| NT-09 | X-ESC-E2 | ACTIVE | PASS (`test_decision_finalization_persistence.py`, concurrent race and replay; `test_wf_decision_finalization_strict.py`). X-ESC-E2 text in RW_PLAN_v21.md: 'durable binder concurrent finalization' (line 132) and NT-ROW-151 'a shipped STRICT host binds a durable decision finalization store or refuses' (line 675, the strict file); the first mapping covered only the concurrency half. |
| NT-10 | X-TLX | ACTIVE | PASS |
| NT-11 | A8-020 | ACTIVE | PASS (`test_legacy_runtime_document_tenant_scope.py` for `from_legacy_rag_hit`; `test_wf_campaign_b_tenant_bridge.py` for `from_langchain_document`; run with `--extra llm-langchain-ollama`, 9 passed, 0 skipped). First mapping was wrong (a vector-store write refusal). |
| NT-12 | X-A4-016 | ACTIVE | PASS (`test_wb_llm_resolver_delegation.py::test_foreign_tenant_run_does_not_receive_the_routing_record` plus positive control `::test_unscoped_routing_record_is_consumed_once`; `test_wb_llm_resolver_canonical.py::test_nt_wb_27_shared_adapter_record_is_tenant_scoped` and `::test_nt_wb_28_foreign_tenant_consume_returns_nothing`) |
| NT-13 | X-A8-003 | CONDITIONAL, NOT PASSED | NOT PASSED, pending Q-WB-03 (Operator decision, KR-35; the criterion is not changed here). `RW_PLAN_v21.md:671` requires each configured Tier-3-only value to be carried by the projection or refused. Mapped nodes pass (`test_wb_profile_projection.py`, `test_wb_profile_projection_registry.py`, new `test_nt13_not_projected_values_have_a_consumer.py`) but passing them does not decide the criterion. See "NT-13 enforcement evidence". |
| NT-14 | X-S2b | ACTIVE | PASS (new `tests/unit/tools/providers/rag/test_nt14_step_metadata_cannot_widen_rag_scope.py`, 3 nodes through `run_search_job`, plus `test_rag_source_scope_seal.py`). A temporary mutation of `request_metadata` (step metadata merged over the request metadata) turned 2 of 3 nodes RED (`'ws-other' == 'ws-host'`, scope present); reverted. First mapping was wrong (retrieval refuses without a bound tenant). |
| NT-15 | X-ESC-E4 | ACTIVE | PASS (`test_wf_experiment_store_tenant.py`, `test_harness_auth.py::test_sec_r1_idp_only_dependency_fail_closed`, and cross-tenant debug routes `test_wf_debug_tenant_authority.py::test_wf_debug_identity_provider_tenant_authority_enforced` and `::test_wf_debug_experiment_cross_tenant_mutations_rejected`) |
| NT-15e | X-ESC-E5 | ACTIVE | PASS (`tests/unit/runtime/enterprise_reliability/test_afs_w3_18_provider_invocation_tenant.py`) |
| NT-16 | A7-031 | ACTIVE | PASS (`test_xd06_provider_boundary.py::test_xd06_tenant_credential_is_not_released_for_another_tenant_scope`, and the 10 equivalent proof nodes of the eight EBH7 skips, all executed and passing, none needs Docker; see "NT-16 equivalent proofs") |

16 ACTIVE rows, the CONDITIONAL NT-08 (mapped test passes) and the CONDITIONAL NT-13 (NOT PASSED, pending Q-WB-03) make 18 rows; no row is HELD_OUT. Acceptance NT-01..NT-16 PASS is therefore met for 17 of 18 rows; NT-13 is open.

### NT-15e (KR-37)

The contract and store tenant fields landed with AFS-W3-18 (#1619). Remaining gap closed here: AFS-W3-18 bumped the SQLite schema to 2 in place and refused any schema-1 file, so legacy data had no migration. The store now migrates schema 1 to 2 (`ALTER TABLE ... ADD COLUMN tenant_id NOT NULL DEFAULT ''`, version row updated in one transaction, the pattern of `intergrax/experiments/store.py`). Legacy rows carry the empty tenant marker: no tenant read matches them, and no tenant can claim or complete a legacy `invocation_id` (conflict error). SQLite reads with a missing or blank `tenant_id` raise `ProviderInvocationStoreError`. RED before the change: 4 failed (migration, legacy claim, blank-tenant reads x2). GREEN after: 41 passed (tenant file and `test_prod_q_r1_pis_01_provider_invocation_store.py`). The AFS-W3-18 negatives (cross-tenant read, claim and complete, restart isolation) pass for sqlite, host memory and the test double.

### NT-04b

The held reason named the TENANT-X R1 regex scan (seven fixed files). The A4-027 detector-scope requirement (FRZ-TEN-10, NT-TEN-10-3) is the AST detector `tests/unit/architecture/_tenant_default_detector.py`, already extended to class-body field defaults, keyword and argument defaults, `get` defaults and `or "default"` fallbacks over the whole product tree. Its seeded fixture flags all 11 patterns and the live tree has no hit. The row is mapped to that gate. The R1 regex scan file was not changed and remains narrower; it is not the A4-027 gate.

### NT-07 and Q-T01-01

Q-T01-01 is closed by this change: the fixer for the trace_x classification file landed here. NT-04b needed no fixer (above).

NT-07 defect: `_INVENTORIED_RESTART_RESUME_PATHS` in `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py` was `discover_restart_resume_path_keys()` at import, so a new real file with a marker under `intergrax/runtime/execution/` or `intergrax/contracts/execution_continuation` inventoried itself and classified as A_CANONICAL_RESUME.

Fix: a committed, sorted snapshot of 183 inventoried paths replaces the import-time discovery; the comment states that adding a path is a reviewed edit and that nothing regenerates it. A discovered path outside the snapshot classifies as G_UNCLEAR (gate fails via `unclassified`); a snapshot path that is no longer discovered becomes an orphan (gate fails). The registry is built from the union of snapshot and discovery so both cases surface.

Snapshot review: the inventory requirement came with commit 1c0b12035 (2026-11-26). Files added since under the discovery roots and discovered by the markers: 3 checked (`applications/local_workspace_application/host/continuation_state.py`, `.../host/source_scope_authority.py`, `intergrax/runtime/governance/post_run_governance_binding.py`); none is a path that was silently self-inventoried: the first and third already had per-file overrides (A and D) and the second is the Defect 2 file below. The other 180 paths predate that commit and were not re-audited one by one.

Defect 2 (q02, q08, q11 red): `applications/local_workspace_application/host/source_scope_authority.py` was unclassified. It guards host task execution and forwards `resume_checkpoint` and `restore_existing_execution` unchanged to the inner execution (lines 90-105); it neither restores nor decides resume. It gets a per-file override to A_CANONICAL_RESUME, like the neighbouring LKW host composition files (B, C, D and E do not describe it); no prefix for the application.

Scenario: the NT-07 test seeds a real file with a resume marker under `intergrax/runtime/execution/` in a temporary discovery tree and runs the gate in a fresh interpreter. Against the old import-time inventory it fails (`A_CANONICAL_RESUME == G_UNCLEAR`); with the snapshot it passes. A second test checks the stale-entry orphan. Run: `test_trace_x_p6_closed_world_gates.py`, `test_trace_x_p6_adversarial_bundle.py`, `test_trace_x_p6_restart_resume_directory_prefix.py`, the NT-07 file and `test_pt_t01_matrix_registry.py`: 55 passed, 1 skipped (adversarial bundle session manifest missing, pre-existing).

## Remap after the independent check (second revision)

The independent check did not accept the first mapping of NT-05, NT-09, NT-11, NT-12, NT-13, NT-14 and NT-15: those rows named tests that do not exercise the scenario in `scripts/qualification/campaign_b_w2_alpha/probes/pp_ten.py`. The first mapping of these rows was wrong; the table above carries the corrected nodes (a row may now name several). No skipped node counts as PASS: the only skip in the run below is `test_trace_x_p6_adversarial_bundle.py` (session manifest missing, not a mapped node, pre-existing).

Second-revision run: 204 passed, 1 skipped (the adversarial bundle above). Superseded by the third-revision run.

### Restart/resume classification (path-exact)

Read each file before moving it. B_CANONICAL_RETRY: `intergrax/runtime/nexus/orchestration/graph_runner.py` (RetryCoordinator, ExecutionAttemptRetryService), `intergrax/queueing/worker/dispatcher.py` and `intergrax/queueing/providers/document_store/colocated_worker.py` (retry policy, attempt lifecycle, terminal service; no checkpoint restore). D_SANCTIONED_NON_RESUMABLE (read-only): `intergrax/runtime/notifications/templates/{escalation,hitl,partial_result}.py` (print the resume token), `intergrax/runtime/task/active_task_registry_fulfillment_task_context_reader.py` (in-flight binding projection), `intergrax/runtime/runtime_inspection/adapters/continuation_read.py` (inspection read adapter), `intergrax/contracts/runtime_inspection/sections.py` (section types), `intergrax/applications/_shared/checkpoint_introspection_routes.py` (GET-only). `intergrax/contracts/execution_continuation_read.py` (a Protocol read port, no pause/resume commands) is also D by a per-file override in the third revision; the directory-prefix test excludes only that file, the rest of the `execution_continuation*` family stays A.

### Runtime event tenant propagation gate

Superseded by the third revision below (discovery, factory forwarding, alias handling). History: the gate scanned four fixed files (`uaep_executor.py`, `trace_middleware.py`, `runtime_execution_context.py`, `context_skill_recording.py`; git history shows two files before AFS-W3-19 and four after, never five).

## Tenant-propagation gate emitter

Emitter: `scripts/maintenance/check_runtime_event_tenant_propagation.py` (discovers every product emitter, 24 files at this revision; four fixed files before the second revision). Negative tests, all passing: `tests/unit/scripts/test_t01_runtime_event_tenant_propagation_emitters.py::test_nt_t01_a4_006_seeded_emitter_without_tenant_is_reported` (a seeded `RuntimeEvent(...)` without `tenant_id` is reported with file and line), `test_invalid_tenant_binding_is_reported` (missing, `None`, empty, blank, comment, string, attribute forms), `test_missing_emitter_file_is_reported`, and `tests/unit/scripts/test_check_runtime_event_tenant_propagation.py`. The gate output (`<file>:<line>: RuntimeEvent missing tenant_id=`, exit 1) is the row input for AFS-W7-06.

## Third revision (after the failed merge review of PR 1667)

### A4-006 product defect and the emitter gate

`_emit_hook_violation` in `intergrax/runtime/middleware/hook_runtime_guard.py` called `build_platform_signal_event` without `tenant_id`, so every `platform.hook.*` event persisted with tenant `""`. The gate missed it because it only checked literal `RuntimeEvent(` calls. Fix: `tenant_id=ctx.subject.tenant_id` (the hook context's authoritative subject, as `trace_middleware.py` does). A hook context without a subject tenant stays tenantless (`None`, the existing contract; nothing is invented); `test_hook_violation_without_context_tenant_keeps_the_tenantless_contract` pins that. RED before the fix: the hook_blocked, hook_error and hook_timeout durable tests (3 failures, rows read under `tenant-a` returned nothing); GREEN after. The durable tests now give the hook context a real tenant and assert the row is persisted under it, that tenant `""` returns nothing and that another tenant returns nothing.

Callers of `build_platform_signal_event`: `adaptive_runtime_events.py` (required `tenant_id`, passed), `security_events.py` (`ctx.subject.tenant_id`), `diagnostic_subsystem_failure_evidence.py` (required, passed), `nexus_lifecycle_hooks.py` (`task.tenant_id`), `hook_runtime_guard.py` (fixed). `capacity/events.py` (seven `publish_*` functions) forwards a parameter `tenant_id: str = "harness"`: platform-level capacity signals with the platform tenant literal, legitimately not tenant-scoped; not changed. The other tenant-forwarding factories (`ingest_attachments_for_session`, `record_ingestion_failed`) have callers that all pass `tenant_id=` explicitly.

Gate design (`scripts/maintenance/check_runtime_event_tenant_propagation.py`): a function with an optional `tenant_id` parameter (default `None`) that forwards it into `RuntimeEvent(...)` or into another such function is a forwarding factory (transitive). Every call of a factory must name `tenant_id=`; an explicit `tenant_id=None` is a visible choice and accepted, omission is reported as `call to <name>() does not pass tenant_id= (lost through a factory)`. No allowlist. `RuntimeEvent` imported under an alias (`import ... as`, `X = RuntimeEvent`) is recognised. New tests: factory caller negative through `main()`, transitive detection, explicit-keyword positive, aliased import, and a pin that the four former emitter files stay discovered.

What the gate cannot see: `model_copy(update=...)` and `partial(...)` of an event or factory, a tenant value that is itself defaulted (`tenant_id=x or ""`, `tenant_id=tenant or "default"`: a non-constant keyword counts as bound), factories reached through attribute or dynamic dispatch, and callers that pass `**kwargs`.

### NT-11 and the skip rule

The PT-T01 gate (`tests/unit/campaign_b/test_pt_t01_tracked_negatives.py`) accepted exit code 0 for an all-skipped run. It now rejects any run with a skipped test, a deselected-only run and a run that collected nothing, with a message naming the missing optional extra (`tracked_run_problem`); tests cover the all-skipped, no-tests, failing and clean cases and one end-to-end run of an `importorskip` module. CI: the gate runs in the `unit-tests.yml` job "Full unit regression gate" (`pytest tests/unit -m "gate and not no_ci"`), which installs `dev-ci`, `dev-unit-cert` and `integrations-postgresql`. `dev-unit-cert` brings `langchain-core`, which is all `test_wf_campaign_b_tenant_bridge.py` needs (`importorskip("langchain_core")`); `llm-langchain-ollama` is NOT installed there and is not needed by the mapped node. A run without `langchain_core` now fails the row instead of passing it. `.github` is unchanged.

### NT-16 equivalent proofs (A7-031)

The eight mandatory skips of `EBH_7_SKIP_DISPOSITION_REGISTER` (EBH7-TEN-E2E-04, -07, -11, -14; EBH7-XDM-010, -016, -017, -029) were accepted as N/A on routed equivalent nodes that were not re-executed. The 10 equivalent nodes named in `tests/qualification/ebh_7/_ebh7_skip_disposition_register.py` are now mapped to NT-16 and were run with `--extra dev-ci --extra llm-langchain-ollama` (duckdb needed by two nodes comes from `dev-ci`, as in CI): 10 passed, 0 skipped. All eight have an equivalent; none needs Docker.

### NT-13 enforcement evidence (not passed)

NT-13 is marked CONDITIONAL / NOT PASSED in the matrix (`held_out_reason` names Q-WB-03) and here; KR-35 and criterion Q-WB-03 are an Operator decision and the criterion is untouched. Every Tier-3-only value (38 across the memory, cost, reliability, policy and adaptive projections) names a consumer module. `test_nt13_not_projected_values_have_a_consumer.py` checks that each named module reads its field and adds behavioural flag-on versus flag-off evidence for the values that had none: `include_cross_session_episodic`, `session_index_top_k`, `session_index_score_threshold`, `vector_index_namespace` reach the runtime config; `tenant_fairness_quotas_enabled`, `forecasting_enabled`, `optimization_recommendations_enabled`, `compensation_enabled`, `partial_results_enabled` switch their wiring. Existing behavioural evidence: retention, scope boundary and consolidation in `test_memory_profile_runtime_bridge.py`; cost limits and enforcement mode in `test_harness_cost_wiring.py` (both marked `no_ci`, so they are not part of the CI gate run).

Value that NO consumer enforces (product gap, not fixed here): `AdaptiveProfile.business_outcome_webhook`. `BusinessOutcomeWebhookVerifier` takes the config but nothing in production builds it from the profile; only `test_business_outcome_webhook.py` constructs it. Also noted: `tenant_quota_wiring.py` hardcodes the tenant list `["tenant_a", "tenant_b", "tenant_c"]` for the fairness pools, so the flag is read but the quota plan does not cover real tenants.

### Other changes

`intergrax/contracts/execution_continuation_read.py` is classified D_SANCTIONED_NON_RESUMABLE (pure read Protocol); the directory-prefix test excludes only that file and still requires A for the rest of the family. The matrix registry test now checks that every named `::node` exists in its file, and that NT-13 stays out of the active gate while Q-WB-03 is undecided.

### CI coverage of the hook tenant tests and the replay-X evidence head

`test_hook_runtime_guard.py` and `test_hook_runtime_guard_error_timeout_durable.py` carry `no_ci`: CI (`pytest tests/unit -m "gate and not no_ci"`) does not run them. A hook tenant test that CI does run did not exist, so `tests/unit/runtime/middleware/test_hook_violation_event_tenant.py` (markers `unit`, `gate`, no `no_ci`; in-memory store and event bus) asserts that a blocked hook stores its event under the context tenant, that `""` and another tenant return nothing, and that a context without a tenant stays tenantless. With the fix removed, the first test fails (RED); with it, both pass.

The replay-X scoped row for `hook_runtime_guard.py` has its own evidence head, `AFS_W2_09_HOOK_TENANT_QUALIFICATION_HEAD` = `42b85f0ff676314c395ce5784a0d3121dfee938f` (the commit that contains the fix); the cited test file was run at exactly that commit: 3 passed. The earlier sqlite row keeps its own head.
