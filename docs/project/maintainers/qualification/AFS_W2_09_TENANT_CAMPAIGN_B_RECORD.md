# AFS-W2-09 Tenant campaign B record (NT-01..NT-16)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-09). Legacy ref: PT-T01.
Base: `development` at 4cc2afcb9 (AFS-W3-18 and AFS-W3-19 merged). First run at 6003cb0db; this revision re-measures the three HELD_OUT rows. Registry SSOT: `tests/unit/campaign_b/_pt_t01_matrix.py`.

## Run

Latest run: see "Twelfth revision (AFS-W2-09-R3, final run at 14a555a3c)", the single table there is the result of record; the counts in this paragraph and in earlier revisions are history. Superseded: the first run (6003cb0db) and its single failure (`test_rag_retrieve.py::test_rag_retrieve_diagnostics_include_graph_trace_fields`, missing `langchain_core`) are history; that file is no longer mapped (NT-14 maps the step-metadata test and `test_rag_source_scope_seal.py`). The current run is under "Fourth revision" below (255 passed (roadmap_replay_x files, matrix registry and tracked negatives, NT-13 and projection tests, hook tenant tests, emitter gate tests, directory-prefix test), before the final development merge; after the merge (PR 1684, 1685 included): 182 passed (roadmap_replay_x files, emitter gate tests, matrix registry, hook tenant tests)).

## Scenario results

| NT | Finding | Disposition | Result |
|---|---|---|---|
| NT-01 | A4-044 | ACTIVE | PASS |
| NT-02 | A4-015 | ACTIVE | PASS (`test_fc1_harness_strict_persistence_wiring.py::test_tier2_build_context_takes_posture_from_the_host` and the real refusal `::test_strict_tier2_context_without_host_admission_configuration_fails_closed`, which asserts `StrictExternalWorkHostAgentInjectionError` and `ToolDependencyAttemptBoundaryMaterializationError`) |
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
| NT-13 | X-A8-003 | ACTIVE, PASS (eighth revision) | PASS. Q-WB-03 / KR-35 is decided as a refusal (Operator, 2026-12-13): a strict composition (`wiring_fails_closed`: PRODUCT profile or STRICT mode) that asks for one of the three values without a production consumer raises `UnconsumedProfileValueError` naming the field (`test_nt13_unconsumed_profile_values_refused.py`); the neutral value and the laboratory posture stay valid. The projection tests prove the other 35 values are carried or consumed. See "Eighth revision". |
| NT-14 | X-S2b | ACTIVE | PASS (new `tests/unit/tools/providers/rag/test_nt14_step_metadata_cannot_widen_rag_scope.py`, 3 nodes through `run_search_job`, plus `test_rag_source_scope_seal.py`). A temporary mutation of `request_metadata` (step metadata merged over the request metadata) turned 2 of 3 nodes RED (`'ws-other' == 'ws-host'`, scope present); reverted. First mapping was wrong (retrieval refuses without a bound tenant). |
| NT-15 | X-ESC-E4 | ACTIVE | PASS (`test_wf_experiment_store_tenant.py`, `test_harness_auth.py::test_sec_r1_idp_only_dependency_fail_closed`, and cross-tenant debug routes `test_wf_debug_tenant_authority.py::test_wf_debug_identity_provider_tenant_authority_enforced` and `::test_wf_debug_experiment_cross_tenant_mutations_rejected`) |
| NT-15e | X-ESC-E5 | ACTIVE | PASS (`tests/unit/runtime/enterprise_reliability/test_afs_w3_18_provider_invocation_tenant.py`) |
| NT-16 | A7-031 | ACTIVE | PASS (`test_xd06_provider_boundary.py::test_xd06_tenant_credential_is_not_released_for_another_tenant_scope`, and the 10 equivalent proof nodes of the eight EBH7 skips, all executed and passing, none needs Docker; see "NT-16 equivalent proofs") |

17 ACTIVE rows (NT-13 became ACTIVE in the eighth revision) and the CONDITIONAL NT-08 (mapped test passes) make 18 rows; no row is HELD_OUT. Acceptance NT-01..NT-16 PASS is met for 18 of 18 rows (NT-08 conditional on PT-WD ownership).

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

Second-revision run: 204 passed, 1 skipped (the adversarial bundle above). Superseded by the run in the "Fourth revision" section (255 passed (roadmap_replay_x files, matrix registry and tracked negatives, NT-13 and projection tests, hook tenant tests, emitter gate tests, directory-prefix test), before the final development merge; after the merge (PR 1684, 1685 included): 182 passed (roadmap_replay_x files, emitter gate tests, matrix registry, hook tenant tests)).

### Restart/resume classification (path-exact)

Read each file before moving it. B_CANONICAL_RETRY: `intergrax/runtime/nexus/orchestration/graph_runner.py` (RetryCoordinator, ExecutionAttemptRetryService), `intergrax/queueing/worker/dispatcher.py` and `intergrax/queueing/providers/document_store/colocated_worker.py` (retry policy, attempt lifecycle, terminal service; no checkpoint restore). D_SANCTIONED_NON_RESUMABLE (read-only): `intergrax/runtime/notifications/templates/{escalation,hitl,partial_result}.py` (print the resume token), `intergrax/runtime/task/active_task_registry_fulfillment_task_context_reader.py` (in-flight binding projection), `intergrax/runtime/runtime_inspection/adapters/continuation_read.py` (inspection read adapter), `intergrax/contracts/runtime_inspection/sections.py` (section types), `intergrax/applications/_shared/checkpoint_introspection_routes.py` (GET-only). `intergrax/contracts/execution_continuation_read.py` (a Protocol read port, no pause/resume commands) is also D by a per-file override in the third revision; the directory-prefix test excludes only that file, the rest of the `execution_continuation*` family stays A.

### Runtime event tenant propagation gate

Superseded by the third revision below (discovery, factory forwarding, alias handling). History: the gate scanned four fixed files (`uaep_executor.py`, `trace_middleware.py`, `runtime_execution_context.py`, `context_skill_recording.py`; git history shows two files before AFS-W3-19 and four after, never five).

## Tenant-propagation gate emitter

Emitter: `scripts/maintenance/check_runtime_event_tenant_propagation.py` (discovers every product emitter, 24 files at this revision; four fixed files before the second revision). Negative tests, all passing: `tests/unit/scripts/test_t01_runtime_event_tenant_propagation_emitters.py::test_nt_t01_a4_006_seeded_emitter_without_tenant_is_reported` (a seeded `RuntimeEvent(...)` without `tenant_id` is reported with file and line), `test_invalid_tenant_binding_is_reported` (missing, `None`, empty, blank, comment, string, attribute forms), `test_missing_emitter_file_is_reported`, and `tests/unit/scripts/test_check_runtime_event_tenant_propagation.py`. The gate output (`<file>:<line>: RuntimeEvent missing tenant_id=`, exit 1) is the row input for AFS-W7-06.

## Third revision (after the failed merge review of PR 1667)

### A4-006 product defect and the emitter gate

`_emit_hook_violation` in `intergrax/runtime/middleware/hook_runtime_guard.py` called `build_platform_signal_event` without `tenant_id`, so every `platform.hook.*` event persisted with tenant `""`. The gate missed it because it only checked literal `RuntimeEvent(` calls. Fix: `tenant_id=ctx.subject.tenant_id` (the hook context's authoritative subject, as `trace_middleware.py` does). A hook context without a subject tenant stays tenantless (`None`, the existing contract; nothing is invented); `test_hook_violation_without_context_tenant_keeps_the_tenantless_contract` pins that. RED before the fix: the hook_blocked, hook_error and hook_timeout durable tests (3 failures, rows read under `tenant-a` returned nothing); GREEN after. The durable tests now give the hook context a real tenant and assert the row is persisted under it, that tenant `""` returns nothing and that another tenant returns nothing.

Callers of `build_platform_signal_event`: `adaptive_runtime_events.py` (required `tenant_id`, passed), `security_events.py` (`ctx.subject.tenant_id`), `diagnostic_subsystem_failure_evidence.py` (required, passed), `nexus_lifecycle_hooks.py` (`task.tenant_id`), `hook_runtime_guard.py` (fixed). `capacity/events.py` (seven `publish_*` factories, `tenant_id: str = "harness"` at events.py:21, 43, 66, 85, 108, 127, 147) is NOT legitimately tenant-free for the governed path; it is an open product gap, not fixed in this PR. The emitter gate cannot see it: `_has_optional_tenant_parameter` (check_runtime_event_tenant_propagation.py:79-90) recognises only a `None` default (or an Optional annotation with a default), so a `"harness"` default is not a forwarding factory. The scheduler holds `self._tenant_id` but calls `publish_scale_failed(self._publish, action, reason=...)` (scheduler.py:639) and `publish_scale_requested(self._publish, plan)` (scheduler.py:656) without it (only `publish_scale_applied`, scheduler.py:589, passes it, with `or "harness"`); `governance.py:38, 59, 73, 87`, `evaluator.py:103` and `provisioner.py:158` pass none either. Once `publish` is set, a governed scheduler holding a real tenant emits `"harness"` events. Latent today: no product caller passes `publish` (`wire_application_scaling`, scaling_wiring.py:46, accepts it and defaults its own `tenant_id` to `"harness"`; its only caller, `lab_application/host/factory.py:224`, passes `event_bus` only). The other tenant-forwarding factories (`ingest_attachments_for_session`, `record_ingestion_failed`) have callers that all pass `tenant_id=` explicitly.

Gate design (`scripts/maintenance/check_runtime_event_tenant_propagation.py`): a function with an optional `tenant_id` parameter (default `None`) that forwards it into `RuntimeEvent(...)` or into another such function is a forwarding factory (transitive). Every call of a factory must name `tenant_id=`; an explicit `tenant_id=None` is a visible choice and accepted, omission is reported as `call to <name>() does not pass tenant_id= (lost through a factory)`. No allowlist. `RuntimeEvent` imported under an alias (`import ... as`, `X = RuntimeEvent`) is recognised. New tests: factory caller negative through `main()`, transitive detection, explicit-keyword positive, aliased import, and a pin that the four former emitter files stay discovered.

What the gate cannot see (blind spots, stated honestly): factories whose `tenant_id` default is not `None` (the `"harness"` case above, or any other constant); a factory that renames or normalises the parameter before forwarding (`t = tenant_id or ...; RuntimeEvent(tenant_id=t)`); a tenant value that is itself defaulted at the call site (`tenant_id=x or ""`, `tenant_id=tenant or "default"`: any non-constant keyword counts as bound); `model_copy(update=...)`, `model_construct(...)` and `partial(...)` of an event or factory; an alias with an annotation (`X: type[RuntimeEvent] = RuntimeEvent`); subclasses of `RuntimeEvent`; dynamic dispatch (`getattr`, dict of callables); factories are matched by bare name across modules, so two functions with one name are not told apart. Handled, so not blind spots: `**kwargs` callers (reported: no `tenant_id=` keyword) and attribute calls (`module.factory(...)`, matched by attribute name). An unreadable product file used to be skipped silently (`_product_files`); it now fails closed and is reported (`<file>: unreadable product file`), with a RED/GREEN test.

### NT-11 and the skip rule

The PT-T01 gate (`tests/unit/campaign_b/test_pt_t01_tracked_negatives.py`) accepted exit code 0 for an all-skipped run. It now rejects any run with a skipped test, a deselected-only run and a run that collected nothing, with a message naming the missing optional extra (`tracked_run_problem`); tests cover the all-skipped, no-tests, failing and clean cases and one end-to-end run of an `importorskip` module. CI: the gate runs in the `unit-tests.yml` job "Full unit regression gate" (`pytest tests/unit -m "gate and not no_ci"`), which installs `dev-ci`, `dev-unit-cert` and `integrations-postgresql`. `dev-unit-cert` brings `langchain-core`, which is all `test_wf_campaign_b_tenant_bridge.py` needs (`importorskip("langchain_core")`); `llm-langchain-ollama` is NOT installed there and is not needed by the mapped node. A run without `langchain_core` now fails the row instead of passing it. `.github` is unchanged.

### NT-16 equivalent proofs (A7-031)

The eight mandatory skips of `EBH_7_SKIP_DISPOSITION_REGISTER` (EBH7-TEN-E2E-04, -07, -11, -14; EBH7-XDM-010, -016, -017, -029) were accepted as N/A on routed equivalent nodes that were not re-executed. The 10 equivalent nodes named in `tests/qualification/ebh_7/_ebh7_skip_disposition_register.py` are now mapped to NT-16 and were run with `--extra dev-ci --extra llm-langchain-ollama` (duckdb needed by two nodes comes from `dev-ci`, as in CI): 10 passed, 0 skipped. All eight have an equivalent; none needs Docker.

### NT-13 enforcement evidence (not passed)

NT-13 is marked CONDITIONAL / NOT PASSED in the matrix (`held_out_reason` names Q-WB-03) and here; KR-35 and criterion Q-WB-03 are an Operator decision and the criterion is untouched. Every Tier-3-only value (38 across the memory, cost, reliability, policy and adaptive projections) names a consumer module. `test_nt13_not_projected_values_have_a_consumer.py` checks that each named module reads its field and adds behavioural flag-on versus flag-off evidence for the values that had none: `include_cross_session_episodic`, `session_index_top_k`, `session_index_score_threshold`, `vector_index_namespace` reach the runtime config; `forecasting_enabled`, `optimization_recommendations_enabled`, `compensation_enabled`, `partial_results_enabled` switch their wiring. Existing behavioural evidence: retention, scope boundary and consolidation in `test_memory_profile_runtime_bridge.py`; cost limits and enforcement mode in `test_harness_cost_wiring.py` (both marked `no_ci`, so they are not part of the CI gate run).

Three values still have NO production-called consumer (state after the seventh revision). `ReliabilityProfile.delegated_invocation_correlation_durability`: `resolve_delegated_invocation_correlation_for_host` (`delegated_invocation_correlation_wiring.py`) reads it, but no production host composes a `DelegatedExecutionService`; resolving it at host composition without a product decision (which host composes delegated execution, with which provider; or carry-or-refuse under Q-WB-03 / KR-35) would refuse every host without a durable document store, because the product preset sets `REQUIRED`. `AdaptiveProfile.business_outcome_webhook`: the named verifier module takes the webhook configuration as an argument and does not read the profile field, and no host mounts a webhook route. `CostProfile.tenant_fairness_quotas_enabled`: its named module reads it, but no production module calls that wiring.

What the NT-13 tests prove and do not prove. `test_nt13_not_projected_values_have_a_consumer.py` now requires (a) an `ast.Load` attribute read of the field in the named module (a store or a keyword argument does not count) and (b) that some production module under `intergrax`, `agents` or `applications` imports that module (the boundary table only names it as a string); the exceptions are pinned (`_UNCONSUMED` for (a), one entry: the webhook; `_NO_PRODUCTION_CALLER` for (b), three entries: the values named above). It still does not prove that the read value changes behaviour at a running host, or that the importer calls the function; the behavioural cases listed above cover only the values they name. `test_wb_profile_projection_registry.py::test_nt_wb_29_every_unprojected_field_has_a_verified_consumer` is a text search (`\bfield\b` anywhere in the named file, 38 pairs): it proves the module exists and mentions the name (for the webhook the match is the import line `contracts.business_outcome_webhook`), not that it reads the value or is called. NT-13 stays CONDITIONAL, NOT PASSED.

### Other changes

`intergrax/contracts/execution_continuation_read.py` is classified D_SANCTIONED_NON_RESUMABLE (pure read Protocol); the directory-prefix test excludes only that file and still requires A for the rest of the family. The matrix registry test now checks that every named `::node` exists in its file, and that NT-13 stays out of the active gate while Q-WB-03 is undecided.

### CI coverage of the hook tenant tests and the replay-X evidence head

`test_hook_runtime_guard.py` and `test_hook_runtime_guard_error_timeout_durable.py` carry `no_ci`: CI (`pytest tests/unit -m "gate and not no_ci"`) does not run them. A hook tenant test that CI does run did not exist, so `tests/unit/runtime/middleware/test_hook_violation_event_tenant.py` (markers `unit`, `gate`, no `no_ci`; in-memory store and event bus) asserts that a blocked hook stores its event under the context tenant, that `""` and another tenant return nothing, and that a context without a tenant stays tenantless. With the fix removed, the first test fails (RED); with it, both pass.

The replay-X scoped row for `hook_runtime_guard.py` has its own evidence head, `AFS_W2_09_HOOK_TENANT_QUALIFICATION_HEAD` = `42b85f0ff676314c395ce5784a0d3121dfee938f` (the commit that contains the fix); the cited test file was run at exactly that commit: 3 passed. The earlier sqlite row keeps its own head.

## Fourth revision (after the independent acceptance of 42b85f0ff: 17 of 18 rows accepted, NT-13 open)

Changes: the capacity publisher gap and the blind-spot list of the emitter gate are stated above (lines for `capacity/events.py` and "What the gate cannot see"); NT-13 lists three unenforced values (not one); the NT-13 tests require an `ast.Load` read plus a production importer; the emitter gate fails closed on an unreadable file; the PT-T01 tracked-run rule rejects partial deselection, `xfailed` and `xpassed` (one RED proof each: `test_partial_deselection_is_rejected`, `test_xfailed_run_is_rejected`, `test_xpassed_run_is_rejected` failed against the old rule); NT-02 also maps the real refusal test; the never-collected duplicate test functions in `tests/unit/campaign_b/_pt_t01_matrix.py` were removed (the same tests live in `test_pt_t01_matrix_registry.py`, which collects them); the `runtime_boundary_adapters.py` webhook consumer entry carries a comment that the verifier is the intended, not the actual, consumer (comment only; scoped replay row `AFS_W2_09_BOUNDARY_NOTE_QUALIFICATION_HEAD`, run at that commit: 17 passed).

Limits of the mapped proofs, stated so the PASS column is not read as more than it is:

- NT-16: the 10 equivalent nodes cover 8 scenarios (EBH7-XDM-010 and -029 have two nodes each). EBH7-XDM-010, -016 and -029 (sqlite bleed, hardcoded slug, DI bypass) carry no tenant assertion at all: they establish backend, slug and DI-boundary behaviour, not tenant isolation. The tenant isolation proof of NT-16 rests on `test_xd06_provider_boundary.py` and the four TEN-E2E nodes plus XDM-017.
- EBH7-TEN-E2E-04 (`_ebh7_w1w2_reconciliation_probes.py`, tool runtime cross-tenant): the probe asserted only that `ToolScopeViolationError` is raised; it never asserted that the tool side effect did not run. The handler now counts its calls and the probe asserts `handler.calls == 0`.
- NT-04b matches only the literal `"default"` tenant; the `"harness"` and `"mcp"` tenant defaults (for example the capacity publishers and `wire_application_scaling`) remain outside that detector.
- NT-11: `test_legacy_runtime_document_tenant_scope.py::test_compression_receipt_identity_scopes_tenant_attribution` pins that `_derive_receipt_id` yields an EQUAL `receipt_id` for two tenants (`receipt_a.receipt_id == expected_derived == receipt_b.receipt_id`, tracked as EDER-F-0236 / EQOA-A8-020). The tenant is carried in the receipt attribution, not in the id; the test documents that gap and does not close it.
- CI: the NT-13 behavioural cases in `test_memory_profile_runtime_bridge.py` and `test_harness_cost_wiring.py`, and the hook tenant durable tests, are `no_ci`; the CI-run guard for hooks is `test_hook_violation_event_tenant.py`.

Run at the final tree (one run, `--extra dev-ci --extra llm-langchain-ollama`): 255 passed (roadmap_replay_x files, matrix registry and tracked negatives, NT-13 and projection tests, hook tenant tests, emitter gate tests, directory-prefix test), before the final development merge; after the merge (PR 1684, 1685 included): 182 passed (roadmap_replay_x files, emitter gate tests, matrix registry, hook tenant tests).

## Fifth revision (consumers for two NT-13 values, after the FAIL review of 6caf8bec)

History; the webhook credential, quota claim, capacity publisher and NT-13 statements below are superseded by "Sixth revision".

`business_outcome_webhook`: `applications/_shared/business_outcome_webhook_route.py` mounts `POST /v1/adaptive/business-outcome` when `adaptive_profile.enabled` and `business_outcome_webhook.enabled`; `wire_harness_task_control` (used by the host factories) calls it. It verifies the HMAC signature, resolves the tenant's effective adaptive profile and writes the business outcome once into the run's adaptive signal (`SQLiteSignalStore.attach_business_outcome`; a conflicting second outcome is refused). Limits: the signing secret is host-wide, so its holder can name any tenant; a host whose runtime writes signals to a path other than `adaptive_profile.signal_store_path` answers 404; the default business utility weight is 0, so utility changes only when a profile weights it. The signature comparison now works on bytes (a non-ASCII header raised `TypeError`).

`tenant_fairness_quotas_enabled`: `wire_application_environment` calls `resolve_tenant_quota_wiring` with the host tenant and places the plan in `ToolWiringContext.cost_quotas`, read by the `cost.check_quota` tool; the task invocation overlay no longer replaces host quotas with an empty tuple. Hardcoded `tenant_a/b/c` removed. Limits: a host serves one tenant, which gets the whole pool; `used` stays 0, so the quota is a per-request cap answered on request, with no usage accumulation and no automatic enforcement; the `CPU_SECONDS` pool is sized from `max_tool_calls` (unchanged).

Capacity publishers: the `"harness"` tenant default is removed (`events.py`, and the `"harness"` default of `wire_application_scaling`); scheduler, governance, provisioner, collector and evaluator pass the tenant they own, and an unknown tenant stays `None` (the factory is now visible to the emitter gate, which passes). This supersedes the "open product gap" sentences of the third and fourth revisions about that default. Separate defect found while testing, present on `development` and NOT fixed here: the capacity publishers pass `run_id="capacity-..."`, which `build_platform_signal_event` rejects (it requires the bound `run_` identity), so publishing through the real builder raises; 3 tests in `test_capacity_events_gate.py` fail on `development` for this reason. No product caller passes `publish` today. The tenant tests (`test_capacity_event_tenant.py`) therefore capture the builder's arguments and prove the tenant handed over, not a persisted event.

NT-13 stays CONDITIONAL, NOT PASSED, for the delegated correlation value only.

Run (fifth revision): one run of the targeted files (changed behaviour, dependents, matrix registry and tracked negatives, hook tenant, emitter gate, NT-14, directory-prefix): 388 passed, 11 failed. 3 of the failures are tracked negatives run without the optional extras; those nodes pass with `--extra dev-ci --extra llm-langchain-ollama` (4 passed), and the whole tracked-negatives file run with these extras: 49 passed. The other 8 fail identically on `development` (5 task control tests in `test_task_control_bypass_closure.py` and `test_task_control_host_composition.py`, 3 in `test_capacity_events_gate.py`). Replay-X files: 56 passed (exit gates, prod delta disposition, scoped path) and 8 passed (counter integrity, run alone). Evidence run for the new replay rows at 997845b37: 82 passed.

After merging `development` at 1e25408c2: 164 passed, 3 failed (replay-X files, task control, NT-13, webhook, capacity tenant, matrix registry, emitter discovery, hook tenant). The 5 task control failures above no longer occur. The 3 failures are replay-X exit gates for `intergrax/agents/readiness/section_40_12_checklist.py` and `intergrax/applications/_shared/uc11_compliance_golden.py`, changed on `development` without scoped rows; they fail identically on `development` alone and are not fixed here.

## Sixth revision (after the FAIL review of af368a185)

Capacity publishers: each event is now built by the real `build_platform_signal_event`. Inside an execution it is emitted under the active identity; outside one, under an identity minted by the execution identity authority and unbound afterwards. The signal id moved from `task_id` (where it was not a valid TaskId) to the payload; the unused `run_id` parameters are removed. `test_capacity_event_tenant.py` no longer stubs the builder, and `test_capacity_events_gate.py` (unchanged) passes. This replaces the "NOT fixed here" defect of the fifth revision.

`wire_application_scaling`: a `kv_store` without a tenant is refused (`ValueError`), no `"harness"` default. Behaviour change, now declared: the scheduler receives the caller's `tenant_id` on non-governed hosts too (before, only on governed ones), so its events and its queued plans carry that tenant. With no tenant given, the scheduler's pre-existing `"harness"` enqueue fallback for non-governed hosts (`CapacityScheduler._resolve_enqueue_tenant_id`) is unchanged.

Business outcome webhook: the host-wide HMAC secret proves the body only. The tenant written to is now that of the verified harness principal (existing `HarnessAuthState`; no new secret or configuration): no verified principal answers 401, a body naming another tenant 400, both without a write. A host without harness identity state therefore refuses every call.

Quota: `tenant_fairness_quotas_enabled` is NOT claimed as closing NT-13. It reaches `ToolWiringContext.cost_quotas`, so `cost.check_quota` answers from it, but it has no fairness effect: one host tenant holds the whole pool and usage is never accumulated.

NT-13 stays CONDITIONAL, NOT PASSED: the delegated correlation value has no production caller (Q-WB-03 / KR-35, Operator) and the quota value has no fairness effect.

Run (sixth revision), at d30d10d4e: webhook, NT-13 and capacity files 113 passed; matrix registry, hook tenant, emitter gate, projection and depth-gate files 181 passed; identity authority gate files passed with the capacity directory before the commit. Replay-X: counter integrity 8 passed (alone); the other files 69 passed, 5 failed. The same 5 fail on `development` at 1e25408c2 (`section_40_12_checklist.py` and `uc11_compliance_golden.py` have no scoped rows there), so they are not scoped here. Tracked negatives were not re-run: nothing changed in this revision is among their subjects.

### Seventh revision (PR 1704, scope reduction)

This section supersedes every earlier statement about the business outcome webhook and the tenant quota wiring, including "Fifth" and "Sixth revision".

Removed from the change as outside the scope of this item: the business outcome webhook route and its host mounting, and the composition of `tenant_fairness_quotas_enabled` into the tool wiring. No host exposes a webhook endpoint and no quota wiring is added by this change. Both values are therefore open again and pinned as known gaps in `test_nt13_not_projected_values_have_a_consumer.py`, together with `delegated_invocation_correlation_durability`.

Also removed, after the independent review of 8ee76391e: the reclassification of restart/resume paths out of A_CANONICAL_RESUME described above (retry, read-only and `execution_continuation_read.py` files). It is not needed by this item and would narrow the resume and restart parity coverage without a test of its own. The trace-X classification and its directory-prefix test are as on `development`. Run after the removal: trace-X closed-world, directory-prefix and NT-07 files and the matrix registry, 77 passed.

The capacity event, `wire_application_scaling` and hook subject tenant repairs described above are unchanged.

NT-13 stays CONDITIONAL, NOT PASSED: three values have no production-called consumer (Q-WB-03 / KR-35, Operator).

Run (seventh revision), at 1de1ed3ac: matrix registry, capacity tenant and governance, hook guard, hook tenant, emitter discovery, NT-14 and webhook files 157 passed; NT-13 and two replay-X files 33 passed; tracked negatives 49 passed. An earlier tracked negatives run at 8b10e8631 had one failure, caused by `tests/unit/runtime/tools/test_tools_side_effect_safety.py::test_concurrent_governance_allow_executes_once`, which fails intermittently on development too (7 of 8 repeats pass there) and is not repaired here.

## Eighth revision (AFS-W3-23-P4, NT-13 decided by refusal)

Decision (Operator, 2026-12-13, Q-WB-03 / KR-35): refuse. The three Tier-3-only values that have no production consumer, `ReliabilityProfile.delegated_invocation_correlation_durability`, `CostProfile.tenant_fairness_quotas_enabled` and `AdaptiveProfile.business_outcome_webhook` (enabled), are refused on a fail-closed composition until a host composes the consumer. `assert_profile_values_have_a_consumer` (`intergrax/applications/_shared/unconsumed_profile_value_admission.py`) runs first in `wire_application_environment` and raises `UnconsumedProfileValueError`, which names every offending field. The neutral values (`DISABLED`, `False`, no webhook or a disabled one) stay valid; the laboratory posture (neither PRODUCT nor STRICT) is unchanged.

Shipped presets. The product preset (`build_product_defaults`) requested `REQUIRED` and `tenant_fairness_quotas_enabled=True`, and the harness production preset (LAB + STRICT, built on `GovernanceBundle.lab()`) requested `NON_DURABLE_TEST`. No production module calls `resolve_delegated_invocation_correlation_for_host` or `resolve_tenant_quota_wiring`, so the neutral values state the truth: the product preset now sets `tenant_fairness_quotas_enabled` to its default (`False`) and `delegated_invocation_correlation_durability` to `DISABLED`, and the harness production preset sets `DISABLED`. No shipped strict host loses an effect, because none had a consumer. `GovernanceBundle.lab()` is unchanged. The `applications/governed_contractor_application/package.json` scaffold snapshot still shows `tenant_fairness_quotas_enabled: true`; it is not read by a gate and is not edited here.

Matrix. NT-13 is ACTIVE with four mapped files (the three earlier ones and `test_nt13_unconsumed_profile_values_refused.py`); `test_pt_t01_matrix_registry.py` now expects 17 ACTIVE and 1 CONDITIONAL row. `known_red_register.v1.json` is not edited. The `_NO_PRODUCTION_CALLER` pins in `test_nt13_not_projected_values_have_a_consumer.py` stay: they still describe the product truth that justifies the refusal.

Correction after CI (ninth revision). The first admission refused every value other than `DISABLED`. That also refused `NON_DURABLE_TEST`, the value `lab_defaults()` carries, so every strict composition built from the lab profile (scenario runtime, harness application, strict host tests) raised the error: 34 tests in `test_diag_foundation_5_destructive_proof.py`, `test_scenario_runtime_*`, `test_security_plugin_adoption_wiring.py` and others. `NON_DURABLE_TEST` declares that no durability is claimed, so it asks for nothing and stays valid. Only `REQUIRED` is refused. The admission was narrowed to the claim it refuses, not special-cased per caller; a test pins that `NON_DURABLE_TEST` stays valid and that `REQUIRED` is refused.

## Tenth revision (AFS-W2-09-R2, campaign B re-run at 815e711ae)

Pinned SHA: `development` at `815e711aea7036ae20a4b8f3a034123c11c0c4a7` (PR 1727 merged). Nothing earlier in this record was taken as settled: every row was re-run and its mapping re-read. The only product file read for repair was `hook_runtime_guard.py`; no product file changed. Test-side changes: one added node for NT-10 and one added hook test (below).

### Run

Run 1 (`uv run --extra dev-ci --extra llm-langchain-ollama pytest <50 files and nodes> -o addopts=""`, one shell, no xdist): exit 0, 343 passed, 0 failed, 0 skipped, 0 deselected (junit). It holds every mapped file and node of the matrix, the NT-08 file, the matrix registry, the two emitter-gate files, the discovery file and the CI hook tenant file.

Run 2 (same extras): `test_pt_t01_tracked_negatives.py` and `test_hook_violation_event_tenant.py`: 55 passed, 1 failed. The failure was the new hook test, written with a wrong attribute (`event.kind`, the field is `event_kind`); fixed and re-run (3 passed, below). The tracked-negatives file (the PT-T01 gate that re-runs every mapped node in a subprocess and rejects skips, deselection, xfail and xpass): all passed, exit 0.

Run 3 (after the two test-side changes): hook tenant file, `test_pcm_side_effect_coordination.py::test_a9_tenant_isolation_same_key` and the matrix registry. See the result lines at the end of this section.

| NT | Decisive tests (pytest ids in the registry) | Result at 815e711ae | Passed nodes in run 1 |
|---|---|---|---|
| NT-01 | `test_fc1_host_task_routing_posture.py` | PASS | 4 |
| NT-02 | `test_fc1_harness_strict_persistence_wiring.py::test_tier2_build_context_takes_posture_from_the_host`, `::test_strict_tier2_context_without_host_admission_configuration_fails_closed` | PASS | 2 |
| NT-03 | `test_fc3_inbound_verifier_fail_closed.py` | PASS | 12 |
| NT-04a | `test_strict_production_serving_execution_tenant_authority.py` | PASS | 3 |
| NT-04b | `test_nt_ten_10_3_default_tenant_detector.py` | PASS | 4 |
| NT-05 | `test_fc1_harness_strict_persistence_wiring.py` (three named nodes) | PASS | 4 |
| NT-06 | `test_a4007_caller_import_refusal.py`, `test_a4007_migration_gate_allowlist.py` | PASS | 16 |
| NT-07 | `test_trace_x_p6_nt07_new_file_not_self_inventoried.py`, `test_trace_x_p6_closed_world_gates.py` | PASS | 19 |
| NT-08 | `test_wd_changed_since_default_deny.py` | PASS (CONDITIONAL, PT-WD owns) | 19 |
| NT-09 | `test_decision_finalization_persistence.py`, `test_wf_decision_finalization_strict.py` | PASS | 14 |
| NT-10 | `test_tools_side_effect_safety.py` and, added here, `test_pcm_side_effect_coordination.py::test_a9_tenant_isolation_same_key` | PASS | 37 + 1 |
| NT-11 | `test_legacy_runtime_document_tenant_scope.py`, `test_wf_campaign_b_tenant_bridge.py` | PASS | 9 |
| NT-12 | four named nodes in `test_wb_llm_resolver_delegation.py` and `test_wb_llm_resolver_canonical.py` | PASS | 4 |
| NT-13 | `test_wb_profile_projection.py`, `test_wb_profile_projection_registry.py`, `test_nt13_not_projected_values_have_a_consumer.py`, `test_nt13_unconsumed_profile_values_refused.py` | PASS (limited, see below) | 30 |
| NT-14 | `test_nt14_step_metadata_cannot_widen_rag_scope.py`, `test_rag_source_scope_seal.py` | PASS | 45 |
| NT-15 | `test_wf_experiment_store_tenant.py`, `test_harness_auth.py::test_sec_r1_idp_only_dependency_fail_closed`, two nodes of `test_wf_debug_tenant_authority.py` | PASS | 4 |
| NT-15e | `test_afs_w3_18_provider_invocation_tenant.py` | PASS | 16 |
| NT-16 | `test_xd06_provider_boundary.py::...another_tenant_scope` and the 10 EBH7 equivalent nodes | PASS | 11 |

The counts in the last column come from the junit of run 1 (a node counts once per registry row; two rows sharing one file count it for each). Result column rule: PASS only when every named node ran and passed with 0 skipped; this holds for all 18 rows (17 ACTIVE and the CONDITIONAL NT-08). The CI-run gate for the hook tenant (`test_hook_violation_event_tenant.py`) and the emitter gate files are in run 1 and passed.

### Mapping check (does the test assert the node's claim)

- NT-10 (finding X-TLX, tool ledger): finding. `test_tools_side_effect_safety.py` proves exactly-once, replay and uncertainty, but contains no test that two tenants using one idempotency key stay independent; its tenant ids are fixtures. The registry now also names `test_pcm_side_effect_coordination.py::test_a9_tenant_isolation_same_key` (two tenants claim the same key and each acquires fence 1); that node passes. Limit stated in the tenth revision, superseded by the eleventh: that node covers `InMemoryIdempotencyStore` only; the SQLite and Redis stores are covered by the added file described under "Eleventh revision". Running that file alone, three other tests in it (`test_a2`, `test_a3`, `test_a4`) fail with `active execution governance identity required`; they are not mapped, not changed here, and are reported as an unrelated pre-existing defect.
- NT-01 (A4-044), NT-03 (A4-026) and NT-08 (A6-007): the mapped tests assert the claims of those findings (host task routing posture and its production-state refusal; inbound verifier fail-closed; `changed_since` default-deny). None of them carries a tenant-isolation assertion. They pass as the finding-level proof the campaign row names; they are not evidence of tenant isolation, and this record does not claim more for them. NT-08 stays CONDITIONAL (PT-WD owns).
- The other rows were re-read against their claim and stand as described in the table above and in the earlier revisions (NT-02 and NT-05 strict refusals, NT-04b detector, NT-12, NT-14, NT-15, NT-15e, NT-16 as limited in the fourth revision).

### NT-13 (what is refused, what is only carried)

`unconsumed_profile_value_admission.py` refuses exactly three values on a fail-closed composition (`wiring_fails_closed`: PRODUCT profile or STRICT mode), each with `UnconsumedProfileValueError` naming the field: `ReliabilityProfile.delegated_invocation_correlation_durability` when it is `REQUIRED` (`NON_DURABLE_TEST` and `DISABLED` ask for nothing and stay valid), `CostProfile.tenant_fairness_quotas_enabled` when `True`, and `AdaptiveProfile.business_outcome_webhook` when present and enabled. For these three the claim is: refused, not supported. In the laboratory posture they are still accepted and still have no production consumer. For every other Tier-3-only value the campaign claim is the earlier one: a named module reads it (AST `Load`) and a production module imports it, with behavioural evidence only for the values listed in "NT-13 enforcement evidence"; the projection tests (30 nodes) passed. The claim is no stronger than that: it does not show that every read value changes behaviour at a running host.

### Hook events (platform.hook.*)

`_emit_hook_violation` passes `tenant_id=ctx.subject.tenant_id`. Proven by test in a tenant-bound run: `test_hook_violation_in_a_tenant_bound_run_carries_the_runtime_state_tenant` (added here) builds the subject with the product builder `subject_from_runtime_state` from a runtime state holding `tenant_id="tenant-a"`, fires a blocking hook, and asserts the single stored event kind `platform.hook.hook_blocked` carries `tenant-a`, tenant `""` returns nothing and `tenant-b` returns nothing. The earlier tests cover the explicit subject (`tenant-a` stored, `""` and another tenant empty) and the tenantless contract: a context without a subject tenant yields a tenantless event. Product call sites that build the hook subject (`tool_hooks.py`, `llm_hooks.py`, `context_manager.py`, `uaep_executor.py`, `nexus_lifecycle_hooks.py`, `middleware_context_builders.py`) were read: each takes the tenant from the task, request or runtime state; `llm_hooks.py` leaves it `None` when the caller gives none. Nothing in this revision shows a `platform.hook.*` event persisted under `""` for a tenant-bound run.

### Negative test (mutation, reverted)

Mutation: delete the line `tenant_id=ctx.subject.tenant_id,` from `intergrax/runtime/middleware/hook_runtime_guard.py` (local only, restored afterwards; the file has no diff in this PR).

- Gate script `python -m scripts.maintenance.check_runtime_event_tenant_propagation`: exit 1, `intergrax/runtime/middleware/hook_runtime_guard.py:105: call to build_platform_signal_event() does not pass tenant_id= (lost through a factory)`.
- `test_hook_violation_event_tenant.py`: 2 failed (`test_hook_violation_event_is_stored_under_the_hook_context_tenant`, and the new tenant-bound test: `assert [] == ['platform.hook.hook_blocked']`, the row is no longer found under `tenant-a`), 1 passed (the tenantless case, which is correct).
- `test_check_runtime_event_tenant_propagation.py` and `test_t01_runtime_event_tenant_propagation_emitters.py`: 2 failed (`test_configured_emitter_paths_exist_and_main_exits_zero`, `test_live_emitters_pass_the_gate`), 16 passed. The seeded negative `test_nt_t01_a4_006_seeded_emitter_without_tenant_is_reported` stays green by design: it proves the gate reports a seeded emitter without a tenant; the live-tree tests are the ones that turn red when product propagation is removed.

### Result

Acceptance: NT-01..NT-16 PASS (rows NT-01, 02, 03, 04a, 04b, 05..07, 09..14, 15, 15e, 16 and the CONDITIONAL NT-08), and the emitter negative test fails (the live gate) when propagation is missing. No row is left not PASS and no product defect was found, so no product repair was made. Limits stated above stand (NT-01, NT-03, NT-08 carry no tenant assertion; NT-10 tenant independence shown for the in-memory store; NT-13 limited to refused-not-supported for three values).

## Eleventh revision (AFS-W2-09-R2, after the review of PR 1813)

The 815e711ae run above is history. This revision adds durable-store proof for NT-10 and re-runs the whole campaign set on the merged tree.

### NT-10 on the durable stores (product defect found and fixed)

New file `tests/unit/runtime/tools/test_nt10_idempotency_store_tenant_isolation.py` (mapped to NT-10), 7 tests:
- SQLite, real temporary file, reopened: two tenants claim one key; tenant A completes; tenant B stays `STARTED`, cannot read A's result, a third tenant sees nothing; B completes with another result; after reopening each tenant replays its own result (1 and 2) and the third tenant still sees nothing. Passed against the unchanged store (the primary key is `(tenant_id, key)`, every statement filters on both).
- Redis, no live service (recording fake client): the ledger key for two pairs must differ, and both claims must be acquired, for pairs whose tenant id or key contains the separator. Further tests pin that tenant `a` with key `x:run:1:exec:2` still yields `idempotency:a:x:run:1:exec:2`, and that tenants `a:b` and `a%3Ab` (and `a%` and `a%25`) do not collide.

RED before the fix: 3 of the 5 collision pairs failed: tenant `a:b` with key `c` and tenant `a` with key `b:c` both built `idempotency:a:b:c` (likewise `t`/`:x` against `t:`/`x`). Product defect at `intergrax/distributed/providers/redis_idempotency_store.py:323-324` (`_ledger_key`, `f"idempotency:{tenant_id}:{key}"`): a tenant could claim, complete or replay another tenant's ledger record if tenant id or key contained `:`. It is confined to the store. Fix (narrowed after review): only the tenant part is escaped (`%` as `%25`, then `:` as `%3A`); the key part stays verbatim. The first `:` after the prefix then always ends the tenant part, so the mapping is injective, and every record whose tenant id has no `:` or `%` keeps its historical Redis key, whatever the idempotency key contains (keys such as `...:run:...:exec:...`, built for example at `governed_execution_governance_evidence.py:262`, are unchanged). An earlier version also escaped the key part; that would have moved the key of every such record and is withdrawn. GREEN after: the 7 tests pass. The file also had six ruff findings (an unused import and `Optional` annotations) that the pre-commit gate required to fix; they were fixed mechanically with no behaviour change. `intergrax/distributed/providers/redis_idempotency_store.py` is registered in `KNOWN_PENDING_RP4_UNROWED_PATHS` (the only freshness entry added). Limit: a real Redis was not run (the existing integration test needs a live service); the proof is the key construction plus a fake client.

### Merged tree run

Merged `origin/development` at `65338a36bdff5943dd4535dfab10ea2a8efa6eb0` (contains PRs 1808, 1809, 1811) into the branch by a plain merge (merge commit `2bdbdf603`). Run, one shell, `--extra dev-ci --extra llm-langchain-ollama`, 55 files and nodes (campaign set, matrix registry, tracked negatives, emitter files, hook tenant file, replay-X freshness, compat-X persisted gates): 443 passed, 6 failed, 0 skipped, 0 deselected.

| NT | Result at the merged tree | Nodes run / failed |
|---|---|---|
| NT-01 | PASS | 4 / 0 |
| NT-02 | PASS | 2 / 0 |
| NT-03 | PASS | 12 / 0 |
| NT-04a | PASS | 3 / 0 |
| NT-04b | PASS | 4 / 0 |
| NT-05 | PASS | 4 / 0 |
| NT-06 | PASS | 16 / 0 |
| NT-07 | PASS | 19 / 0 |
| NT-08 | PASS (CONDITIONAL, PT-WD owns) | 19 / 0 |
| NT-09 | NOT PASS | 14 / 1 |
| NT-10 | PASS (in-memory, SQLite, Redis key construction) | 45 / 0 |
| NT-11 | PASS | 9 / 0 |
| NT-12 | PASS | 4 / 0 |
| NT-13 | PASS (limited as in the tenth revision) | 30 / 0 |
| NT-14 | PASS | 45 / 0 |
| NT-15 | PASS | 4 / 0 |
| NT-15e | PASS | 16 / 0 |
| NT-16 | PASS | 11 / 0 |

NT-09 NOT PASS: `test_wf_decision_finalization_strict.py::test_strict_harness_binds_sqlite_store_next_to_checkpoints` fails with `AttributeError: 'RuntimeEventGovernanceEvidencePersistence' object has no attribute 'list_positioned_for_run'`, raised in `intergrax/runtime/security/security_audit_trail.py:394` (`_iter_stream`) through `ValidatingEvidencePersistencePort.list_positioned_for_run`: the audit trail is handed the governance-evidence persistence object where a positioned-read event store is required. The same test fails identically on a clean worktree of `development` at 65338a36b (checked in a separate worktree), so the merged PRs, not this change, introduced it. It is in strict harness audit-trail wiring, not tenant propagation and not the idempotency store, so it is not repaired here. The tracked-negatives gate row for that file fails with it. No claim of NT-09 PASS is made until that wiring is repaired.

The five other failures are the same on clean `development` at 65338a36b: `test_roadmap_replay_x_row_head_freshness.py::test_real_ledger_matches_the_exact_known_set` (stale row heads for ten runtime files and unrowed paths of other items; only the one entry for the file changed here was added) and three compat-X persisted gates (`test_cx_r2_p0_closed_world_inventory_gate`, `..._mechanical_discovery_closed_world_counts`, `..._adversarial_l_redis_classified_passes`: 12 `sqlite_trusted_experience_store.py` items of another change). The compat-X gates also fail on `development` without the Redis key change, so it is not their cause.

### Emitter mutation on the merged tree

Same mutation (delete `tenant_id=ctx.subject.tenant_id,` in `hook_runtime_guard.py`, restored afterwards): the gate script reports `hook_runtime_guard.py:105: call to build_platform_signal_event() does not pass tenant_id= (lost through a factory)`; 4 failed (the two hook tenant tests, `test_configured_emitter_paths_exist_and_main_exits_zero`, `test_live_emitters_pass_the_gate`), 17 passed.

### Result

NT-01..NT-08 and NT-10..NT-16 (incl. NT-04a/b, NT-15e) PASS; NT-09 NOT PASS at the merged tree for the reason above. Acceptance NT-01..NT-16 PASS is therefore not met at 65338a36b.

### Redis key fix: tenants containing ":" or "%" (limit)

Tenant id validation does not exclude them. `canonical_runtime_request_tenant_id` (`intergrax/runtime/execution/agent_runtime_io.py:157-161`) only requires a non-empty stripped string, and `InvocationClaim.tenant_id` is a plain `str` (`intergrax/contracts/idempotency_store.py:81`); no character set is checked on the path I read. Such tenants can therefore exist. For them the Redis ledger key changes with the fix, so records written before the upgrade under the old key of a tenant containing `:` or `%` are not found afterwards (a COMPLETED or in-progress record would not be replayed or blocked). They are not addressable after the upgrade; this is a stated limit, and no migration of those keys is part of this change. Tenants without `:` and `%` are unaffected.

NT-09 stays NOT PASS: its failure is the `list_positioned_for_run` defect that work item AFS-W2-08-P51 is fixing; the final re-run follows that merge.

### Related-file run after merging development 9a31a80bf (PR 1818)

NT-10 file, `test_idempotency_ledger_schema_gate_compat_x_r2_r1_r1.py`, `test_persistence_topology_integrity.py`, `test_reliability_wiring_provider_boundary.py` and `test_pcm_side_effect_coordination.py`, run once with `-rs`: 64 passed, 5 failed, 4 skipped. The two failures in `test_reliability_wiring_provider_boundary.py` and `test_a2`, `test_a3`, `test_a4` in `test_pcm_side_effect_coordination.py` fail identically on clean development 9a31a80bf (checked by the orchestrator: 5 failed, 18 passed). The 4 skipped tests are the two parametrized cases at `test_idempotency_ledger_schema_gate_compat_x_r2_r1_r1.py:259` and the two at `:274`, skipped with "Redis not available on localhost:6379" (they need a live Redis; none was run). `test_real_ledger_matches_the_exact_known_set` stays red for paths of other items (`search_controller.py`, `root_execution_port.py`, `experiment_budget.py`); the path of this change, `redis_idempotency_store.py`, is not among the differences.

## Twelfth revision (AFS-W2-09-R3, final run at 14a555a3c)

One SHA for every row: `14a555a3cfab001d973f7a7a90651905996a31ff` (development; contains AFS-W2-08-P51 = PR 1823 = 14a555a3c and AFS-W3-22-P4 = PR 1843 = 6d703484a). Earlier revisions and their runs stay above as history. Each row is the registry's mapped nodes (`tests/unit/campaign_b/_pt_t01_matrix.py`), run once in the foreground with `uv run --extra dev-ci --extra llm-langchain-ollama pytest <mapped files and nodes> -p no:cacheprovider -q -rs -o addopts=""`; `-rs` printed no skip for any row. Registry mapping unchanged in this revision.

| NT | Disposition | Exit | Counts (mapped nodes) | Result |
|---|---|---|---|---|
| NT-01 | ACTIVE | 0 | 4 passed, 0 skipped | PASS |
| NT-02 | ACTIVE | 0 | 2 passed, 0 skipped | PASS |
| NT-03 | ACTIVE | 0 | 12 passed, 0 skipped | PASS |
| NT-04a | ACTIVE | 0 | 3 passed, 0 skipped | PASS |
| NT-04b | ACTIVE | 0 | 4 passed, 0 skipped | PASS |
| NT-05 | ACTIVE | 0 | 4 passed, 0 skipped | PASS |
| NT-06 | ACTIVE | 0 | 16 passed, 0 skipped | PASS |
| NT-07 | ACTIVE | 0 | 19 passed, 0 skipped | PASS |
| NT-08 | CONDITIONAL (PT-WD owns) | 0 | 19 passed, 0 skipped | PASS (mapped test) |
| NT-09 | ACTIVE | 0 | 14 passed, 0 skipped | PASS (re-measured after P51, see below) |
| NT-10 | ACTIVE | 0 | 47 passed, 0 skipped | PASS |
| NT-11 | ACTIVE | 0 | 9 passed, 0 skipped | PASS |
| NT-12 | ACTIVE | 0 | 4 passed, 0 skipped | PASS |
| NT-13 | ACTIVE | 0 | 30 passed, 0 skipped | PASS (the unsupported values are refused, see below) |
| NT-14 | ACTIVE | 0 | 45 passed, 0 skipped | PASS |
| NT-15 | ACTIVE | 0 | 4 passed, 0 skipped | PASS |
| NT-15e | ACTIVE | 0 | 16 passed, 0 skipped | PASS |
| NT-16 | ACTIVE | 0 | 11 passed, 0 skipped | PASS |

Adjacent runs at the same SHA: emitter files (`test_check_runtime_event_tenant_propagation.py`, `test_runtime_event_tenant_propagation_discovery.py`, `test_t01_runtime_event_tenant_propagation_emitters.py`, `test_hook_violation_event_tenant.py`) exit 0, 32 passed; `test_pt_t01_matrix_registry.py` exit 0, 61 passed; the seven non-parametrized tests of `test_pt_t01_tracked_negatives.py` exit 0, 7 passed. The parametrized `test_pt_t01_tracked_negative_probe_passes` (it re-runs every mapped node in a subprocess, about 22 minutes, over the 9 minute foreground limit) was NOT run as such; the same nodes were run directly above with `-rs` and no skip, which is the same assertion (exit 0, no skip) but not the file's own run.

### NT-09 after P51

The earlier NOT PASS (`'RuntimeEventGovernanceEvidencePersistence' object has no attribute 'list_positioned_for_run'` at `intergrax/runtime/security/security_audit_trail.py:394`) is gone at this SHA: `test_decision_finalization_persistence.py` and `test_wf_decision_finalization_strict.py` run 14 passed, exit 0. The defect was fixed by AFS-W2-08-P51 (PR 1823), not in this item.

### NT-13 against the decision in force

Decision: Q-WB-03 / KR-35, Operator 2026-12-13: the three values without a production consumer (`ReliabilityProfile.delegated_invocation_correlation_durability` = REQUIRED, `CostProfile.tenant_fairness_quotas_enabled` = True, `AdaptiveProfile.business_outcome_webhook` enabled) are refused on a fail-closed composition with `UnconsumedProfileValueError`; claim is "refused, not supported". Measured: the mapped `test_nt13_unconsumed_profile_values_refused.py` (inside the 30 passed) asserts the refusal. The strict refusal is also measured by the nt13a probe (PR 1843 = 6d703484a), `test_nt13a_profile_projection_no_silent_drop` in `scripts/qualification/campaign_b_w2_alpha/probes/pp_ten.py`: run from a `_wt` worktree at 14a555a3c, the whole pack gives 14 passed, 0 skipped (the pack skips by design when the checkout path has no `/_wt/` part, so in `.claude/worktrees` its three NT-13 probes skip as INCONCLUSIVE; that run is not counted). No mapped NT-13 test expects the old behaviour; the mapping needed no correction and no coverage was dropped.

### Emitter negative test (mutation, reverted)

Deleting `tenant_id=ctx.subject.tenant_id,` in `_emit_hook_violation` (`intergrax/runtime/middleware/hook_runtime_guard.py`) at 14a555a3c: `python -m scripts.maintenance.check_runtime_event_tenant_propagation` exits 1 with `hook_runtime_guard.py:105: call to build_platform_signal_event() does not pass tenant_id= (lost through a factory)`. Four tests turn red (`test_hook_violation_event_is_stored_under_the_hook_context_tenant`, `test_hook_violation_in_a_tenant_bound_run_carries_the_runtime_state_tenant`, `test_configured_emitter_paths_exist_and_main_exits_zero`, `test_live_emitters_pass_the_gate`; 4 failed, 17 passed). The line was restored byte for byte; the file has no diff. Without the mutation the gate prints `OK`, exit 0.

### Result

All 18 rows (17 ACTIVE and the CONDITIONAL NT-08, covering NT-01..NT-16) PASS at 14a555a3c, none skipped, none red. Known-red tests outside the matrix (replay-X freshness, compat-X persisted gates, pcm a2-a4) were not part of this run and are not claimed.
