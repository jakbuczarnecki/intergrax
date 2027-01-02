# EC publication classification

Draft publication package for item ECS-X-PUBPKG. Nothing here is approved, activated or wired to the guard. Reviewers named below are AI sessions, not persons. Inventory revision: `d008cb682d2f687dfb735671490953e5cacef6b5` (not the final candidate: the inventory and all blob hashes must be regenerated there, after the fix packages ECS-S5-42-FIXW and ECS-S5-42-FIXX merge); baseline `G2` = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`.

## Method

- `HELD_PATH_INVENTORY.json` is built by `build_held_path_inventory.py` (`--head d008cb682d2f687dfb735671490953e5cacef6b5`, `--check` reproduces it). Held paths come from `scripts/governance/held_paths.is_held`, the baseline from `held_path_freeze.v1.json`.
- Separation from `development`: at `development` = `fb1c4a0d09b9fb1df0ab5ce72383dc5e877b3503` the diff `G2..development` over held paths is empty, so all 181 held differences are EC's. Dependency bumps that reached `development` after `G2` were reverted there (`0dfea6397a`), net zero. Merge base with the inventoried head: `5044a6c8357cd506480b07e4c32b59802b393c61`.
- Each product diff `G2..head` was read before classification; class and reason are hand-written in `CLASSIFICATION_INPUT.json`. One group has one class. Ambiguous cases are C.
- The frozen tree `intergrax/runtime/execution` does **not** differ (`git diff --stat 4d605cc0ce d008cb682d -- intergrax/runtime/execution` is empty). `intergrax/runtime/nexus/execution/graph_executor.py` is a different tree and differs.
- No file mode changes and no deletions. 18 added (all `100644`), 163 modified.
- No frozen gate file named by the guard matrix differs from `G2`.

## Counts

181 held paths. By class: A 33, B 5, C 143.

| Group | Class | Paths | Exception record draft |
| --- | --- | --- | --- |
| IDENTITY | C | 12 | HPX-0004 |
| TOOL_AUTHORIZATION | C | 16 | HPX-0013 |
| TOOL_EFFECT | C | 1 | HPX-0014 |
| GOVERNANCE_BOUNDARY | C | 8 | HPX-0002 |
| LONG_RUNNING | C | 14 | HPX-0007 |
| MESSAGING | C | 27 | HPX-0008 |
| SKILL_REGISTRY | C | 1 | HPX-0011 |
| LKW_HOST | C | 48 | HPX-0006 |
| LEGAL_HOST | C | 9 | HPX-0005 |
| PERSISTENCE_PROVIDERS | C | 7 | HPX-0010 |
| HARDENING | B | 5 | HPX-0003 |
| PACKAGING | A | 22 | HPX-0009 |
| TOOLING | A | 11 | HPX-0012 |

Notes of ECS-S5-42-REG11 (2027-01-02). The inventory and hashes were not regenerated; they are regenerated at the final candidate.

- The draft records are numbered HPX-0002 to HPX-0014: HPX-0001 is taken on `development` by Adaptive Harness.
- HPX-0001 lists `intergrax/runtime/nexus/tools/invoker.py`, the one path of TOOL_EFFECT, with another blob. The campaign's record is appended after it and its review covers the combined file.
- The dashboard tenant guard (two `intergrax/applications/_shared/product_observability_dashboard_*.py` paths) is assigned to GOVERNANCE_BOUNDARY; it enters the list at the regeneration.
- `applications/local_workspace_application/file_watcher/runtime.py` changed after the inventory; classify it at the regeneration (LKW_HOST is the area it belongs to).
- `intergrax/runtime/task/host_tenant_gate.py` is in HARDENING (class B, additive). Since FIXAC a fail-closed host with a blank tenant refuses every task, which is not additive; classify it again at the regeneration.

## Frozen gate families (guard matrix numbers)

Family 3 also names `tests/unit/contracts/test_decision_contract_architecture_gates.py`, which does not exist in this tree; only the file below can be run. The Class B and C groups need their families, ruff, format and pyright at the publication revision. **No family was run for this package.**

| No. | Family | Test files |
| --- | --- | --- |
| 1 | Execution ownership | `tests/unit/runtime/architecture/test_ee_a1_execution_engine_ownership_certification_gate.py` |
| 2 | Canonical path, zero bypass | `tests/unit/runtime/architecture/test_platform_execution_unification_u5_final_zero_bypass.py` |
| 3 | Governance authorization boundary | `tests/unit/runtime/architecture/test_npsc42_h1_governance_boundary_freeze.py` |
| 4 | Retry ownership | `tests/unit/runtime/architecture/test_npsc5e_r1_execution_retry_attempt_semantics.py`<br>`tests/unit/runtime/architecture/test_npsc5e_r1_final_retry_attempt_qualification.py` |
| 5 | Recovery ownership | `tests/unit/runtime/architecture/test_npsc5e_final_recovery_plane_qualification_and_freeze.py`<br>`tests/unit/runtime/architecture/test_w3_c4_decision_durable_recovery_canonical_wiring.py` |
| 6 | Persistence abstraction | `tests/unit/runtime/architecture/test_npsc5f_r1_durable_evidence_persistence_boundary_resignoff.py`<br>`tests/unit/runtime/architecture/test_ee_b1_1_persistence_failure_contract.py` |
| 7 | Evidence is not control | `tests/unit/runtime/architecture/test_npsc5f_p0_execution_evidence_architecture_reconciliation.py`<br>`tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py` |
| 8 | Identity authority | `tests/unit/runtime/architecture/test_execution_identity_single_authority_gate.py`<br>`tests/unit/runtime/architecture/test_ee_a2_identity_authority_certification.py` |
| 10 | Reliability contracts | `tests/unit/runtime/architecture/test_ee_b1_1_failure_semantics_certification.py`<br>`tests/unit/runtime/architecture/test_ee_b1_1_shutdown_contract.py` |
| 11 | Plugin boundaries | `tests/unit/runtime/architecture/test_ds_plugin_architecture_gates.py`<br>`tests/unit/runtime/architecture/test_hardening_5_plugin_architecture_gate.py`<br>`tests/unit/runtime/architecture/test_plugin_ep_scanner_consolidation_gate.py` |
| 12 | Provider neutrality | `tests/unit/runtime/execution/test_inference_profile_resolution.py` |
| 13 | Composition-root ownership | `tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py`<br>`tests/unit/applications/architecture/test_binding_contract_identity_authority.py` |
| 14 | Nexus ownership | `tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py`<br>`tests/unit/runtime/architecture/test_npsc4_agent_runtime_governance_gate.py` |

## Independent audits

Three audits by AI sessions, not external audits, read the code at an earlier head of this line: `INDEPENDENT_AUDIT_A.md` (messaging, persistence providers, long-running), `INDEPENDENT_AUDIT_B.md` (LKW host) and `INDEPENDENT_AUDIT_C.md` (the remaining groups). None reports a HIGH finding; each reports lower findings. They read code and ran no gate. Their migration texts are collected and corrected in `MIGRATION_AND_ROLLBACK.md`.

The invariants and statements they asked for are in the reopen drafts. Where a group's text below says that no independent check was found, these audits are a later reading of that group; they are not a recertification.

## Groups

### IDENTITY - Class C (12 paths)

- **Changed:** The run request, tool execution request, tool wiring context and declarative run binding carry the canonical request identity from the runtime request to the tool call; a tenant or user conflict is refused.
- **Why C:** Public contracts change (`AgentRunRequest`, `ToolExecutionRequest`, `ToolWiringContext`, the `bind_run` protocol signature) and identity propagation changes.
- **Frozen surfaces:** Identity authority; `ExecutionRequest` boundary; Decision and governance authorization (identity input).
- **Gate families:** 8, 1, 2, 3.
- **Existing evidence:** `ECS-S2-01/REPIN_*.md`, `ECS-S2-01/INDEPENDENT_SHIM_CHECK_RUN_TENANT.md`.
- **Independent check:** AI sessions. `ECS-S5-42/INDEPENDENT_CHECK_REC.md`: NOT ACCEPTED at `0c66c7aa1d..4facb14c9a`, delta `4facb14c9a..a9978a2943` ACCEPTED with LOW findings. `ECS-S5-42/INDEPENDENT_CHECK_SCH2.md`: CONFIRMED WITH FINDINGS at `807539b774`.
- **Missing:** Independent check of the contract files `agent_run.py`, `request_identity_spine.py`, `declarative_run_binding.py`, `acp_run.py` and the three agent shim files was not found in the searched check ranges. No version marker for the evolved contracts.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py`
- `tests/unit/applications/test_serving_defaults_tenant_fail_closed.py`
- `tests/unit/runtime/nexus/tools/test_run_identity_invocation.py`
- `tests/unit/tools/core/test_run_tenant_bound_tools.py`
- `tests/unit/tools/providers/cost/test_cost_tools.py`
- `tests/unit/tools/providers/hitl/test_hitl_tools.py`
- `tests/unit/tools/providers/records/test_records_tenant_scope.py`
- `tests/unit/tools/providers/records/test_records_tools.py`
- `tests/unit/tools/providers/test_t10_catalog_tools.py`
- `tests/unit/tools/providers/test_tool_tenant_binding.py`

</details>

### TOOL_AUTHORIZATION - Class C (16 paths)

- **Changed:** Cost, approval (HITL), memory, platform and record tools act only for the run tenant and, where needed, a trusted identity; calls accepted before are refused, and the unscoped record partition is gone. Quotas gain a scope kind.
- **Why C:** Authorization behaviour changes: a previous ALLOW becomes a refusal, one change is breaking, and two public models gain fields.
- **Frozen surfaces:** Governance boundary; identity authority; tool contracts.
- **Gate families:** 3, 8.
- **Existing evidence:** `ECS-S5-42/TOOL_TENANT_ARGUMENT_INVENTORY.md`, application and unit tests listed below.
- **Independent check:** AI sessions. FIXB check: CONFIRMED WITH FINDINGS (`093f072550..4ce53fc64b`, checked at `0af3d3b426`). FIXC check: CONFIRMED WITH FINDINGS (`b8ef162ed2..424737da29`, checked at `f0c15b6a1f`). REC delta: ACCEPTED (`a9978a2943`).
- **Missing:** `platform/service.py` and `records/handlers.py` changed after every checked revision. No migration statement for data in the unscoped record partition.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py`
- `applications/legal_application/tests/serving/test_legal_serving_identity.py`
- `applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py`
- `tests/unit/applications/test_ecs_s5_42_sch2_scheduler_host_tenant.py`
- `tests/unit/applications/test_harness_host_scheduler_tenant.py`
- `tests/unit/applications/test_serving_defaults_tenant_fail_closed.py`
- `tests/unit/runtime/execution/lineage/test_host_task_resume_lineage_identity.py`
- `tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py`
- `tests/unit/runtime/nexus/tools/test_run_identity_invocation.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py`
- `tests/unit/skills/test_platform_secret_skill_versions.py`
- `tests/unit/skills/test_skill_bundle_removal_refused.py`
- `tests/unit/tools/core/test_run_tenant_bound_tools.py`
- `tests/unit/tools/providers/cost/test_cost_tools.py`
- `tests/unit/tools/providers/hitl/test_hitl_tools.py`
- `tests/unit/tools/providers/records/test_records_tenant_scope.py`
- `tests/unit/tools/providers/records/test_records_tools.py`
- `tests/unit/tools/providers/test_cost_quota_scope_kind.py`
- `tests/unit/tools/providers/test_t10_catalog_tools.py`
- `tests/unit/tools/providers/test_tool_tenant_binding.py`

</details>

### TOOL_EFFECT - Class C (1 paths)

- **Changed:** The tool invoker releases an idempotency claim when nothing was submitted and reports effect certainty from an admission boundary; a redrive is treated as possibly effective; a retired claim is not swapped.
- **Why C:** Execution, retry and recovery ownership and effect certainty.
- **Frozen surfaces:** Retry ownership; recovery ownership; execution lifecycle; reliability contracts.
- **Gate families:** 4, 5, 10.
- **Existing evidence:** `ECS-S5-42/TOOL_SELECTOR_RULING.md` and the TSF, TSG, TSH series; tests listed below.
- **Independent check:** AI sessions. `ECS-S5-42/INDEPENDENT_DELTA_D01_TSG.md` (joined head `0cc58f6d1c`): TSD-4 partly closed. `ECS-S5-42/INDEPENDENT_DELTA_TSH.md` (`a19fbfdce3`): D1, D2, TSD-4 VERIFIED. The invoker blob is identical to one checked revision.
- **Missing:** Frozen retry and recovery gate runs at the publication revision. The invoker reads `canonical_identity` with `getattr`; the audit should confirm this is not the dispatch the policy forbids.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/legal_application/tests/serving/test_legal_serving_identity.py`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py`
- `tests/unit/applications/test_application_security_wiring.py`
- `tests/unit/applications/test_ecs_s5_42_sch2_scheduler_host_tenant.py`
- `tests/unit/applications/test_harness_host_scheduler_tenant.py`
- `tests/unit/applications/test_serving_defaults_tenant_fail_closed.py`
- `tests/unit/debug/test_g6_api.py`
- `tests/unit/runtime/execution/lineage/test_host_task_resume_lineage_identity.py`
- `tests/unit/runtime/long_running/test_partial_results.py`
- `tests/unit/runtime/long_running/test_scheduler_host_tenant.py`
- `tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py`
- `tests/unit/runtime/nexus/tools/test_ecs_s5_42_p37_tool_claim_renewal.py`
- `tests/unit/runtime/nexus/tools/test_ecs_s5_42_redrive_host_tenant.py`
- `tests/unit/runtime/nexus/tools/test_ecs_s5_42_tsf_effect_certainty.py`
- `tests/unit/runtime/nexus/tools/test_ecs_s5_42_tsg_claim_release.py`
- `tests/unit/runtime/nexus/tools/test_ecs_s5_42_tsh_redrive_and_overload.py`
- `tests/unit/runtime/nexus/tools/test_run_identity_invocation.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_dependency_admission.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py`
- `tests/unit/runtime/tools/test_tools_side_effect_safety.py`
- `tests/unit/scripts/proof/test_dg001b_r5_bootstrap_failure_qualification.py`
- `tests/unit/scripts/proof/test_dg001d_r4_supervisor_failure_qualification.py`
- `tests/unit/skills/test_platform_secret_skill_versions.py`
- `tests/unit/skills/test_skill_bundle_removal_refused.py`
- `tests/unit/tools/core/test_run_tenant_bound_tools.py`
- `tests/unit/tools/providers/cost/test_cost_tools.py`
- `tests/unit/tools/providers/hitl/test_hitl_tools.py`
- `tests/unit/tools/providers/test_cost_quota_scope_kind.py`

</details>

### GOVERNANCE_BOUNDARY - Class C (8 paths)

- **Changed:** Blocking context hooks now stop graph execution; a tenant request on a tenant-less resource is denied unless marked global; the production UAEP executor refuses to build without context engine and model adapter; the in-memory audit sink is bounded and drops the oldest entries.
- **Why C:** `DENY` semantics and the authorization boundary change. The audit bound is ambiguous (evidence retention), so C.
- **Frozen surfaces:** Governance boundary; Nexus ownership; evidence.
- **Gate families:** 3, 14, 7.
- **Existing evidence:** `ECS-S5-42/FINAL_DELIVERED_FIXES_VERDICT.md` (V4-R3 run-time guard), tests listed below.
- **Independent check:** AI sessions. D01 delta check (`0cc58f6d1c`) for `uaep_executor.py` only. Final delivered fixes verdict at `a506e17367` covers the run-time guard and reports the build-time refusal as not delivered at that revision.
- **Missing:** No independent check found for `tenant_scope.py`, `defense_plugin.py`, `application_security_wiring.py`, `middleware_hook_semantics.py`, `context_manager.py`, `graph_executor.py`, `audit.py`.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `tests/unit/agents/test_agent_engine_routing_policy.py`
- `tests/unit/agents/test_uaep_executor_context_assembly_posture.py`
- `tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py`
- `tests/unit/applications/test_application_security_wiring.py`
- `tests/unit/debug/test_g6_api.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_search_controller_wiring.py`
- `tests/unit/runtime/agent_governance/test_governance_audit_sink_capacity.py`
- `tests/unit/runtime/execution/test_graph_executor_context_block.py`
- `tests/unit/runtime/long_running/test_partial_results.py`
- `tests/unit/runtime/nexus/context/test_context_manager_hook_block.py`
- `tests/unit/runtime/nexus/test_ecs_s5_27_n2_posture_rows.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py`
- `tests/unit/runtime/resilience/test_dependency_attempt_boundary_acquire_registry.py`
- `tests/unit/runtime/security/test_tenant_scope.py`
- `tests/unit/runtime/security/test_tenant_scope_producers.py`
- `tests/unit/runtime/security/test_tenant_scope_resource_rule.py`
- `tests/unit/scripts/proof/test_dg001b_r5_bootstrap_failure_qualification.py`
- `tests/unit/scripts/proof/test_dg001d_r4_supervisor_failure_qualification.py`

</details>

### LONG_RUNNING - Class C (14 paths)

- **Changed:** Checkpoint, schedule and uncertain-reconciliation contracts take a tenant; stores filter by it; scheduler and recurrence refuse foreign-tenant rows; PostgreSQL creates its schema before use, also for the decision checkpoint store (`postgresql_opens.py`, moved here from PERSISTENCE_PROVIDERS); the mounted debug surface returns 409 for three checkpoint errors and reports an unreadable task snapshot (`debug/` and `checkpoint_resume_validation.py`, moved here from HARDENING).
- **Why C:** Persistence contracts and recovery ownership change. The debug surface changes external behaviour (see HARDENING).
- **Frozen surfaces:** Persistence contract semantics; recovery ownership; composition roots.
- **Gate families:** 6, 5, 13, 10.
- **Existing evidence:** `ECS-S5-42/PG_CHECKPOINT_SCHEMA_RECORD.md`, tests listed below.
- **Independent check:** AI sessions. SCH check: NOT CONFIRMED for the full intent at `4f4247d8df`. SCH2 check: CONFIRMED WITH FINDINGS at `807539b774`. FIXB check at `0af3d3b426`.
- **Missing:** `harness_host_auxiliary_wiring.py`, `postgresql_task_checkpoint_store.py`, `scheduler.py`, `uncertain_reconciler.py` changed after every checked revision. The handling of existing rows in the PostgreSQL `public` schema must be checked after ECS-S5-42-FIXW merges.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/legal_application/tests/serving/test_legal_serving_identity.py`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py`
- `tests/unit/applications/test_ecs_s5_42_sch2_scheduler_host_tenant.py`
- `tests/unit/applications/test_harness_host_scheduler_tenant.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_session.py`
- `tests/unit/runtime/execution/lineage/test_host_task_resume_lineage_identity.py`
- `tests/unit/runtime/long_running/test_postgresql_checkpoint_schema.py`
- `tests/unit/runtime/long_running/test_scheduler_host_tenant.py`
- `tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py`
- `tests/unit/runtime/nexus/tools/test_ecs_s5_42_redrive_host_tenant.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py`
- `tests/unit/skills/test_platform_secret_skill_versions.py`
- `tests/unit/skills/test_skill_bundle_removal_refused.py`
- `tests/unit/tools/core/test_run_tenant_bound_tools.py`
- `tests/unit/tools/providers/cost/test_cost_tools.py`
- `tests/unit/tools/providers/test_cost_quota_scope_kind.py`

- `tests/unit/debug/test_g6_api.py`
- `tests/unit/runtime/architecture/test_npsc5e_r2_checkpoint_durable_resume_hardening.py`

</details>

### MESSAGING - Class C (27 paths)

- **Changed:** RabbitMQ acknowledges after settlement with at most 20 redeliveries; workers require a tenant coverage; Kafka topics and groups are tenant aware; the document-store queue is tenant bound and splits its delayed index; the transport builders require a new argument; production worker bootstrap can now refuse to start.
- **Why C:** Public queueing contract, retry and recovery semantics and a persisted queue layout change; several changes are breaking.
- **Frozen surfaces:** Retry and recovery ownership; persistence contract semantics; composition roots; provider implementations.
- **Gate families:** 4, 5, 6, 13, 12.
- **Existing evidence:** `ECS-S5-42/RMQ_SETTLEMENT_LIVE_RECORD.md`, `ECS-S5-42/RABBITMQ_RECONNECT_RECORD.md`, `ECS-S5-42/FIXM` to `FIXU` records, ECS-S5-34 physical run records.
- **Independent check:** AI sessions. FIXH (`59c9700b83`), FIXJ (`a175ad647b`), FIXM (`b2ffb31304`), FIXO (`e31f284a23`, reading only, no test run), FIXF (`b56cb484e4`).
- **Missing:** No independent check found for the RabbitMQ settlement, channel, producer and consumer files, the queueing contract and the transport builder. Several Kafka files changed after every checked revision. No tested upgrade path for the delayed index or for unsuffixed topics.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/local_workspace_application/tests/file_watcher/test_sidecar.py`
- `applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py`
- `applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py`
- `applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py`
- `applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py`
- `applications/local_workspace_application/tests/host/test_lkw_publish_only_bus.py`
- `applications/local_workspace_application/tests/host/test_lkw_retention_schedule_close.py`
- `applications/local_workspace_application/tests/host/test_lkw_sync_worker_host_binding.py`
- `applications/local_workspace_application/tests/workspaces/test_sync_worker_tenant_binding.py`
- `tests/integration/runtime/transport/test_transport_concurrency.py`
- `tests/integration/runtime/transport/test_transport_switch.py`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_constructor_seam.py`
- `tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof_receipt.py`
- `tests/unit/applications/test_application_dependency_model.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_connection_bounds.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_session.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_consumer_settlement.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_worker_settlement.py`
- `tests/unit/queueing/test_broker_task_queue_close.py`
- `tests/unit/queueing/test_document_store_queue_delayed_index.py`
- `tests/unit/queueing/test_document_store_queue_on_dynamodb.py`
- `tests/unit/queueing/test_document_store_queue_tenant_scans.py`
- `tests/unit/queueing/test_document_store_worker_tenant_binding.py`
- `tests/unit/queueing/test_dynamodb_conditional_resend_and_ttl.py`
- `tests/unit/queueing/test_dynamodb_failed_condition_item.py`
- `tests/unit/queueing/test_dynamodb_number_round_trip.py`
- `tests/unit/queueing/test_dynamodb_values_and_paging.py`
- `tests/unit/queueing/test_kafka_worker_tenant_coverage.py`
- `tests/unit/queueing/test_transport_bootstrap_composition.py`
- `tests/unit/queueing/test_worker_bootstrap_sweep_coverage.py`
- `tests/unit/queueing/test_worker_coverage_binding.py`
- `tests/unit/runtime/task/test_retention_sweep_trigger_and_evidence.py`
- `tests/unit/runtime/task/test_worker_retention_composition.py`

</details>

### SKILL_REGISTRY - Class C (1 paths)

- **Changed:** Registering a bundle that removes skills is refused and the registry is restored.
- **Why C:** The plugin contract framework row is Class C for framework behaviour; whether this is only a hardening is ambiguous, so C.
- **Frozen surfaces:** Plugin contract framework.
- **Gate families:** 11.
- **Existing evidence:** Tests listed below.
- **Independent check:** AI sessions. FIXB check (`0af3d3b426`, finding F5 LOW, closed in `skills/registry/factory.py`) and FIXC check (`f0c15b6a1f`); the file is identical to a checked revision.
- **Missing:** Plugin gate run at the publication revision.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py`
- `applications/legal_application/tests/serving/test_legal_serving_identity.py`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py`
- `tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py`
- `tests/unit/skills/test_platform_secret_skill_versions.py`
- `tests/unit/skills/test_skill_bundle_removal_refused.py`
- `tests/unit/tools/providers/cost/test_cost_tools.py`
- `tests/unit/tools/providers/test_cost_quota_scope_kind.py`

</details>

### LKW_HOST - Class C (48 paths)

- **Changed:** The Local Workspace host acts as a service principal for one tenant, recovers only its host tenant, refuses startup when a recovery, Slack or watcher setting names another tenant, refuses an uncovered retention sweep at run time, and uses tenant-suffixed Kafka topics and groups.
- **Why C:** Identity semantics of the host principal and composition-root behaviour change; messages on the unsuffixed topic are no longer consumed.
- **Frozen surfaces:** Production composition roots; identity authority.
- **Gate families:** 13, 8.
- **Existing evidence:** Application tests, `ECS-S5-42/FIXM` to `FIXO` records, application README.
- **Independent check:** AI sessions. FIXF (`b56cb484e4`), FIXG (`0ba068ebe0`), FIXJ (`a175ad647b`), FIXM (`b2ffb31304`), FIXO (`e31f284a23`), SCH2 (`807539b774`).
- **Missing:** `sidecar.py`, worker constructor and factory, compose file and README changed after every checked revision; no check found for `tenant_authority.py` and the execution call sites. Operator runbook for the topic change.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/legal_application/tests/host/test_legal_llm_selection.py`
- `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py`
- `applications/legal_application/tests/serving/test_legal_serving_identity.py`
- `applications/local_workspace_application/tests/file_watcher/test_sidecar.py`
- `applications/local_workspace_application/tests/host/test_connected_source_host_wiring.py`
- `applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py`
- `applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py`
- `applications/local_workspace_application/tests/host/test_lkw_host_ingestion_recovery_tenant.py`
- `applications/local_workspace_application/tests/host/test_lkw_http_host_message_bus.py`
- `applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py`
- `applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py`
- `applications/local_workspace_application/tests/host/test_lkw_publish_only_bus.py`
- `applications/local_workspace_application/tests/host/test_lkw_retention_schedule_close.py`
- `applications/local_workspace_application/tests/host/test_lkw_sync_worker_host_binding.py`
- `applications/local_workspace_application/tests/host/test_slack_companion_lifecycle.py`
- `applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py`
- `applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py`
- `applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py`
- `applications/local_workspace_application/tests/workspaces/test_connected_source_materializer.py`
- `applications/local_workspace_application/tests/workspaces/test_hybrid_ask_execution.py`
- `applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py`
- `applications/local_workspace_application/tests/workspaces/test_sync_worker_tenant_binding.py`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py`
- `tests/unit/agents/authoring/test_acp_session_identity.py`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_constructor_seam.py`
- `tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof.py`
- `tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof_receipt.py`
- `tests/unit/applications/test_application_dependency_model.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_connection_bounds.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_session.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_reconnect.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py`
- `tests/unit/queueing/test_broker_task_queue_close.py`
- `tests/unit/queueing/test_document_store_queue_delayed_index.py`
- `tests/unit/queueing/test_document_store_queue_on_dynamodb.py`
- `tests/unit/queueing/test_document_store_queue_tenant_scans.py`
- `tests/unit/queueing/test_document_store_worker_tenant_binding.py`
- `tests/unit/queueing/test_dynamodb_conditional_resend_and_ttl.py`
- `tests/unit/queueing/test_dynamodb_number_round_trip.py`
- `tests/unit/queueing/test_dynamodb_values_and_paging.py`
- `tests/unit/queueing/test_kafka_worker_tenant_coverage.py`
- `tests/unit/queueing/test_worker_bootstrap_sweep_coverage.py`
- `tests/unit/runtime/long_running/test_p13_list_paused_unreadable_row.py`
- `tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py`
- `tests/unit/runtime/nexus/tools/test_execution_bound_catalog_invoker_identity.py`
- `tests/unit/runtime/nexus/tools/test_run_identity_invocation.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py`
- `tests/unit/runtime/task/test_retention_sweep_trigger_and_evidence.py`
- `tests/unit/runtime/vendor_knowledge/test_sync_runtime.py`
- `tests/unit/skills/test_platform_secret_skill_versions.py`
- `tests/unit/skills/test_skill_bundle_removal_refused.py`
- `tests/unit/tools/core/test_run_tenant_bound_tools.py`
- `tests/unit/tools/providers/cost/test_cost_tools.py`
- `tests/unit/tools/providers/test_cost_quota_scope_kind.py`

</details>

### LEGAL_HOST - Class C (9 paths)

- **Changed:** The authenticated caller's tenant and user override the request body; a missing tenant is 403 and a conflict 400; the model provider no longer defaults to a vendor.
- **Why C:** Identity and authorization behaviour of a serving surface changes and calls accepted before are refused.
- **Frozen surfaces:** Identity authority; production composition roots; provider neutrality.
- **Gate families:** 8, 13, 12.
- **Existing evidence:** Application tests and `docs/BUILD_AND_DEPLOY.md`.
- **Independent check:** AI sessions. FIXB, FIXC, FIXD and FIXF checks; every product file is identical to a checked revision.
- **Missing:** Gate runs at the publication revision.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/legal_application/tests/host/test_legal_llm_selection.py`
- `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py`
- `applications/legal_application/tests/serving/test_legal_serving_identity.py`
- `applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py`
- `tests/unit/applications/test_application_dependency_model.py`
- `tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py`
- `tests/unit/skills/test_platform_secret_skill_versions.py`
- `tests/unit/skills/test_skill_bundle_removal_refused.py`
- `tests/unit/tools/providers/cost/test_cost_tools.py`
- `tests/unit/tools/providers/test_cost_quota_scope_kind.py`

</details>

### PERSISTENCE_PROVIDERS - Class C (7 paths)

- **Changed:** DynamoDB and PostgreSQL providers: keyset paging, SQL pushdown, pooling, schema creation under lock, conditional writes on the existing contract. The DynamoDB float encoding changes the stored item format.
- **Why C:** DynamoDB items are stored in a new format and expired items are no longer returned. The code does not show that persistence contract semantics are unchanged, so the fail-safe rule applies (policy lines 41-45; registry row "Persistence contract semantics"). One group has one class, so the PostgreSQL provider files are C with it, although audit A judged provider changes B in general. Reopen draft: `ARCHITECTURE_REOPEN_DRAFT_PERSISTENCE_PROVIDERS.md`.
- **Frozen surfaces:** Persistence provider implementation; persistence contract semantics (in doubt).
- **Gate families:** 6, 12.
- **Existing evidence:** `ECS-S5-42/DSQ_RECORD.md`, `ECS-S5-42/PG_CONNECTION_REUSE_RECORD.md`, tests listed below.
- **Independent check:** AI sessions. FIXH (`59c9700b83`), FIXM (`b2ffb31304`), FIXO check of PGC (`e31f284a23`, reading only).
- **Missing:** `p2/clients.py`, `p2/factories.py`, PostgreSQL `client.py` and `session.py` changed after every checked revision. Compatibility statement for DynamoDB items written in the old format.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/local_workspace_application/tests/file_watcher/test_sidecar.py`
- `applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py`
- `applications/local_workspace_application/tests/host/test_lkw_kafka_tenant_isolation.py`
- `applications/local_workspace_application/tests/host/test_lkw_kafka_topic_setup.py`
- `applications/local_workspace_application/tests/host/test_lkw_publish_only_bus.py`
- `tests/integration/integrations/providers/document_store/test_postgresql_document_store_query_live.py`
- `tests/integration/runtime/transport/test_transport_concurrency.py`
- `tests/integration/runtime/transport/test_transport_switch.py`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_constructor_seam.py`
- `tests/unit/applications/local_workspace_application/test_lkw_file_watcher_e2e_proof_receipt.py`
- `tests/unit/integrations/providers/document_store/test_postgresql_connection_reuse.py`
- `tests/unit/integrations/providers/document_store/test_postgresql_query_pushdown.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_connection_bounds.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_connection_reuse.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_connection_reuse_libpq.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_session.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_consumer_settlement.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_worker_settlement.py`
- `tests/unit/queueing/test_document_store_queue_delayed_index.py`
- `tests/unit/queueing/test_document_store_queue_on_dynamodb.py`
- `tests/unit/queueing/test_document_store_queue_tenant_scans.py`
- `tests/unit/queueing/test_dynamodb_conditional_resend_and_ttl.py`
- `tests/unit/queueing/test_dynamodb_failed_condition_item.py`
- `tests/unit/queueing/test_dynamodb_number_round_trip.py`
- `tests/unit/queueing/test_dynamodb_values_and_paging.py`
- `tests/unit/queueing/test_kafka_worker_tenant_coverage.py`
- `tests/unit/queueing/test_transport_bootstrap_composition.py`
- `tests/unit/queueing/test_worker_bootstrap_sweep_coverage.py`
- `tests/unit/queueing/test_worker_coverage_binding.py`
- `tests/unit/runtime/long_running/test_postgresql_checkpoint_schema.py`
- `tests/unit/runtime/task/test_worker_retention_composition.py`

</details>

### HARDENING - Class B (5 paths)

- **Changed:** A future leak fix, an optional audit sink parameter, a tenant id removed from a log line, a read-only host tenant property.
- **Debug surface:** the debug response fields and the 409 mapping are not in this group any more. It could not be shown that the debug contracts are not frozen public contracts: the Frozen Surface Registry (policy lines 152-176) has no row for them, but product hosts mount the debug application, and changed status codes are a change of external behaviour, while Class B asks for the same external behaviour (policy line 85). An existing frozen public contract changed in any way is C (line 139), and an ambiguous case is C (lines 41-45). The four files are in LONG_RUNNING.
- **Why B:** Core implementation touched; no public contract meaning, ownership or authority change.
- **Frozen surfaces:** Reliability contracts (implementation); composition roots (optional binding).
- **Gate families:** 10, 13.
- **Existing evidence:** Tests listed below.
- **Independent check:** AI sessions. FIXB and SCH2 checks for two of the files.
- **Missing:** No independent check found for the other files before audit C.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/legal_application/tests/serving/test_legal_serving_identity.py`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py`
- `tests/unit/applications/test_application_security_wiring.py`
- `tests/unit/applications/test_ecs_s5_42_sch2_scheduler_host_tenant.py`
- `tests/unit/applications/test_harness_host_scheduler_tenant.py`
- `tests/unit/debug/test_g6_api.py`
- `tests/unit/proof_infrastructure/test_governed_hybrid_knowledge_proof.py`
- `tests/unit/runtime/agent_governance/test_governance_audit_sink_capacity.py`
- `tests/unit/runtime/architecture/test_npsc5e_r2_checkpoint_durable_resume_hardening.py`
- `tests/unit/runtime/execution/lineage/test_host_task_resume_lineage_identity.py`
- `tests/unit/runtime/long_running/test_partial_results.py`
- `tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py`
- `tests/unit/runtime/resilience/test_dependency_attempt_boundary_acquire_registry.py`
- `tests/unit/scripts/proof/test_dg001b_r5_bootstrap_failure_qualification.py`
- `tests/unit/scripts/proof/test_dg001d_r4_supervisor_failure_qualification.py`
- `tests/unit/scripts/proof/test_intergrax_proof_reachability.py`
- `tests/unit/skills/test_platform_secret_skill_versions.py`
- `tests/unit/skills/test_skill_bundle_removal_refused.py`
- `tests/unit/tools/core/test_run_tenant_bound_tools.py`
- `tests/unit/tools/providers/cost/test_cost_tools.py`
- `tests/unit/tools/providers/test_cost_quota_scope_kind.py`

</details>

### PACKAGING - Class A (22 paths)

- **Changed:** Two optional extras, their lock entries, extras declared by nine applications, system libraries in nine images, scaffold templates.
- **Why A:** Composition and packaging through existing mechanisms; no frozen surface.
- **Frozen surfaces:** None.
- **Gate families:** none; static checks and the tests below.
- **Existing evidence:** `ECS-S5-42/FIXR_RECORD.md`, `ECS-S2-01/REPIN_21.md`.
- **Independent check:** AI sessions. FIXD and FIXF checks; `uv.lock` and the application manifests changed after them.
- **Missing:** No image was built after the last Dockerfile change; the in-image `uv sync --frozen` is unverified (REPIN_21).

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/legal_application/tests/host/test_legal_llm_selection.py`
- `applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py`
- `applications/local_workspace_application/tests/workspaces/test_sync_worker_tenant_binding.py`
- `tests/unit/applications/local_workspace_application/test_lkw_linux_container_certification.py`
- `tests/unit/applications/test_application_dependency_model.py`
- `tests/unit/queueing/test_document_store_worker_tenant_binding.py`

</details>

### TOOLING - Class A (11 paths)

- **Changed:** Documentation generators, proof scripts that redact secrets, three qualification scripts.
- **Why A:** No runtime or frozen surface.
- **Frozen surfaces:** None.
- **Gate families:** none; static checks and the tests below.
- **Existing evidence:** `ECS-S2-01` re-pin records.
- **Independent check:** AI sessions. RP17 check (`88aca50d76`) for two files.
- **Missing:** No independent check found for the proof and qualification scripts.

<details><summary>EC test files to run (changed by the group's commits)</summary>

- `applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py`
- `tests/unit/applications/local_workspace_application/test_lkw_background_worker_constructor_seam.py`
- `tests/unit/applications/test_application_security_wiring.py`
- `tests/unit/debug/test_g6_api.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_connection_bounds.py`
- `tests/unit/integrations/providers/relational_store/test_postgresql_session.py`
- `tests/unit/proof_infrastructure/test_governed_hybrid_knowledge_proof.py`
- `tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py`
- `tests/unit/queueing/test_kafka_worker_tenant_coverage.py`
- `tests/unit/queueing/test_worker_bootstrap_sweep_coverage.py`
- `tests/unit/runtime/architecture/test_npsc5e_r2_checkpoint_durable_resume_hardening.py`
- `tests/unit/runtime/human/test_agent_governance_grant_lifecycle_h1.py`
- `tests/unit/runtime/long_running/test_partial_results.py`
- `tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py`
- `tests/unit/scripts/proof/test_dg001b_r5_bootstrap_failure_qualification.py`
- `tests/unit/scripts/proof/test_dg001d_r4_supervisor_failure_qualification.py`
- `tests/unit/scripts/proof/test_intergrax_proof_reachability.py`

</details>

## Missing fields of the exception drafts

`HELD_PATH_EXCEPTIONS_DRAFT.json` is a **draft**. It is not in `held_path_freeze.v1.json` and allows nothing. Each record has `id`, `paths`, `change_class`, `base_sha` (set to `G2`, the commit the change is measured from) and no more. It is therefore not well formed for the guard and was not rehearsed.

| Record field | State for every record HPX-0002 to HPX-0014 |
| --- | --- |
| `adr` | Missing. Class C groups have only an unapproved reopen draft; no ADR path is claimed. |
| `review` | Missing. No independent review record bound to the published result exists. |
| `approval` | Missing. Operator only. |
| `recertification` | Missing. No recertification has been run or recorded. |

`result` blob ids are bound to the inventoried head. Any later change of a held path requires regeneration.

## Missing evidence common to all groups

- Frozen gate family runs and static checks at the publication revision.
- An independent audit of the published code on GitHub, bound to its SHA.
- Baseline and architecture impact statements per group (policy audit evidence).
- A recorded result of the consolidated qualification at the publication revision; this package does not establish one.
- The EBH-7 executable identity check from `M3` (`executable_identity_violations`, policy lines 541, 565, 574) was not run by this package. The campaign orchestrator reports a measurement of 2027-01-01: 9 paths on `development`, 342 on the candidate (see `OPERATOR_DECISION_REQUEST.md`).

## Discrepancies found in the policy text

- The policy states `G2` = `bcb445293091656b47c22d6589b23398c0c23666`, `FCS` = `65f08e048a...` and `M3` NOT SET. `ARCH_FREEZE_SHA_LADDER.md` and `held_path_freeze.v1.json` state `G2` = `4d605cc0ce...`, `FCS` = `M3` = `af686cd497...`. This package follows the ladder and the record.
- Family 3 names a test file that does not exist (above).

## Guard result

Taken at the inventory revision `d008cb682d`; it must be taken again at the final candidate. The phase was `FREEZE_HOLD` then and is `POST_FREEZE` since 2027-01-01 (OD-AHE-01).

`uv run --no-sync python scripts/governance/verify_held_path_freeze.py --repo-root . --head d008cb682d2f687dfb735671490953e5cacef6b5` (phase `FREEZE_HOLD`): exit=1, 181 `DENIED` lines. First lines:

```
DENIED: applications/attestation_demo/docker/Dockerfile
DENIED: applications/attestation_demo/pyproject.toml
DENIED: applications/dispute_sim_application/docker/Dockerfile
DENIED: applications/dispute_sim_application/pyproject.toml
DENIED: applications/governed_contractor_application/pyproject.toml
FREEZE_HOLD: 181 held path(s) changed since 4d605cc0ce7ed1a469ee4b9a42441a91e411d999, 181 without a valid exception
```
