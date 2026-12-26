# II-W1-01 - Mechanism and contract inventory - READ-ONLY BASELINE CANDIDATE

**READ-ONLY BASELINE CANDIDATE**, prepared in phase A of the INTERGRAX INTELLIGENCE delivery specification (IIS-W1-01).
Not accepted evidence, not qualification, not package acceptance. ENTRY-W1 is not open and no accepted Foundation SHA
exists. Original ticket (reference only): [T-IGX-140-A](../../../../../../governance/tickets/T-IGX-140-A.md).
Machine-readable copy with all columns: [II-W1-01_INVENTORY.csv](II-W1-01_INVENTORY.csv).

- Source identity: `e500a5d7f1a6f85705870447be5212d3e7f2faf5` (branch `ii-w1-01-inventory`, from `ii-integration`). Code claims are checked at this SHA.
- Prior pin: `3f24b7bdbba173e84004735a81b23fd6ae892cbd`. 2849 commits since, 612 of them touching `intergrax/`, `agents/`, `applications/`.
- Test results in this file are **historical at the prior pin** and are not evidence for `e500a5d7f1`. No test was run at this base.
- ARCH = `docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md`; MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (both unchanged since the prior pin).
- Method: [PLAN_T-IGX-140-A](../../../../../../governance/tickets/plans/PLAN_T-IGX-140-A.md) sections "Method" 2-3 (AST index, import-resolved references, upward chains). Reachability is a static hypothesis (over-approximation). WIRED_TO_HOST does not show that a path runs, is enabled
  by a profile, or behaves as required. Several chains end only or also in demo/lab applications; see the `apps` list.

## 1. Findings summary (at this base)

### 1.1 Located and statically reachable from a Tier-3 application

- Planning: `TaskPlanner`, `build_nexus_plan_from_llm`, `validate_nexus_plan`, `NexusPlanningRunner` (M02-M05).
- Execution and tools: `ExecutionRuntime`, `ToolRuntime`, `ToolRegistry`, `CatalogToolPlanner`, `HierarchicalToolSelectionStrategy`, `PolicyEngine` (M15-M17, W2-1, W2-3).
- Cooperation: `AgentRegistry`, assembly validation, `SharedTaskContext`, `HandoffCoordinator`, `GraphExecutor`, topology submission (M09, M12, M13, W4-2).
- Context, resources, durability: `DefaultNexusContextEngine`, `ContextOrchestrator`, run budget ledger, per-call token admission, `CancellationCoordinator`, `ModelRouter`, queue and worker wiring, `BackgroundActiveWorkController` (new), checkpoint stores (M20, M32, M34, M35, M37, W2-6).
- Bounded replan (M39). External effect reconciliation reaches `governed_contractor_application` only (M24, W6-2).
- AHI proposal, signal, experiment and profile version pieces (M28, M29, W7-1, W7-3, W7-4); several only in contractor, lab or demo applications.

### 1.2 Present but no production consumer, or not reaching a host (re-derived, unchanged unless stated)

- Autonomous Work: `WorkerGoalEvaluationService`, `WorkerExecutionDispatchService`, `WorkerBudgetAdmissionService`, `WorkerRecoveryOrchestrationService` (M01, M25, M33, M36); the replan port still defaults to `UnavailableWorkerRecoveryReplanPort`.
- Verification: `build_decision_verification_pipeline` (M26, W2-5, W6-3).
- Recovery: `SelfHealingDecisionEngine`, `GovernedSelfHealingOrchestrator`, `SelfHealingWorkflowOrchestrator`, `execute_external_effect_compensation` (M23, M24).
- Context and experience: UCL artifact repositories and reference reader; `ProcessPatternMiner`, `StrategyKnowledgeEvolutionService` (M22, M30, W5-2).
- Cooperation: `execute_council_deliberation`, `LocalExecutionCapacityAdmission` (M14, M34); delegated-subtask factory (M11).
- Memory: `SessionMemoryConsolidationService` and strategy performance memory (M31).
- Others: `AdaptationEngine`, `VerificationLoop`, `PolicyLearningEngine`, `StaticAgentDiscoveryStrategy`, `RuntimeIntelligenceService`, `request_replan` (M10, M28, M29, M38, M39).
- A row classed WIRED_TO_HOST can hide such symbols (a row takes the best class): M21 is wired only through the no-op compaction strategy; the deterministic tail strategy has no consumer found.
- New since the prior pin, none reaching a host: agent design search (M40), aggregate accounting (M41), trusted experience (M42).

### 1.3 Missing (NOT_FOUND, searches repeated at this base; section 9.2)

- Plan revision / lineage type and revision validation or lifecycle owner (M06, W3-3).
- Non-progress / stagnation detector for execution (M07).
- Tool result critic / postcondition verification (M18).
- Collaboration envelope contract (C04); Universal Intelligence Consumption Contract, II-OPR-01 (C10).
- Sealed benchmark / publication component (W9-2).
- ARCH 7.2 contracts that exist only partially: accepted goal, plan revision, work assignment, progress evidence, recovery proposal, verification result, experience record, resource accounting (C01-C03, C05-C09).

### 1.4 Duplicates and AHI durability (rechecked)

- `VerificationResult` three times (contracts/decision_verification.py:264, contracts/execution_evidence/verification.py:10, runtime/adaptive/verification_models.py:74).
- `PlanStep` (planning/task_planner.py:20, supervisor/supervisor.py:29); `ToolRegistry` (tools/registry/runtime.py:28, tools/tools_base.py:110); `ProofReceipt` (contracts/execution_evidence/receipt.py:26, proofs/receipts/contracts.py:30).
- New overlap to classify in W1-04: experience records (self-healing performance experience, `TrustedExperienceRecord`, `AdasExperienceRecord`, LAB `AdasExperienceMemory`); accounting (run budget ledger vs `ExecutionAggregateAccounting`); approval stores (policy learning, stage, promotion).
- AHI policy-learning approvals are still in memory in host wiring (adaptive_wiring.py:95) (M29).

## 2. Counts

| Kind | Rows | WIRED_TO_HOST | INTERNAL_ONLY | NO_CONSUMER_FOUND | NOT_FOUND |
|---|---|---|---|---|---|
| mechanism | 42 | 24 | 6 | 9 | 3 |
| contract | 10 | 4 | 4 | 0 | 2 |
| wave-availability | 33 | 25 | 2 | 4 | 2 |
| total | 85 | 53 | 12 | 13 | 7 |

Working status at this base (nothing was executed, so no located row carries a result):

| Kind | Rows | exists, not verified at this base | not found |
|---|---|---|---|
| mechanism | 42 | 39 | 3 |
| contract | 10 | 8 | 2 |
| wave-availability | 33 | 31 | 2 |
| total | 85 | 78 | 7 |

Command: `python .tmp/session/ii-w1-01/build.py` (session script, not committed); the same numbers follow from the CSV with
`python -c "import csv,collections;print(collections.Counter(r['reachability'] for r in csv.DictReader(open(P,encoding='utf-8').readlines()[1:])))"`.

## 3. Test run (HISTORICAL, at `3f24b7bdbb`; not evidence for this base)

One pytest process over 134 test modules selected from the references of the row symbols; Python 3.12 from the main
checkout virtual environment, imports resolved to the worktree; no live provider or live infrastructure was provisioned.
Result: **2033 passed, 28 failed, 2 errors, 6 skipped**.
A PASS is a result of the listed modules at this SHA only. It is not qualification of the row. Modules not selected are NOT_RUN.
The first run started a nested `uv run pytest` (frozen-suite cases of the NPSC-5E R3 module), which created a `.venv` in the worktree (removed after the rerun).

Rerun: the 14 modules holding the 30 failing items ran again in one pytest process (`-rfE --tb=line`): 28 failed,
392 passed, 6 skipped, 2 errors, with the same failing node ids. No environment variable whose name matches
INTERGRAX, OTEL, OTLP, EMBED, NOTIF or VECTOR was set and the worktree has no `.env` file. No product or test code was changed.

Classes: `pre-existing on development` = the cause is in code at the prior pin and does not depend on this machine;
`environment` = depends on the used environment; `unknown` = not diagnosed. Rows are attributed by selected test module,
so a listed row is covered by the module, not proven to be the defective mechanism.

| Class | Items |
|---|---|
| pre-existing on development | 26 |
| environment | 2 |
| unknown | 2 |

| # | Test node id | Rows | Cause | Class |
|---|---|---|---|---|
| 1 | `tests/unit/applications/test_mcp_rc_audit_corrections.py` | M34 | collection error: optional dependency fastmcp is not installed in the used virtual environment | environment |
| 2 | `tests/unit/applications/test_mcp_server_engine.py` | M15 | collection error: optional dependency fastmcp is not installed in the used virtual environment | environment |
| 3 | `applications/legal_application/tests/host/test_legal_queue_worker_wiring.py::test_legal_backend_builds_with_queue_worker_disabled` | M37, W8-1 | strict composition rejects vector_store 'inmemory' (catalog status beta; integration_vectorstore.py:126-129) | pre-existing on development |
| 4 | `applications/legal_application/tests/host/test_legal_queue_worker_wiring.py::test_legal_backend_builds_with_queue_worker_and_platform_storage` | M37, W8-1 | strict composition rejects vector_store 'inmemory' (catalog status beta; integration_vectorstore.py:126-129) | pre-existing on development |
| 5 | `applications/legal_application/tests/host/test_legal_queue_worker_wiring.py::test_legal_backend_queue_worker_fails_closed_without_platform_storage` | M37, W8-1 | strict composition rejects vector_store 'inmemory' (catalog status beta; integration_vectorstore.py:126-129) | pre-existing on development |
| 6 | `tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_q07_cross_tenant_adversarial_isolation` | M32, W8-3 | long-running notification requires an injected adapter or notify_channel (runtime/long_running/coordinator.py:63-65) | pre-existing on development |
| 7 | `tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_q13_crash_window_no_second_resume` | M32, W8-3 | long-running notification requires an injected adapter or notify_channel (runtime/long_running/coordinator.py:63-65) | pre-existing on development |
| 8 | `tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_q35_custom_provider_usable_with_scheduler` | M32, W8-3 | long-running notification requires an injected adapter or notify_channel (runtime/long_running/coordinator.py:63-65) | pre-existing on development |
| 9 | `tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_r1_q18_custom_provider_scheduler_execution_still_works` | M32, W8-3 | long-running notification requires an injected adapter or notify_channel (runtime/long_running/coordinator.py:63-65) | pre-existing on development |
| 10 | `tests/unit/applications/test_package_wiring.py::test_strict_product_package_closure_passes` | W8-6 | strict product posture enables RAG without an embedding provider binding (environment_wiring.py:354-357) | pre-existing on development |
| 11 | `tests/unit/autonomous_work/test_principal_binding.py::test_worker_contracts_contain_no_permission_grant_fields` | M01, C01 | static scan flags _AUTHORITY_SIGNAL_PREFIXES in contracts/autonomous_work/capability_acquisition.py | pre-existing on development |
| 12 | `tests/unit/debug/test_g6_api.py::test_debug_api_human_response_resume` | M09, W2-6, W4-1 | long-running notification requires an injected adapter or notify_channel (runtime/long_running/coordinator.py:63-65) | pre-existing on development |
| 13 | `tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py::test_strict_process_app_missing_store_fails_at_factory` | W4-2 | governed contractor profile enables OTEL with an empty default OTLP endpoint and wiring fails closed (environment_profile.py:30-36, sub_profiles.py:284, runtime_event_delivery_wiring.py:109-114) | pre-existing on development |
| 14 | `tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py::test_strict_process_app_non_durable_store_fails` | W4-2 | governed contractor profile enables OTEL with an empty default OTLP endpoint and wiring fails closed (environment_profile.py:30-36, sub_profiles.py:284, runtime_event_delivery_wiring.py:109-114) | pre-existing on development |
| 15 | `tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py::test_runtime_exposes_topology_submission_from_factory` | W4-2 | governed contractor profile enables OTEL with an empty default OTLP endpoint and wiring fails closed (environment_profile.py:30-36, sub_profiles.py:284, runtime_event_delivery_wiring.py:109-114) | pre-existing on development |
| 16 | `tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py::test_real_host_success_e2e_via_runtime_port` | W4-2 | governed contractor profile enables OTEL with an empty default OTLP endpoint and wiring fails closed (environment_profile.py:30-36, sub_profiles.py:284, runtime_event_delivery_wiring.py:109-114) | pre-existing on development |
| 17 | `tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py::test_real_host_unknown_e2e_via_runtime_port` | W4-2 | governed contractor profile enables OTEL with an empty default OTLP endpoint and wiring fails closed (environment_profile.py:30-36, sub_profiles.py:284, runtime_event_delivery_wiring.py:109-114) | pre-existing on development |
| 18 | `tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py::test_real_host_definitive_failure_e2e_via_runtime_port` | W4-2 | governed contractor profile enables OTEL with an empty default OTLP endpoint and wiring fails closed (environment_profile.py:30-36, sub_profiles.py:284, runtime_event_delivery_wiring.py:109-114) | pre-existing on development |
| 19 | `tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py::test_restart_visibility_via_shared_backing_and_rebuilt_host` | W4-2 | governed contractor profile enables OTEL with an empty default OTLP endpoint and wiring fails closed (environment_profile.py:30-36, sub_profiles.py:284, runtime_event_delivery_wiring.py:109-114) | pre-existing on development |
| 20 | `tests/unit/runtime/architecture/test_npsc5e_r3_child_fanout_partial_recovery.py::test_mandatory_frozen_suite_passes[R2 Final]` | W4-2 | frozen R2 Final suite fails inside a nested uv run pytest; not diagnosed | unknown |
| 21 | `tests/unit/runtime/governance/test_gr13_governance_evidence_gep_emission.py::test_gr13_agentic_tool_plan_or_access_emits_fact` | M05, W2-3 | NameError: GovernanceEvidenceRecorder is imported only under TYPE_CHECKING in the test module and used at runtime (line 257) | pre-existing on development |
| 22 | `tests/unit/runtime/governance/test_gr13_governance_evidence_gep_emission.py::test_gr13_agentic_tool_invocation_policy_emits_fact` | M05, W2-3 | NameError: GovernanceEvidenceRecorder is imported only under TYPE_CHECKING in the test module and used at runtime (line 257) | pre-existing on development |
| 23 | `tests/unit/runtime/governance/test_gr13_governance_evidence_gep_emission.py::test_gr13_orchestration_pre_model_emits_fact` | M05, W2-3 | test builds a terminal TaskResult without authoritative_decision_exposure (test module line 553) | pre-existing on development |
| 24 | `tests/unit/runtime/governance/test_gr13_governance_evidence_gep_emission.py::test_gr13_orchestration_tool_plan_or_access_emits_fact` | M05, W2-3 | NameError: GovernanceEvidenceRecorder is imported only under TYPE_CHECKING in the test module and used at runtime (line 257) | pre-existing on development |
| 25 | `tests/unit/runtime/governance/test_gr13_governance_evidence_gep_emission.py::test_gr13_orchestration_tool_invocation_policy_emits_fact` | M05, W2-3 | NameError: GovernanceEvidenceRecorder is imported only under TYPE_CHECKING in the test module and used at runtime (line 257) | pre-existing on development |
| 26 | `tests/unit/runtime/hooks/test_tool_and_selection_hooks.py::test_graph_executor_agent_selection_hook_blocks` | M02, M13, C02, W3-1 | active execution identity required and the test binds none (execution_identity.py:157) | pre-existing on development |
| 27 | `tests/unit/runtime/hooks/test_tool_and_selection_hooks.py::test_legal_factory_exposes_interaction_intake_route` | M02, M13, C02, W3-1 | strict composition rejects vector_store 'inmemory' (catalog status beta; integration_vectorstore.py:126-129) | pre-existing on development |
| 28 | `tests/unit/runtime/long_running/test_partial_results.py::test_build_task_progress_view_aggregates_checkpoints` | W2-6 | human_request_expires_at is None; partial_results.py:102-109 wraps snapshot validation in a broad except; not diagnosed | unknown |
| 29 | `tests/unit/runtime/nexus/tools/test_parallel_batch_pattern.py::test_mutating_calls_stay_serial_after_read_only_batch` | M08, W3-2 | active execution governance identity required and the test binds none (active_execution_governance_identity.py:60) | pre-existing on development |
| 30 | `tests/unit/tools/test_external_tool_plugin.py::test_external_side_effect_plugin_requires_enforcing_authorization` | M15 | active execution governance identity required and the test binds none (active_execution_governance_identity.py:60) | pre-existing on development |

## 3a. Verification of the prior candidate (HISTORICAL)

Run from the worktree with the same interpreter.

| Check | Result |
|---|---|
| `scripts/governance/plan_digest.py` on the plan | `30e2b00f6b6222a87f925f9c180496c6aebf67ded32a60198515ac90ea5871ed`, recorded in the ticket |
| `scripts/governance/verify_ticket_lifecycle.py` on the ticket (state only) | PASS (exit 0) |
| `scripts/governance/verify_ticket_lifecycle.py` on the ticket with `--plan` | PASS (exit 0) after the approval line was recorded (140c6c140); before it: FAIL, `ticket missing Approved: line` |
| `scripts/governance/verify_plan_approval.py` on the ticket with `--plan` | PASS (exit 0) after the approval line was recorded (140c6c140); before it: FAIL, `ticket missing Approved: line` |
| `scripts/docs/check_docs_domain_pairs.py` | PASS (23 domain pairs; 8 feature pairs) |
The Operator approved the plan digest on 2026-12-04, before ENTRY-W1, which plan step 3 had named as the time of that decision.
The approval covers this read-only candidate only: it opens no gate and is not package acceptance.

## 4. Pillar coverage

| Pillar | ARCH line | Rows | Reachability of rows |
|---|---|---|---|
| II-01 Goal Intelligence | 279 | M01, M36, C01, C05, C10, W2-1, W8-5, W8-6 | WIRED_TO_HOST 2, INTERNAL_ONLY 2, NO_CONSUMER_FOUND 3, NOT_FOUND 1 |
| II-02 Planning Intelligence | 289 | M02, M03, M04, M05, M06, M07, C02, W2-2, W3-1, W3-3, M39 | WIRED_TO_HOST 8, NOT_FOUND 3 |
| II-03 Reasoning Intelligence | 299 | M08, W3-2 | WIRED_TO_HOST 2 |
| II-04 Team Intelligence | 319 | M09, M10, M11, M19, C03, W4-1 | WIRED_TO_HOST 4, INTERNAL_ONLY 2 |
| II-05 Collaboration Intelligence | 329 | M11, M12, M13, M14, M37, C04, W4-2, W4-3, W8-2, W8-4 | WIRED_TO_HOST 6, INTERNAL_ONLY 2, NO_CONSUMER_FOUND 1, NOT_FOUND 1 |
| II-06 Tool Intelligence | 339 | M15, M16, M17, M18, M19, W2-3, W5-1 | WIRED_TO_HOST 5, INTERNAL_ONLY 1, NOT_FOUND 1 |
| II-07 Context Intelligence | 349 | M20, M21, M22, M31, W4-3, W5-2 | WIRED_TO_HOST 4, NO_CONSUMER_FOUND 2 |
| II-08 Recovery Intelligence | 359 | M23, M24, M25, M36, M38, C06, W2-6, W6-1, W6-2, W8-3, M39 | WIRED_TO_HOST 6, INTERNAL_ONLY 2, NO_CONSUMER_FOUND 3 |
| II-09 Verification Intelligence | 369 | M14, M26, M27, M38, C07, W2-4, W2-5, W6-3, W9-1, W9-2 | WIRED_TO_HOST 3, INTERNAL_ONLY 1, NO_CONSUMER_FOUND 5, NOT_FOUND 1 |
| II-10 Adaptive Intelligence | 379 | M28, M29, W7-1, W7-3, W7-4, M40 | WIRED_TO_HOST 5, INTERNAL_ONLY 1 |
| II-11 Experience Intelligence | 389 | M30, M31, C08, W5-3, W7-2, M40, M42 | WIRED_TO_HOST 3, INTERNAL_ONLY 3, NO_CONSUMER_FOUND 1 |
| II-12 Resource Intelligence | 399 | M32, M33, M34, M35, M37, C09, C10, W4-4, W5-4, W5-5, W8-1, W8-2, M41 | WIRED_TO_HOST 10, INTERNAL_ONLY 1, NO_CONSUMER_FOUND 1, NOT_FOUND 1 |

## 5. Row index

| ID | Pillar / wave | Mechanism or contract | Reachability | Test result (historical) | Working status |
|---|---|---|---|---|---|
| M01 | II-01 / W2 | Goal contracts and Worker goal evaluation | NO_CONSUMER_FOUND | FAIL | exists, not verified at this base |
| M02 | II-02 / W2/W3 | NexusPlan / PlanStep / TaskPlanner | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| M03 | II-02 / W2/W3 | LLM plan builder (function) | WIRED_TO_HOST | NOT_RUN | exists, not verified at this base |
| M04 | II-02 / W2/W3 | Plan validator | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M05 | II-02 / W2 | Planning runner (fallback recording) | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| M06 | II-02 / W3 | Plan revision / repair carrier and lineage | NOT_FOUND | NOT_RUN | not found |
| M07 | II-02 / W3/W6 | Non-progress / stagnation detection | NOT_FOUND | NOT_RUN | not found |
| M08 | II-03 / W3 | Cognition plane carriers (DecisionRecord, ToolPlanDecision) | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| M09 | II-04 / W4 | Agent registry and assembly validation | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| M10 | II-04 / W4 | Agent discovery / selection strategies | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M11 | II-04/II-05 / W4 | Delegated subtask service and its factory | INTERNAL_ONLY | PASS | exists, not verified at this base |
| M12 | II-05 / W4 | SharedTaskContext | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M13 | II-05 / W4 | HandoffCoordinator and graph executor | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| M14 | II-05/II-09 / W4 | Council deliberation and disagreement artifacts | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| M15 | II-06 / W5 | ToolContract and ToolRegistry | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| M16 | II-06 / W2/W5 | ToolRuntime (tool execution owner) | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M17 | II-06 / W5 | Catalog tool planner and hierarchical selection | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M18 | II-06 / W5 | Tool result critic / postcondition verification | NOT_FOUND | NOT_RUN | not found |
| M19 | II-06/II-04 / W4/W5 | Capability catalog | INTERNAL_ONLY | PASS | exists, not verified at this base |
| M20 | II-07 / W5 | Context engine (Nexus) and ContextOrchestrator | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M21 | II-07 / W5 | Context compaction strategies | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M22 | II-07 / W5 | Unified Context Lifecycle: optimization artifact repositories and reference reader | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| M23 | II-08 / W6 | Self-Healing decision engine and governed orchestrators | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| M24 | II-08 / W6 | ERL: external effect reconciliation and compensation (functions) | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M25 | II-08 / W6 | Worker recovery orchestration and obstacle classifier | INTERNAL_ONLY | PASS | exists, not verified at this base |
| M26 | II-09 / W2/W6 | Decision Verification pipeline | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| M27 | II-09 / W2/W9 | Proof receipts (two ProofReceipt types) | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M28 | II-10 / W7 | AHI adaptation engine, executor and verification loop | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M29 | II-10 / W7 | AHI approval store and profile version lifecycle | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M30 | II-11 / W7 | Process pattern miner and self-healing strategy knowledge | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| M31 | II-11/II-07 / W5/W7 | Session / user memory | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M32 | II-12 / W5/W8 | RunBudget and execution budget ledger | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| M33 | II-12 / W5/W8 | Worker budget admission | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| M34 | II-12 / W4/W8 | Execution capacity admission and cancellation | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| M35 | II-12 / W5 | Model routing | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M36 | II-01/II-08 / W8 | Worker execution dispatch (persistent autonomy) | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| M37 | II-05/II-12 / W8 | Queueing and background execution | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| M38 | II-08/II-09 / W7 | Runtime Intelligence (ERI) interpretation service | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| C01 | II-01 / W2 | Accepted goal | INTERNAL_ONLY (contract PARTIAL) | FAIL | exists, not verified at this base |
| C02 | II-02 / W2/W3 | Plan proposal / revision | WIRED_TO_HOST (contract PARTIAL) | FAIL | exists, not verified at this base |
| C03 | II-04 / W2/W4 | Work assignment | WIRED_TO_HOST (contract PARTIAL) | PASS | exists, not verified at this base |
| C04 | II-05 / W4 | Collaboration envelope | NOT_FOUND (contract NOT_FOUND) | PASS | not found |
| C05 | II-01 / W2 | Progress evidence | INTERNAL_ONLY (contract PARTIAL) | PASS | exists, not verified at this base |
| C06 | II-08 / W6 | Recovery proposal | INTERNAL_ONLY (contract PARTIAL) | PASS | exists, not verified at this base |
| C07 | II-09 / W2/W6 | Verification result (three VerificationResult types) | WIRED_TO_HOST (contract PARTIAL) | PASS | exists, not verified at this base |
| C08 | II-11 / W7 | Experience record | INTERNAL_ONLY (contract PARTIAL) | PASS | exists, not verified at this base |
| C09 | II-12 / W5/W8 | Resource accounting | WIRED_TO_HOST (contract PARTIAL) | PASS | exists, not verified at this base |
| C10 | II-01..II-12 / W2/W8 | Universal Intelligence Consumption Contract (II-OPR-01) | NOT_FOUND (contract NOT_FOUND) | NOT_RUN | not found |
| W2-1 | II-01 / W2 | Admitted host / Execution entry | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W2-2 | II-02 / W2 | Planner / validator | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W2-3 | II-06 / W2 | Authorized tool path | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| W2-4 | II-09 / W2 | Canonical evidence | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W2-5 | II-09 / W2 | Minimum verification | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| W2-6 | II-08 / W2 | Durable recovery (checkpoints) | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| W3-1 | II-02 / W3 | NexusPlan / version carriers | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| W3-2 | II-03 / W3 | Cognition carriers | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| W3-3 | II-02 / W3 | Validation and lifecycle for plan revisions | NOT_FOUND | NOT_RUN | not found |
| W4-1 | II-04 / W4 | Agent assembly / catalog | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| W4-2 | II-05 / W4 | Topology submission | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| W4-3 | II-05/II-07 / W4 | Scoped context and deliberation | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W4-4 | II-12 / W4 | Parent budget, cancellation and concurrency admission | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W5-1 | II-06 / W5 | ToolRuntime owner path | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W5-2 | II-07 / W5 | UCL owner path | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| W5-3 | II-11 / W5 | Memory owner path | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W5-4 | II-12 / W5 | Model routing owner path | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W5-5 | II-12 / W5 | Aggregate reservation / settlement | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W6-1 | II-08 / W6 | Typed ERL / Self-Healing failure paths | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W6-2 | II-08 / W6 | Effect reconciliation | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W6-3 | II-09 / W6 | Decision Verification | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| W7-1 | II-10 / W7 | AHI proposal / approval / version | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W7-2 | II-11 / W7 | Memory for experience | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W7-3 | II-10 / W7 | Telemetry / signal collection | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W7-4 | II-10 / W7 | Experiment mechanisms | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W8-1 | II-12 / W8 | Multi-worker capacity | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| W8-2 | II-05/II-12 / W8 | Claim / fencing | WIRED_TO_HOST | PASS | exists, not verified at this base |
| W8-3 | II-08 / W8 | Durable stores | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| W8-4 | II-05 / W8 | Tenant boundary | INTERNAL_ONLY | PASS | exists, not verified at this base |
| W8-5 | II-01 / W8 | Autonomous Work dispatch | NO_CONSUMER_FOUND | PASS | exists, not verified at this base |
| W8-6 | II-01 / W8 | Existing host contracts | WIRED_TO_HOST | FAIL | exists, not verified at this base |
| W9-1 | II-09 / W9 | Qualification and certification mechanisms | INTERNAL_ONLY | PASS | exists, not verified at this base |
| W9-2 | II-09 / W9 | Sealed benchmark / publication authority | NOT_FOUND | NOT_RUN | not found |
| M39 | II-02/II-08 / W3/W6 | Bounded agent-step replan (decision, policy interrupt, budget) | WIRED_TO_HOST | PASS | exists, not verified at this base |
| M40 | II-10/II-11 / W7 | Agent design search (ADAS): candidate search, trials, stopping, experience, promotion and rollback | INTERNAL_ONLY | NOT_RUN | exists, not verified at this base |
| M41 | II-12 / W5/W8 | Aggregate model-usage accounting (price table, reserve, settle, durable event log) | INTERNAL_ONLY | NOT_RUN | exists, not verified at this base |
| M42 | II-11 / W7 | Trusted experience port and stores (scoped publish, retrieve, delete, legal hold, consent) | INTERNAL_ONLY | NOT_RUN | exists, not verified at this base |

## 6. Rows

Symbol classes in brackets: CARRIER/carrier = data contract or port, not used to classify an implementation. At most three direct consumers
and one shortest chain per symbol are listed (non-demo application preferred). Line numbers and chains are at this base.

### M01 - Goal contracts and Worker goal evaluation

- Pillar / wave: II-01 / W2. Owner: Autonomous Work / Execution. Cite: ARCH:101.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/contracts/autonomous_work/goal.py:47` `WorkerGoal` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/autonomous_work/serialization.py:311`
  - `intergrax/autonomous_work/goal_evaluation_service.py:65` `WorkerGoalEvaluationService` [NO_CONSUMER_FOUND]
  - `intergrax/autonomous_work/goal_evaluation_ports.py:174` `DeterministicThresholdGoalEvaluator` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 6 referencing modules): `tests/unit/autonomous_work/test_goal_evaluation_service.py`, `tests/unit/autonomous_work/test_in_memory_repository.py`, `tests/unit/autonomous_work/test_principal_binding.py`
- Result, historical @3f24b7bdbb: FAIL (92 passed, 1 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_principal_binding.py::test_worker_contracts_contain_no_permission_grant_fields` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No production composition of the evaluation service; no single-execution goal evaluation path traced.
- Base recheck: referenced files 7, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 7->7.

### M02 - NexusPlan / PlanStep / TaskPlanner

- Pillar / wave: II-02 / W2/W3. Owner: Reasoning and Cognition + Orchestration. Cite: ARCH:102.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/planning/task_planner.py:31` `NexusPlan` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/execution/application_graph_spec_to_plan.py:94`, `intergrax/runtime/nexus/planning/nexus_plan_bridge.py:164`
    - chain: `intergrax/runtime/nexus/planning/task_planner.py:75` <- `intergrax/runtime/nexus/nexus_loop.py:447` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/nexus/planning/task_planner.py:20` `PlanStep` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/execution/application_graph_spec_to_plan.py:76`, `intergrax/runtime/nexus/planning/nexus_plan_bridge.py:150`
    - chain: `intergrax/runtime/nexus/planning/task_planner.py:99` <- `intergrax/runtime/nexus/nexus_loop.py:447` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/nexus/planning/task_planner.py:43` `TaskPlanner` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py:71`, `intergrax/runtime/nexus/nexus_loop.py:447`
    - chain: `intergrax/runtime/nexus/nexus_loop.py:447` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 15 referencing modules): `tests/unit/applications/test_orchestration_wiring.py`, `tests/unit/runtime/hooks/test_tool_and_selection_hooks.py`, `tests/unit/runtime/nexus/planning/test_plan_validator.py`
- Result, historical @3f24b7bdbb: FAIL (13 passed, 2 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_tool_and_selection_hooks.py::test_graph_executor_agent_selection_hook_blocks` (pre-existing on development); `test_tool_and_selection_hooks.py::test_legal_factory_exposes_interaction_intake_route` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 3.
- Missing evidence: Second PlanStep at intergrax/supervisor/supervisor.py:29; decomposition quality on unseen objectives not measured.
- Base recheck: referenced files 10, changed 9, missing 0; class unchanged; direct consumers same modules; referencing test modules 15->25.

### M03 - LLM plan builder (function)

- Pillar / wave: II-02 / W2/W3. Owner: Reasoning and Cognition. Cite: ARCH:102.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/planning/nexus_llm_plan_builder.py:21` `build_nexus_plan_from_llm` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py:98`
    - chain: `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py:98` <- `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py:187` <- `intergrax/applications/_shared/host_orchestration_backend_spec_builder.py:167` <- `intergrax/applications/_shared/harness_host_runtime.py:673` <- `applications/attestation_demo/host/factory.py:77`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests: none selected (0 referencing modules).
- Result: NOT_RUN (no test module selected).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Two test modules now reference the builder (not run here); live-model behaviour not run.
- Base recheck: referenced files 5, changed 5, missing 0; class unchanged; direct consumers same modules; referencing test modules 0->2.

### M04 - Plan validator

- Pillar / wave: II-02 / W2/W3. Owner: Reasoning and Cognition. Cite: ARCH:102.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/planning/plan_validator.py:11` `validate_nexus_plan` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/orchestration/planning_runner.py:303`
    - chain: `intergrax/runtime/nexus/orchestration/planning_runner.py:303` <- `intergrax/runtime/nexus/nexus_loop.py:621` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (1 run of 1 referencing modules): `tests/unit/runtime/nexus/planning/test_plan_validator.py`
- Result, historical @3f24b7bdbb: PASS (2 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Validator returns issue strings; no repair loop symbol found.
- Base recheck: referenced files 7, changed 6, missing 0; class unchanged; direct consumers same modules; referencing test modules 1->2.

### M05 - Planning runner (fallback recording)

- Pillar / wave: II-02 / W2. Owner: Nexus under Execution. Cite: ARCH:102.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/orchestration/planning_runner.py:83` `NexusPlanningRunner` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/nexus_loop.py:621`
    - chain: `intergrax/runtime/nexus/nexus_loop.py:621` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (2 run of 2 referencing modules): `tests/unit/runtime/events/test_planning_decision_event_phase.py`, `tests/unit/runtime/governance/test_gr13_governance_evidence_gep_emission.py`
- Result, historical @3f24b7bdbb: FAIL (16 passed, 5 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_gr13_governance_evidence_gep_emission.py::test_gr13_agentic_tool_plan_or_access_emits_fact` (pre-existing on development); `test_gr13_governance_evidence_gep_emission.py::test_gr13_agentic_tool_invocation_policy_emits_fact` (pre-existing on development); `test_gr13_governance_evidence_gep_emission.py::test_gr13_orchestration_pre_model_emits_fact` (pre-existing on development); `test_gr13_governance_evidence_gep_emission.py::test_gr13_orchestration_tool_plan_or_access_emits_fact` (pre-existing on development); `test_gr13_governance_evidence_gep_emission.py::test_gr13_orchestration_tool_invocation_policy_emits_fact` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Fallback causes and active-execution-identity requirement not traced at runtime.
- Base recheck: referenced files 7, changed 6, missing 0; class unchanged; direct consumers same modules; referencing test modules 2->2.

### M06 - Plan revision / repair carrier and lineage

- Pillar / wave: II-02 / W3. Owner: Reasoning and Cognition. Cite: ARCH:102.
- Reachability hypothesis: **NOT_FOUND**.
- Code: NOT_FOUND.
- Search: /PlanRevision OR PlanLineage OR PlanRepair OR repair_\w*plan OR parent_plan/ over non-test .py of intergrax, agents, applications: 0 line hits.
- Tests: none selected (0 referencing modules).
- Result: NOT_RUN (no test module selected).
- Working status: **not found**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No plan revision, lineage or repair type found by name; present: replan budget counters, replan decision (M39), replan trace payloads and PLAN_UPDATED event payload PlanLifecyclePayloadV1 (runtime/events/payloads/spine_families.py:24).
- Base recheck: absence re-searched at base: no implementing symbol found.

### M07 - Non-progress / stagnation detection

- Pillar / wave: II-02 / W3/W6. Owner: Cognition / Execution (owner unresolved). Cite: ARCH:128.
- Reachability hypothesis: **NOT_FOUND**.
- Code: NOT_FOUND.
- Search: /(?i)stagnat OR non[_-]progress OR doom[_ ]loop/ over non-test .py of intergrax, agents, applications: 4 line hits.
- Tests: none selected (0 referencing modules).
- Result: NOT_RUN (no test module selected).
- Working status: **not found**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No stagnation or non-progress detector found. DeterministicThresholdGoalEvaluator only maps a supplied GoalProgressProjection status 'stalled' to PROGRESS_STALLED (goal_evaluation_ports.py:219) and has no production consumer; ToolInvocationTerminalDisposition STALLED (runtime/tools/tool_operation_recovery.py:41) is a parent-deadline disposition; AdasStopReason (agent_design_search/adaptive_stopping.py:29) stops a design search, not an execution. Other text hits are paging-cursor messages in intergrax/applications/_shared/integrations/persistence.py.
- Base recheck: absence re-searched at base: no implementing symbol found.

### M08 - Cognition plane carriers (DecisionRecord, ToolPlanDecision)

- Pillar / wave: II-03 / W3. Owner: Reasoning and Cognition. Cite: ARCH:103.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/contracts/uaep_decision_record.py:14` `DecisionRecord` [WIRED_TO_HOST]
    - consumers (3 modules): `intergrax/runtime/nexus/orchestration/planning_runner.py:338`, `intergrax/runtime/nexus/subagents/delegation_decision.py:20`, `intergrax/runtime/nexus/uaep/uaep_executor.py:697`
    - chain: `intergrax/runtime/nexus/orchestration/planning_runner.py:338` <- `intergrax/runtime/nexus/nexus_loop.py:621` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/tools/core/tool_plan_decision.py:16` `ToolPlanDecision` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/tools/tool_planning_service.py:235`
    - chain: `intergrax/runtime/nexus/tools/tool_planning_service.py:235` <- `intergrax/runtime/nexus/tools/catalog_tool_planner.py:68` <- `intergrax/applications/_shared/llm_routing_runtime_bridge.py:153` <- `intergrax/applications/_shared/runtime_config_bridge.py:252` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 11 referencing modules): `tests/unit/runtime/architecture/test_faudit_remediation.py`, `tests/unit/runtime/nexus/tools/test_parallel_batch_pattern.py`, `tests/unit/runtime/policy/test_policy_engine.py`
- Result, historical @3f24b7bdbb: FAIL (30 passed, 1 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_parallel_batch_pattern.py::test_mutating_calls_stay_serial_after_read_only_batch` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No cross-plane coordination component found; carriers only.
- Base recheck: referenced files 17, changed 11, missing 0; class unchanged; direct consumers same modules; referencing test modules 11->12.

### M09 - Agent registry and assembly validation

- Pillar / wave: II-04 / W4. Owner: Agent Contracts and Assembly. Cite: ARCH:104.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/registry/agent_registry.py:37` `AgentRegistry` [WIRED_TO_HOST]
    - consumers (4 modules): `intergrax/applications/_shared/scenario_runtime_baseline.py:182`, `intergrax/applications/_shared/scenario_runtime_profiles.py:100`, `intergrax/applications/_shared/wiring.py:533`
    - chain: `intergrax/applications/_shared/wiring.py:533` <- `intergrax/applications/_shared/registry_projection.py:466` <- `applications/governed_contractor_application/host/strict_sanctioned_external_work_registry_projection.py:132`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/registry/agent_assembly_resolver.py:134` `validate_agent_assembly` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/agents/readiness/scoreboard.py:173`, `intergrax/applications/_shared/cross_host_agent_certification.py:39`
    - chain: `intergrax/runtime/registry/agent_assembly_resolver.py:145` <- `intergrax/runtime/registry/agent_registry.py:65` <- `intergrax/applications/_shared/wiring.py:533` <- `intergrax/applications/_shared/registry_projection.py:466` <- `applications/governed_contractor_application/host/strict_sanctioned_external_work_registry_projection.py:132`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 193 referencing modules): `tests/unit/debug/test_g6_api.py`, `tests/unit/runtime/registry/test_agent_assembly_resolver.py`, `tests/unit/runtime/security/test_sec_ent.py`
- Result, historical @3f24b7bdbb: FAIL (25 passed, 1 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_g6_api.py::test_debug_api_human_response_resume` (pre-existing on development).
- Tickets mentioning a symbol: T-IGX-041-A, T-IGX-043-A, T-IGX-051-B. Qualification documents mentioning a symbol: 12.
- Missing evidence: Heterogeneous team formation not exercised.
- Base recheck: referenced files 12, changed 9, missing 0; class unchanged; direct consumers same modules; referencing test modules 203->237.

### M10 - Agent discovery / selection strategies

- Pillar / wave: II-04 / W4. Owner: Agent Distribution (supporting). Cite: ARCH:104.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/agent_distribution/agent_discovery.py:222` `StaticAgentDiscoveryStrategy` [NO_CONSUMER_FOUND]
  - `intergrax/agent_distribution/agent_selection.py:198` `AgentSelectionStrategy` [NO_CONSUMER_FOUND]
  - `intergrax/agent_distribution/agent_selection.py:209` `DeterministicIdentitySelectionStrategy` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/production_agent_capability_runtime.py:456`
    - chain: `intergrax/applications/_shared/production_agent_capability_runtime.py:456` <- `intergrax/applications/_shared/production_process_composition.py:110` <- `applications/legal_application/host/main.py:141`; apps: governed_contractor_application, legal_application, local_workspace_application, research_application
- Tests, historical (3 run of 9 referencing modules): `tests/unit/agent_distribution/test_agent_selection.py`, `tests/unit/agent_distribution/test_delegated_subtasks.py`, `tests/unit/agent_distribution/test_physical_delegation_governance_boundary.py`
- Result, historical @3f24b7bdbb: PASS (53 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 3.
- Missing evidence: No capability/cost/quality ranking selector; deterministic identity strategy only.
- Base recheck: referenced files 8, changed 3, missing 0; class unchanged; direct consumers same modules; referencing test modules 10->10.

### M11 - Delegated subtask service and its factory

- Pillar / wave: II-04/II-05 / W4. Owner: Agent Distribution / Execution. Cite: ARCH:104.
- Reachability hypothesis: **INTERNAL_ONLY**.
- Code:
  - `intergrax/agent_distribution/delegated_subtasks.py:449` `DelegatedSubtaskService` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/applications/_shared/production_agent_capability_runtime.py:302`
  - `intergrax/applications/_shared/production_agent_capability_runtime.py:288` `DelegatedSubtaskServiceFactory` [NO_CONSUMER_FOUND]
  - `intergrax/applications/_shared/production_agent_capability_runtime.py:481` `build_delegated_subtask_service_factory` [NO_CONSUMER_FOUND]
  - `intergrax/applications/_shared/production_agent_capability_runtime.py:268` `ProductionAgentCapabilityRuntime` [WIRED_TO_HOST]
    - chain: `intergrax/applications/_shared/production_agent_capability_runtime.py:460` <- `intergrax/applications/_shared/production_process_composition.py:110` <- `applications/legal_application/host/main.py:141`; apps: governed_contractor_application, legal_application, local_workspace_application, research_application
- Tests, historical (3 run of 4 referencing modules): `tests/unit/agent_distribution/test_delegated_subtasks.py`, `tests/unit/agent_distribution/test_physical_delegation_governance_boundary.py`, `tests/unit/runtime/architecture/test_npsc5d_r2_final_qualification.py`
- Result, historical @3f24b7bdbb: PASS (63 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 11.
- Missing evidence: build_delegated_subtask_service_factory has no production caller, so DelegatedSubtaskService is not composed by any host. ProductionAgentCapabilityRuntime is host-reachable but is shown as context only and does not classify this row.
- Base recheck: referenced files 7, changed 3, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### M12 - SharedTaskContext

- Pillar / wave: II-05 / W4. Owner: Orchestration / Nexus. Cite: ARCH:105.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/context/shared_task_context.py:34` `SharedTaskContext` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/agents/shared_context_bridge.py:60`
    - chain: `intergrax/runtime/nexus/context/shared_task_context.py:57` <- `intergrax/runtime/nexus/context/context_manager.py:147` <- `intergrax/runtime/execution/application_environment_context_composition.py:107` <- `intergrax/applications/_shared/host_orchestration_backend_spec_builder.py:169` <- `intergrax/applications/_shared/harness_host_runtime.py:673` <- `applications/attestation_demo/host/factory.py:77`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (1 run of 1 referencing modules): `tests/unit/runtime/nexus/context/test_shared_task_context.py`
- Result, historical @3f24b7bdbb: PASS (6 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Typed question/answer/critique messages not present on this carrier.
- Base recheck: referenced files 8, changed 6, missing 0; class unchanged; direct consumers same modules; referencing test modules 1->1.

### M13 - HandoffCoordinator and graph executor

- Pillar / wave: II-05 / W4. Owner: Orchestration / Nexus. Cite: ARCH:105.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/handoff/coordinator.py:29` `HandoffCoordinator` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/execution/graph_executor.py:284`
    - chain: `intergrax/runtime/nexus/execution/graph_executor.py:284` <- `intergrax/runtime/nexus/nexus_loop.py:463` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/nexus/execution/graph_executor.py:229` `GraphExecutor` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/nexus/execution/__init__.py:30`, `intergrax/runtime/nexus/nexus_loop.py:463`
    - chain: `intergrax/runtime/nexus/nexus_loop.py:463` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 28 referencing modules): `tests/unit/runtime/execution/test_ue_11e_retry_recovery.py`, `tests/unit/runtime/hooks/test_tool_and_selection_hooks.py`, `tests/unit/runtime/nexus/handoff/test_handoff_coordinator.py`
- Result, historical @3f24b7bdbb: FAIL (8 passed, 2 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_tool_and_selection_hooks.py::test_graph_executor_agent_selection_hook_blocks` (pre-existing on development); `test_tool_and_selection_hooks.py::test_legal_factory_exposes_interaction_intake_route` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 20.
- Missing evidence: Parallelism is process-local; distributed proof absent.
- Base recheck: referenced files 10, changed 7, missing 0; class unchanged; direct consumers same modules; referencing test modules 28->34.

### M14 - Council deliberation and disagreement artifacts

- Pillar / wave: II-05/II-09 / W4. Owner: Decision System / Decision Deliberation. Cite: ARCH:105.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/runtime/execution/council_deliberation.py:354` `execute_council_deliberation` [NO_CONSUMER_FOUND]
  - `intergrax/contracts/decision_disagreement.py:288` `DecisionDisagreementArtifact` [NO_CONSUMER_FOUND]
- Tests, historical (2 run of 2 referencing modules): `tests/unit/contracts/test_decision_disagreement.py`, `tests/unit/runtime/execution/test_council_deliberation.py`
- Result, historical @3f24b7bdbb: PASS (54 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 1.
- Missing evidence: No production caller of execute_council_deliberation found.
- Base recheck: referenced files 4, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 3->3.

### M15 - ToolContract and ToolRegistry

- Pillar / wave: II-06 / W5. Owner: Tools. Cite: ARCH:106.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/tools/core/contracts.py:65` `ToolContract` [WIRED_TO_HOST]
    - consumers (54 modules): `intergrax/runtime/token_optimization/llm_router.py:323`, `intergrax/tools/examples/custom_echo/plugin.py:28`, `intergrax/tools/exporters/mcp.py:39`
    - chain: `intergrax/tools/exporters/mcp.py:39` <- `intergrax/applications/_shared/mcp_catalog_tools.py:76` <- `intergrax/applications/_shared/mcp_server_engine.py:351` <- `intergrax/applications/_shared/mcp_application_server.py:126` <- `applications/dispute_sim_application/mcp/server.py:29`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/tools/registry/runtime.py:28` `ToolRegistry` [WIRED_TO_HOST]
    - consumers (19 modules): `applications/dispute_sim_application/mcp/server.py:28`, `applications/governed_contractor_application/mcp/server.py:28`, `applications/intergrax_assistant_application/mcp/server.py:28`
    - chain: `applications/dispute_sim_application/mcp/server.py:28`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 158 referencing modules): `tests/unit/applications/test_mcp_server_engine.py`, `tests/unit/runtime/tools/test_scope_policy.py`, `tests/unit/tools/test_external_tool_plugin.py`
- Result, historical @3f24b7bdbb: FAIL (3 passed, 1 failed, 1 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_mcp_server_engine.py` (environment); `test_external_tool_plugin.py::test_external_side_effect_plugin_requires_enforcing_authorization` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 28.
- Missing evidence: Second ToolRegistry at intergrax/tools/tools_base.py:110; actual admitted tool set per host not enumerated.
- Base recheck: referenced files 14, changed 9, missing 0; class unchanged; direct consumers same modules; referencing test modules 178->203.

### M16 - ToolRuntime (tool execution owner)

- Pillar / wave: II-06 / W2/W5. Owner: ToolRuntime. Cite: ARCH:106.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/tools/tool_runtime.py:124` `ToolRuntime` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/tools/tool_gateway.py:186`
    - chain: `intergrax/runtime/nexus/tools/tool_gateway.py:186` <- `intergrax/runtime/nexus/tools/uaep_tool_gateway.py:75` <- `intergrax/runtime/nexus/uaep/uaep_executor.py:450` <- `intergrax/runtime/nexus/nexus_loop.py:421` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 8 referencing modules): `tests/unit/runtime/nexus/tools/test_tool_gateway.py`, `tests/unit/runtime/nexus/tools/test_tool_runtime_catalog_dispatch.py`, `tests/unit/runtime/nexus/tools/test_tool_runtime_scope_provenance.py`
- Result, historical @3f24b7bdbb: PASS (11 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: T-IGX-035-F. Qualification documents mentioning a symbol: 62.
- Missing evidence: Result postcondition checking / result critic not found.
- Base recheck: referenced files 11, changed 10, missing 0; class unchanged; direct consumers same modules; referencing test modules 9->11.

### M17 - Catalog tool planner and hierarchical selection

- Pillar / wave: II-06 / W5. Owner: Tool cognition. Cite: ARCH:106.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/tools/catalog_tool_planner.py:30` `CatalogToolPlanner` [WIRED_TO_HOST]
    - consumers (3 modules): `intergrax/applications/_shared/llm_routing_runtime_bridge.py:153`, `intergrax/runtime/nexus/context/routing_snapshot_sync.py:61`, `intergrax/runtime/nexus/tools/planner_bootstrap.py:36`
    - chain: `intergrax/applications/_shared/llm_routing_runtime_bridge.py:153` <- `intergrax/applications/_shared/runtime_config_bridge.py:252` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/nexus/tools/tool_selection.py:143` `HierarchicalToolSelectionStrategy` [WIRED_TO_HOST]
    - chain: `intergrax/runtime/nexus/tools/tool_selection.py:265` <- `intergrax/runtime/nexus/tools/plan_context_invocation.py:421` <- `intergrax/runtime/nexus/tools/tool_runtime.py:253` <- `intergrax/runtime/nexus/tools/tool_gateway.py:186` <- `intergrax/runtime/nexus/tools/uaep_tool_gateway.py:75` <- `intergrax/runtime/nexus/uaep/uaep_executor.py:450` <- `intergrax/runtime/nexus/nexus_loop.py:421` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 4 referencing modules): `tests/unit/runtime/nexus/tools/test_hierarchical_tool_selector.py`, `tests/unit/runtime/tools/test_catalog_tool_planner.py`, `tests/unit/runtime/tools/test_tool_engine_bootstrap.py`
- Result, historical @3f24b7bdbb: PASS (16 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Selection accuracy on distractor sets not measured.
- Base recheck: referenced files 20, changed 14, missing 0; class unchanged; direct consumers same modules; referencing test modules 4->4.

### M18 - Tool result critic / postcondition verification

- Pillar / wave: II-06 / W5. Owner: Tools (owner to confirm). Cite: ARCH:106.
- Reachability hypothesis: **NOT_FOUND**.
- Code: NOT_FOUND.
- Search: /ResultCritic OR result_critic OR PostCondition OR postcondition_verif/ over non-test .py of intergrax, agents, applications: 0 line hits.
- Tests: none selected (0 referencing modules).
- Result: NOT_RUN (no test module selected).
- Working status: **not found**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No result critic or postcondition component found by symbol name or text.
- Base recheck: absence re-searched at base: no implementing symbol found.

### M19 - Capability catalog

- Pillar / wave: II-06/II-04 / W4/W5. Owner: Capability Catalog. Cite: ARCH:104.
- Reachability hypothesis: **INTERNAL_ONLY**.
- Code:
  - `intergrax/capability_catalog/snapshot.py:25` `CapabilityCatalogSnapshot` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/capability_catalog/federation.py:123`
  - `intergrax/autonomous_work/capability_catalog_discovery_adapters.py:134` `CapabilityCatalogGovernedDiscoveryService` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 9 referencing modules): `tests/unit/autonomous_work/test_capability_catalog_discovery_adapters.py`, `tests/unit/capability_catalog/test_discovery.py`, `tests/unit/capability_catalog/test_work_stage_discovery.py`
- Result, historical @3f24b7bdbb: PASS (51 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Catalog content actually admitted by hosts not asserted.
- Base recheck: referenced files 6, changed 2, missing 0; class unchanged; direct consumers same modules; referencing test modules 12->12.

### M20 - Context engine (Nexus) and ContextOrchestrator

- Pillar / wave: II-07 / W5. Owner: Context Engineering. Cite: ARCH:107.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/context/context_engine.py:126` `DefaultNexusContextEngine` [WIRED_TO_HOST]
    - consumers (3 modules): `intergrax/runtime/execution/application_environment_context_composition.py:71`, `intergrax/runtime/nexus/context/codebase_engine.py:47`, `intergrax/runtime/nexus/context/preset_engines.py:75`
    - chain: `intergrax/runtime/execution/application_environment_context_composition.py:71` <- `intergrax/applications/_shared/context_wiring.py:185` <- `intergrax/applications/_shared/context_wiring.py:177` <- `intergrax/applications/_shared/runtime_config_bridge.py:194` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/context/orchestrator.py:20` `ContextOrchestrator` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/execution/application_environment_context_composition.py:81`
    - chain: `intergrax/runtime/execution/application_environment_context_composition.py:81` <- `intergrax/runtime/execution/application_environment_context_composition.py:106` <- `intergrax/applications/_shared/host_orchestration_backend_spec_builder.py:169` <- `intergrax/applications/_shared/harness_host_runtime.py:673` <- `applications/attestation_demo/host/factory.py:77`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 25 referencing modules): `tests/unit/context/test_ce_s6_s12_modules.py`, `tests/unit/context/test_legacy_bridge_providers.py`, `tests/unit/runtime/nexus/context/test_context_manager_engine.py`
- Result, historical @3f24b7bdbb: PASS (49 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 3.
- Missing evidence: Evidence recovery after compaction not measured.
- Base recheck: referenced files 11, changed 5, missing 0; class unchanged; direct consumers same modules; referencing test modules 26->38.

### M21 - Context compaction strategies

- Pillar / wave: II-07 / W5. Owner: Context Engineering. Cite: ARCH:107.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/context/budget/compaction.py:57` `DeterministicTailCompactionStrategy` [NO_CONSUMER_FOUND]
  - `intergrax/context/budget/compaction.py:45` `NoOpContextCompactionStrategy` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/context/registry.py:248`
    - chain: `intergrax/context/registry.py:248` <- `intergrax/runtime/nexus/context/context_engine.py:141` <- `intergrax/runtime/execution/application_environment_context_composition.py:71` <- `intergrax/applications/_shared/context_wiring.py:185` <- `intergrax/applications/_shared/context_wiring.py:177` <- `intergrax/applications/_shared/runtime_config_bridge.py:194` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 4 referencing modules): `tests/qualification/ce_02/test_ce_02_gates.py`, `tests/qualification/pdc_x/xd/test_xd_09_artifacts_context.py`, `tests/qualification/plug_03/test_plug_03_gates.py`
- Result, historical @3f24b7bdbb: PASS (41 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Evidence-preserving (semantic) compaction not found; tail truncation and no-op only by name.
- Base recheck: referenced files 10, changed 8, missing 0; class unchanged; direct consumers same modules; referencing test modules 4->4.

### M22 - Unified Context Lifecycle: optimization artifact repositories and reference reader

- Pillar / wave: II-07 / W5. Owner: UCL. Cite: ARCH:107.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/runtime/context_lifecycle/sqlite_repository.py:127` `SQLiteOptimizationArtifactRepository` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/context_lifecycle/in_memory_repository.py:119` `InMemoryOptimizationArtifactRepository` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/context_lifecycle/default_ucl_reference_reader.py:108` `DefaultUclReferenceReader` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 18 referencing modules): `tests/unit/ucl/test_ucl_mp5f_b3_ucl_reference_read.py`, `tests/unit/ucl/test_ucl_mp5f_b3b_c1_resource_scoped_reference_read.py`, `tests/unit/ucl/test_ucl_mp5f_b3b_workspace_scoped_reference_read.py`
- Result, historical @3f24b7bdbb: PASS (62 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 4.
- Missing evidence: No UCL runtime facade found; durable-compaction activation path not traced.
- Base recheck: referenced files 6, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 19->20.

### M23 - Self-Healing decision engine and governed orchestrators

- Pillar / wave: II-08 / W6. Owner: Self-Healing. Cite: ARCH:108.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/runtime/self_healing/decision_engine.py:21` `SelfHealingDecisionEngine` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/self_healing/orchestrator.py:41` `GovernedSelfHealingOrchestrator` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/self_healing/workflow/orchestrator.py:51` `SelfHealingWorkflowOrchestrator` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 5 referencing modules): `tests/unit/runtime/self_healing/test_autonomous_enterprise_self_healing_orchestration_r2_q.py`, `tests/unit/runtime/self_healing/test_autonomous_enterprise_self_healing_orchestration_r3_q.py`, `tests/unit/runtime/self_healing/test_autonomous_enterprise_self_healing_strategy_r1_q.py`
- Result, historical @3f24b7bdbb: PASS (33 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No host composition found; recovery behaviour with injected faults not run end to end.
- Base recheck: referenced files 6, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### M24 - ERL: external effect reconciliation and compensation (functions)

- Pillar / wave: II-08 / W6. Owner: ERL / Execution. Cite: ARCH:108.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/enterprise_reliability/reconciliation_orchestration.py:84` `plan_external_effect_reconciliation` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:132`
    - chain: `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:132` <- `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:80` <- `applications/governed_contractor_application/host/provider_invocation_reconciliation.py:117`; apps: governed_contractor_application
  - `intergrax/runtime/enterprise_reliability/reconciliation_execution.py:53` `execute_external_effect_reconciliation_probe` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:179`
    - chain: `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:179` <- `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:80` <- `applications/governed_contractor_application/host/provider_invocation_reconciliation.py:117`; apps: governed_contractor_application
  - `intergrax/runtime/enterprise_reliability/compensation_execution.py:74` `execute_external_effect_compensation` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 5 referencing modules): `tests/unit/platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/test_reconciliation_plugin_integration.py`, `tests/unit/runtime/enterprise_reliability/test_compensation_execution.py`, `tests/unit/runtime/enterprise_reliability/test_reconciliation_execution.py`
- Result, historical @3f24b7bdbb: PASS (19 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No production caller chain to a host; crash-after-uncertain-effect trial not run.
- Base recheck: referenced files 8, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### M25 - Worker recovery orchestration and obstacle classifier

- Pillar / wave: II-08 / W6. Owner: Autonomous Work. Cite: ARCH:108.
- Reachability hypothesis: **INTERNAL_ONLY**.
- Code:
  - `intergrax/autonomous_work/worker_recovery_orchestration_service.py:127` `WorkerRecoveryOrchestrationService` [NO_CONSUMER_FOUND]
  - `intergrax/autonomous_work/worker_obstacle_classifier.py:45` `CanonicalWorkerObstacleClassifier` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/autonomous_work/worker_recovery_decision_service.py:62`
- Tests, historical (3 run of 5 referencing modules): `tests/unit/autonomous_work/test_worker_obstacle_recovery.py`, `tests/unit/autonomous_work/test_worker_recovery_orchestration.py`, `tests/unit/autonomous_work/test_worker_recovery_orchestration_architecture_gates.py`
- Result, historical @3f24b7bdbb: PASS (68 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Replan port defaults to UnavailableWorkerRecoveryReplanPort (worker_recovery_orchestration_service.py:161); no other implementation of WorkerRecoveryReplanPort was identified.
- Base recheck: referenced files 6, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### M26 - Decision Verification pipeline

- Pillar / wave: II-09 / W2/W6. Owner: Decision Verification. Cite: ARCH:109.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/contracts/decision_flow_gate.py:67` `DecisionVerificationPipelinePort` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/decision_verification_composition.py:181` `build_decision_verification_pipeline` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/decision_verification_stages/domain.py:50` `IndependentDomainVerificationStage` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 4 referencing modules): `tests/unit/runtime/decision_verification_stages/test_domain_stage.py`, `tests/unit/runtime/decision_verification_stages/test_full_pipeline_integration.py`, `tests/unit/runtime/test_decision_verification_composition.py`
- Result, historical @3f24b7bdbb: PASS (41 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Goal-level outcome and completeness verification not found.
- Base recheck: referenced files 6, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### M27 - Proof receipts (two ProofReceipt types)

- Pillar / wave: II-09 / W2/W9. Owner: Canonical execution records / Proofs. Cite: ARCH:109.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/contracts/execution_evidence/receipt.py:26` `ProofReceipt` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/execution_evidence/compose.py:224`
    - chain: `intergrax/contracts/execution_evidence/receipt.py:91` <- `applications/governed_contractor_application/host/sqlite_governed_external_work_host_store_bundle.py:540`; apps: governed_contractor_application
  - `intergrax/proofs/receipts/contracts.py:30` `ProofReceipt` [WIRED_TO_HOST]
    - consumers (8 modules): `applications/local_workspace_application/scripts/run-lkw-background-task-proof.py:90`, `applications/local_workspace_application/scripts/run-lkw-file-watcher-e2e-proof.py:1078`, `applications/local_workspace_application/scripts/run-lkw-hosting-proof.py:143`
    - chain: `applications/local_workspace_application/scripts/run-lkw-background-task-proof.py:90`; apps: local_workspace_application
  - `intergrax/proofs/receipts/store.py:19` `ProofReceiptStore` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/proofs/receipts/recording.py:35`
    - chain: `intergrax/proofs/receipts/recording.py:35` <- `applications/local_workspace_application/scripts/run-lkw-background-task-proof.py:174`; apps: local_workspace_application
- Tests, historical (3 run of 6 referencing modules): `tests/unit/contracts/test_collaborative_work_artifacts.py`, `tests/unit/proofs/receipts/test_proof_receipt_recording.py`, `tests/unit/proofs/receipts/test_proof_receipts_contract.py`
- Result, historical @3f24b7bdbb: PASS (67 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: T-IGX-083-A. Qualification documents mentioning a symbol: 22.
- Missing evidence: Duplicate ProofReceipt types; relation between them not documented here.
- Base recheck: referenced files 13, changed 2, missing 0; class unchanged; direct consumers same modules; referencing test modules 7->8.

### M28 - AHI adaptation engine, executor and verification loop

- Pillar / wave: II-10 / W7. Owner: AHI. Cite: ARCH:110.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/adaptive/adaptation_engine.py:27` `AdaptationEngine` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/adaptive/adaptation_executor.py:88` `AdaptationExecutor` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/adaptive_wiring.py:97`
    - chain: `intergrax/applications/_shared/adaptive_wiring.py:97` <- `intergrax/applications/_shared/runtime_config_bridge.py:208` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: governed_contractor_application
  - `intergrax/runtime/adaptive/verification_loop.py:38` `VerificationLoop` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 10 referencing modules): `tests/unit/runtime/adaptive/test_ahi_control_plane_governance.py`, `tests/unit/runtime/adaptive/test_package_imports.py`, `tests/unit/runtime/adaptive/test_verification_loop_wave5.py`
- Result, historical @3f24b7bdbb: PASS (44 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: AdaptationEngine and VerificationLoop have no production consumer; end-to-end proposal-to-rollback not run in a host. Since the prior pin: runtime/adaptive/promotion_authority.py and a LAB design-search promotion path (M40).
- Base recheck: referenced files 9, changed 6, missing 0; class unchanged; direct consumers same modules; referencing test modules 10->15.

### M29 - AHI approval store and profile version lifecycle

- Pillar / wave: II-10 / W7. Owner: AHI. Cite: ARCH:110.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/adaptive/policy_learning_approval.py:29` `InMemoryPolicyLearningApprovalStore` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/adaptive_wiring.py:95`
    - chain: `intergrax/applications/_shared/adaptive_wiring.py:95` <- `intergrax/applications/_shared/runtime_config_bridge.py:208` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: governed_contractor_application
  - `intergrax/runtime/adaptive/profile_lifecycle.py:41` `ProfileVersionLifecycleManager` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/applications/_shared/adaptive_wiring.py:94`, `intergrax/runtime/adaptive/agent_design_search/promotion_bridge.py:602`
    - chain: `intergrax/applications/_shared/adaptive_wiring.py:94` <- `intergrax/applications/_shared/runtime_config_bridge.py:208` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: governed_contractor_application
  - `intergrax/runtime/adaptive/policy_learning_engine.py:20` `PolicyLearningEngine` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 7 referencing modules): `tests/unit/runtime/adaptive/test_adaptation_engine_wave2.py`, `tests/unit/runtime/adaptive/test_adaptive_apply_wave4.py`, `tests/unit/runtime/adaptive/test_ahi_control_plane_governance.py`
- Result, historical @3f24b7bdbb: PASS (48 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Policy-learning approval store is in memory only (wired at intergrax/applications/_shared/adaptive_wiring.py:95); approvals do not survive restart; no SQLite implementation of PolicyLearningApprovalStore found. SQLitePromotionApprovalStore (M40) and SQLiteStageApprovalStore (runtime/governance) are different contracts.
- Base recheck: referenced files 9, changed 7, missing 0; class unchanged; direct consumers changed: ProfileVersionLifecycleManager; referencing test modules 7->13.

### M30 - Process pattern miner and self-healing strategy knowledge

- Pillar / wave: II-11 / W7. Owner: AHI / Self-Healing. Cite: ARCH:111.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/runtime/adaptive/process_pattern_miner.py:39` `ProcessPatternMiner` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/self_healing/knowledge_evolution/service.py:50` `StrategyKnowledgeEvolutionService` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/self_healing/performance_memory/in_memory_repository.py:15` `InMemoryStrategyPerformanceMemoryRepository` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 9 referencing modules): `tests/unit/runtime/adaptive/test_package_imports.py`, `tests/unit/runtime/self_healing/test_strategy_contextual_knowledge_r5_5.py`, `tests/unit/runtime/self_healing/test_strategy_knowledge_evolution_r5_4.py`
- Result, historical @3f24b7bdbb: PASS (28 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Experience reuse into planning not found; performance memory repository is in-memory only in the files searched. Since the prior pin: scoped trusted experience port (M42) and design-search experience recall (M40), LAB composition only; no reuse in host planning found.
- Base recheck: referenced files 6, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 9->9.

### M31 - Session / user memory

- Pillar / wave: II-11/II-07 / W5/W7. Owner: Memory. Cite: ARCH:111.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/session/session_manager.py:44` `SessionManager` [WIRED_TO_HOST]
    - consumers (6 modules): `intergrax/applications/_shared/environment_wiring.py:503`, `intergrax/applications/_shared/memory_wiring.py:650`, `intergrax/runtime/execution/agent_in_memory_session_factory.py:12`
    - chain: `intergrax/applications/_shared/environment_wiring.py:503` <- `applications/attestation_demo/host/wiring.py:27`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/memory/user_profile_manager.py:58` `UserProfileManager` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/memory_vector_wiring.py:283`
    - chain: `intergrax/applications/_shared/memory_vector_wiring.py:283` <- `intergrax/applications/_shared/environment_wiring.py:516` <- `applications/attestation_demo/host/wiring.py:27`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/user_profile/session_memory_consolidation_service.py:73` `SessionMemoryConsolidationService` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 43 referencing modules): `tests/unit/memory/strategies/test_mem_ent4_session_consolidation_strategies.py`, `tests/unit/memory/test_mem_ent11_platform_boundaries.py`, `tests/unit/runtime/nexus/session/test_session_manager_ltm_recall_plane.py`
- Result, historical @3f24b7bdbb: PASS (29 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 5.
- Missing evidence: Task-class experience retrieval is a different concern and is not covered by session memory. Since the prior pin: trusted experience store and consent registry (M42), separate from session/user memory.
- Base recheck: referenced files 11, changed 4, missing 0; class unchanged; direct consumers same modules; referencing test modules 49->49.

### M32 - RunBudget and execution budget ledger

- Pillar / wave: II-12 / W5/W8. Owner: Budget subsystem. Cite: ARCH:112.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/contracts/run_budget.py:20` `RunBudget` [WIRED_TO_HOST]
    - consumers (16 modules): `intergrax/applications/_shared/cost_runtime_bridge.py:72`, `intergrax/runtime/adaptive/agent_design_search/search_policy.py:182`, `intergrax/runtime/adaptive/agent_design_search/trials.py:281`
    - chain: `intergrax/runtime/execution/host_runtime_config.py:526` <- `intergrax/applications/_shared/runtime_config_bridge.py:137` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/execution/budget/ledger.py:105` `RunBudgetExecutionBudgetLedgerFactory` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/execution/runtime.py:314`
    - chain: `intergrax/runtime/execution/runtime.py:314` <- `intergrax/runtime/execution/host_task.py:609` <- `intergrax/runtime/execution/nexus_host_execution.py:58` <- `intergrax/debug/app.py:117` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/execution/budget/ledger.py:155` `InMemoryExecutionBudgetLedger` [WIRED_TO_HOST]
    - chain: `intergrax/runtime/execution/budget/ledger.py:87` <- `intergrax/applications/_shared/production_catalog_tool_child_execution_wiring.py:57` <- `intergrax/applications/_shared/mcp_server_engine.py:334` <- `intergrax/applications/_shared/mcp_application_server.py:126` <- `applications/dispute_sim_application/mcp/server.py:29`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/execution/budget/persistence.py:426` `DurableExecutionBudgetLedger` [WIRED_TO_HOST]
    - chain: `intergrax/runtime/execution/budget/persistence.py:579` <- `intergrax/runtime/execution/budget/persistence.py:662` <- `intergrax/runtime/execution/worker_host_task_execution_composition.py:86` <- `intergrax/runtime/task/nexus_worker_execution.py:144` <- `intergrax/runtime/task/worker_bootstrap.py:123` <- `intergrax/runtime/task/worker_bootstrap.py:248` <- `intergrax/applications/_shared/queue_worker_wiring.py:250` <- `applications/dispute_sim_application/host/factory.py:163`; apps: dispute_sim_application, legal_application
  - `intergrax/runtime/execution/budget/call_bound.py:163` `CallAdmission` [WIRED_TO_HOST]
    - chain: `intergrax/runtime/execution/budget/call_bound.py:346` <- `intergrax/runtime/execution/budget/call_bound.py:365` <- `intergrax/llm_adapters/base/base_llm_adapter.py:188` <- `intergrax/llm_adapters/base/base_llm_adapter.py:232` <- `intergrax/llm_adapters/providers/native_ollama_adapter.py:79` <- `applications/local_workspace_application/model_runtime_proof/health.py:144`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 79 referencing modules): `tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py`, `tests/unit/runtime/execution/test_ue_11d_parallel_root_isolation.py`, `tests/unit/tools/providers/cost/test_cost_tools.py`
- Result, historical @3f24b7bdbb: FAIL (394 passed, 4 failed, 0 errors, 5 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_q07_cross_tenant_adversarial_isolation` (pre-existing on development); `test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_q13_crash_window_no_second_resume` (pre-existing on development); `test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_q35_custom_provider_usable_with_scheduler` (pre-existing on development); `test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_r1_q18_custom_provider_scheduler_execution_still_works` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 10.
- Missing evidence: In-memory and durable ledgers; per-call token admission (admit_call, runtime/execution/budget/call_bound.py:349) is now called by BaseLLMAdapter. Behaviour under concurrency and child budgets not run at this base. Separate aggregate accounting owner: M41.
- Base recheck: referenced files 25, changed 17, missing 0; class unchanged; direct consumers changed: RunBudget; referencing test modules 85->106.

### M33 - Worker budget admission

- Pillar / wave: II-12 / W5/W8. Owner: Autonomous Work. Cite: ARCH:112.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/contracts/autonomous_work/worker_budget_accounting.py:78` `WorkerBudgetPolicy` [INTERNAL_ONLY]
  - `intergrax/autonomous_work/worker_budget_admission.py:49` `WorkerBudgetAdmissionService` [NO_CONSUMER_FOUND]
- Tests, historical (1 run of 2 referencing modules): `tests/unit/autonomous_work/test_worker_budget_accounting.py`
- Result, historical @3f24b7bdbb: PASS (17 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No production composition of the admission service. Unchanged at this base.
- Base recheck: referenced files 4, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 2->2.

### M34 - Execution capacity admission and cancellation

- Pillar / wave: II-12 / W4/W8. Owner: Capacity / Execution. Cite: ARCH:112.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/execution/local_execution_capacity_admission.py:93` `LocalExecutionCapacityAdmission` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/cancellation/coordinator.py:29` `CancellationCoordinator` [WIRED_TO_HOST]
    - consumers (8 modules): `intergrax/applications/_shared/mcp_catalog_invocation_bridge.py:361`, `intergrax/applications/_shared/task_control.py:97`, `intergrax/runtime/cancellation/runtime_execution_cancellation_view.py:28`
    - chain: `intergrax/applications/_shared/task_control.py:174` <- `intergrax/applications/_shared/harness_task_routes.py:227` <- `intergrax/applications/_shared/task_control_wiring.py:139` <- `applications/attestation_demo/host/factory.py:137`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 26 referencing modules): `tests/unit/applications/test_mcp_rc_audit_corrections.py`, `tests/unit/runtime/architecture/test_ee_b2_compound_failure.py`, `tests/unit/runtime/task/test_active_task_registry.py`
- Result, historical @3f24b7bdbb: FAIL (21 passed, 0 failed, 1 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_mcp_rc_audit_corrections.py` (environment).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 24.
- Missing evidence: Only a process-local capacity admission implementation was located.
- Base recheck: referenced files 10, changed 7, missing 0; class unchanged; direct consumers same modules; referencing test modules 27->31.

### M35 - Model routing

- Pillar / wave: II-12 / W5. Owner: Routing / integration owners. Cite: ARCH:112.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/llm_adapters/registry/model_router.py:27` `ModelRouter` [WIRED_TO_HOST]
    - consumers (3 modules): `intergrax/applications/_shared/llm_routing_wiring.py:124`, `intergrax/llm_adapters/registry/profile.py:61`, `intergrax/runtime/wiring/llm_resolver.py:204`
    - chain: `intergrax/applications/_shared/llm_routing_wiring.py:124` <- `intergrax/applications/_shared/llm_resolver.py:46` <- `intergrax/applications/_shared/llm_resolver.py:223` <- `applications/local_workspace_application/host/agent_factories.py:74`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/applications/_shared/llm_routing_wiring.py:32` `LiveModelRoutingWiring` [WIRED_TO_HOST]
    - chain: `intergrax/applications/_shared/llm_routing_wiring.py:100` <- `intergrax/applications/_shared/llm_resolver.py:46` <- `intergrax/applications/_shared/llm_resolver.py:223` <- `applications/local_workspace_application/host/agent_factories.py:74`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 5 referencing modules): `tests/unit/architecture/test_ebh_2e_r6_typed_composition_routing_contract_closure.py`, `tests/unit/llm_adapters/test_model_router.py`, `tests/unit/runtime/architecture/test_faudit_remediation.py`
- Result, historical @3f24b7bdbb: PASS (29 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 1.
- Missing evidence: Router resolves an ordered profile list; task-complexity based routing quality not shown. AdasResourceRecommendation (agent_design_search/resource_economics.py) recommends for design search only; not consumed by ModelRouter.
- Base recheck: referenced files 9, changed 2, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### M36 - Worker execution dispatch (persistent autonomy)

- Pillar / wave: II-01/II-08 / W8. Owner: Autonomous Work. Cite: ARCH:113.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/autonomous_work/worker_execution_dispatch.py:80` `WorkerExecutionDispatchService` [NO_CONSUMER_FOUND]
- Tests, historical (2 run of 2 referencing modules): `tests/unit/autonomous_work/test_aw_7c_p4_scoped_adaptive_integration_execution.py`, `tests/unit/autonomous_work/test_worker_execution_dispatch.py`
- Result, historical @3f24b7bdbb: PASS (32 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 2.
- Missing evidence: No production composition of the dispatch service.
- Base recheck: referenced files 3, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 2->2.

### M37 - Queueing and background execution

- Pillar / wave: II-05/II-12 / W8. Owner: Background Tasks / Capacity. Cite: ARCH:114.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/queueing/providers/document_store/document_store_task_queue.py:320` `DocumentStoreTaskQueue` [WIRED_TO_HOST]
    - consumers (4 modules): `applications/local_workspace_application/workspaces/connected_source_sync_enqueue.py:95`, `applications/local_workspace_application/workspaces/sync_runtime.py:204`, `intergrax/applications/_shared/queue_worker_wiring.py:217`
    - chain: `applications/local_workspace_application/workspaces/connected_source_sync_enqueue.py:95`; apps: dispute_sim_application, legal_application, local_workspace_application
  - `intergrax/applications/_shared/queue_worker_wiring.py:55` `QueueWorkerWiring` [WIRED_TO_HOST]
    - chain: `intergrax/applications/_shared/queue_worker_wiring.py:77` <- `intergrax/applications/_shared/queue_worker_wiring.py:164` <- `applications/dispute_sim_application/host/factory.py:163`; apps: dispute_sim_application, legal_application
  - `intergrax/background_tasks/active_work.py:39` `BackgroundActiveWorkController` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/queue_active_work.py:33`
    - chain: `intergrax/applications/_shared/queue_active_work.py:33` <- `intergrax/applications/_shared/queue_active_work.py:52` <- `applications/local_workspace_application/hosting/foreground.py:79`; apps: legal_application, local_workspace_application, research_application
- Tests, historical (3 run of 30 referencing modules): `applications/legal_application/tests/host/test_legal_queue_worker_wiring.py`, `tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py`, `tests/unit/queueing/test_document_store_task_queue.py`
- Result, historical @3f24b7bdbb: FAIL (34 passed, 3 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_legal_queue_worker_wiring.py::test_legal_backend_builds_with_queue_worker_disabled` (pre-existing on development); `test_legal_queue_worker_wiring.py::test_legal_backend_builds_with_queue_worker_and_platform_storage` (pre-existing on development); `test_legal_queue_worker_wiring.py::test_legal_backend_queue_worker_fails_closed_without_platform_storage` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 5.
- Missing evidence: BackgroundActiveWorkController is now composed by intergrax/applications/_shared/queue_active_work.py and reaches a host statically; drain behaviour not run.
- Base recheck: referenced files 10, changed 9, missing 0; class BackgroundActiveWorkController NO_CONSUMER_FOUND->WIRED_TO_HOST; direct consumers changed: BackgroundActiveWorkController; referencing test modules 35->50.

### M38 - Runtime Intelligence (ERI) interpretation service

- Pillar / wave: II-08/II-09 / W7. Owner: ERI / Diagnostics. Cite: ARCH:515.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/runtime/runtime_intelligence/service.py:38` `RuntimeIntelligenceService` [NO_CONSUMER_FOUND]
- Tests, historical (1 run of 1 referencing modules): `tests/unit/runtime/runtime_intelligence/test_w6_e_runtime_intelligence_integration_boundary.py`
- Result, historical @3f24b7bdbb: PASS (11 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 1.
- Missing evidence: No production composition found.
- Base recheck: referenced files 2, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 1->1.

### C01 - Accepted goal

- Pillar / wave: II-01 / W2. Owner: Execution / Cognition. Cite: ARCH:527.
- Reachability hypothesis: **INTERNAL_ONLY**; contract status **PARTIAL**.
- Code:
  - `intergrax/contracts/autonomous_work/goal.py:47` `WorkerGoal` [carrier INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/autonomous_work/serialization.py:311`
- Search: /class AcceptedGoal OR class GoalRevision OR class GoalSpec/ over non-test .py of intergrax, agents, applications: 0 line hits.
- Tests, historical (3 run of 4 referencing modules): `tests/unit/autonomous_work/test_in_memory_repository.py`, `tests/unit/autonomous_work/test_principal_binding.py`, `tests/unit/contracts/test_autonomous_work_core_contracts.py`
- Result, historical @3f24b7bdbb: FAIL (105 passed, 1 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_principal_binding.py::test_worker_contracts_contain_no_permission_grant_fields` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No single-execution accepted-goal revision type; WorkerGoal is a durable Worker goal.
- Base recheck: referenced files 5, changed 2, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### C02 - Plan proposal / revision

- Pillar / wave: II-02 / W2/W3. Owner: Reasoning and Cognition. Cite: ARCH:528.
- Reachability hypothesis: **WIRED_TO_HOST**; contract status **PARTIAL**.
- Code:
  - `intergrax/runtime/nexus/planning/task_planner.py:31` `NexusPlan` [carrier WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/execution/application_graph_spec_to_plan.py:94`, `intergrax/runtime/nexus/planning/nexus_plan_bridge.py:164`
    - chain: `intergrax/runtime/nexus/planning/task_planner.py:75` <- `intergrax/runtime/nexus/nexus_loop.py:447` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 11 referencing modules): `tests/unit/runtime/hooks/test_tool_and_selection_hooks.py`, `tests/unit/runtime/long_running/test_runtime_checkpoint.py`, `tests/unit/runtime/nexus/planning/test_plan_validator.py`
- Result, historical @3f24b7bdbb: FAIL (15 passed, 2 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_tool_and_selection_hooks.py::test_graph_executor_agent_selection_hook_blocks` (pre-existing on development); `test_tool_and_selection_hooks.py::test_legal_factory_exposes_interaction_intake_route` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 3.
- Missing evidence: No parent-revision or invalidation map type found (see M06).
- Base recheck: referenced files 10, changed 8, missing 0; class unchanged; direct consumers same modules; referencing test modules 11->18.

### C03 - Work assignment

- Pillar / wave: II-04 / W2/W4. Owner: Orchestration / Execution. Cite: ARCH:529.
- Reachability hypothesis: **WIRED_TO_HOST**; contract status **PARTIAL**.
- Code:
  - `intergrax/runtime/nexus/planning/task_planner.py:20` `PlanStep` [carrier WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/execution/application_graph_spec_to_plan.py:76`, `intergrax/runtime/nexus/planning/nexus_plan_bridge.py:150`
    - chain: `intergrax/runtime/nexus/planning/task_planner.py:99` <- `intergrax/runtime/nexus/nexus_loop.py:447` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/agent_distribution/delegated_subtasks.py:200` `DelegatedSubtaskRequest` [carrier INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/agent_distribution/multi_agent_coordination.py:313`
  - `intergrax/contracts/execution_identity.py:17` `ExecutionId` [carrier WIRED_TO_HOST]
    - consumers (9 modules): `intergrax/autonomous_work/in_memory_worker_accounting_repository.py:880`, `intergrax/autonomous_work/recovery_episode_serialization.py:203`, `intergrax/queueing/providers/document_store/document_store_task_queue.py:530`
    - chain: `intergrax/contracts/execution_identity.py:66` <- `applications/governed_contractor_application/host/offline_demo.py:432`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 38 referencing modules): `tests/unit/agent_distribution/test_delegated_subtasks.py`, `tests/unit/memory/test_mem_ent12_observability.py`, `tests/unit/runtime/nexus/planning/test_plan_validator.py`
- Result, historical @3f24b7bdbb: PASS (37 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 69.
- Missing evidence: No one type binds node, role, admitted execution, budget allocation and acceptance.
- Base recheck: referenced files 14, changed 7, missing 0; class unchanged; direct consumers same modules; referencing test modules 44->50.

### C04 - Collaboration envelope

- Pillar / wave: II-05 / W4. Owner: Orchestration / Nexus. Cite: ARCH:530.
- Reachability hypothesis: **NOT_FOUND**; contract status **NOT_FOUND**.
- Code:
  - `intergrax/runtime/nexus/context/shared_task_context.py:34` `SharedTaskContext` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/agents/shared_context_bridge.py:60`
    - chain: `intergrax/runtime/nexus/context/shared_task_context.py:57` <- `intergrax/runtime/nexus/context/context_manager.py:147` <- `intergrax/runtime/execution/application_environment_context_composition.py:107` <- `intergrax/applications/_shared/host_orchestration_backend_spec_builder.py:169` <- `intergrax/applications/_shared/harness_host_runtime.py:673` <- `applications/attestation_demo/host/factory.py:77`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/nexus/handoff/coordinator.py:23` `HandoffValidationResult` [WIRED_TO_HOST]
    - chain: `intergrax/runtime/nexus/handoff/coordinator.py:73` <- `intergrax/runtime/nexus/execution/graph_executor.py:284` <- `intergrax/runtime/nexus/nexus_loop.py:463` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Search: /class CollaborationEnvelope OR class AgentMessage OR class CollaborationMessage/ over non-test .py of intergrax, agents, applications: 0 line hits.
- Tests, historical (1 run of 1 referencing modules): `tests/unit/runtime/nexus/context/test_shared_task_context.py`
- Result, historical @3f24b7bdbb: PASS (6 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **not found**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No message envelope with kind, correlation and delivery status; nexus/messages contains only RuntimeMessageService.
- Base recheck: referenced files 12, changed 10, missing 0; class unchanged; direct consumers same modules; referencing test modules 1->1.

### C05 - Progress evidence

- Pillar / wave: II-01 / W2. Owner: Execution (projection). Cite: ARCH:531.
- Reachability hypothesis: **INTERNAL_ONLY**; contract status **PARTIAL**.
- Code:
  - `intergrax/contracts/autonomous_work/goal_evaluation.py:107` `GoalProgressProjection` [carrier NO_CONSUMER_FOUND]
  - `intergrax/contracts/autonomous_work/continuity.py:44` `ProgressCheckpoint` [carrier INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/autonomous_work/serialization.py:350`
- Tests, historical (3 run of 4 referencing modules): `tests/unit/autonomous_work/test_goal_evaluation_service.py`, `tests/unit/autonomous_work/test_in_memory_repository.py`, `tests/unit/contracts/test_autonomous_work_core_contracts.py`
- Result, historical @3f24b7bdbb: PASS (88 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Worker-scoped projections only; no criterion-status projection for a single execution.
- Base recheck: referenced files 7, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### C06 - Recovery proposal

- Pillar / wave: II-08 / W6. Owner: ERL / Self-Healing / Autonomous Work. Cite: ARCH:532.
- Reachability hypothesis: **INTERNAL_ONLY**; contract status **PARTIAL**.
- Code:
  - `intergrax/contracts/autonomous_work/obstacle_recovery.py:338` `WorkerObstacleClassification` [carrier INTERNAL_ONLY]
    - consumers (2 modules): `intergrax/autonomous_work/worker_obstacle_classifier.py:163`, `intergrax/autonomous_work/worker_recovery_decision_service.py:480`
  - `intergrax/autonomous_work/recovery_orchestration_ports.py:60` `WorkerRecoveryReplanRequest` [carrier INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/autonomous_work/worker_recovery_orchestration_service.py:693`
- Tests, historical (1 run of 1 referencing modules): `tests/unit/autonomous_work/test_worker_obstacle_recovery.py`
- Result, historical @3f24b7bdbb: PASS (38 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No cross-owner recovery proposal with affected work, uncertainty and budget.
- Base recheck: referenced files 6, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 1->1.

### C07 - Verification result (three VerificationResult types)

- Pillar / wave: II-09 / W2/W6. Owner: Decision Verification. Cite: ARCH:533.
- Reachability hypothesis: **WIRED_TO_HOST**; contract status **PARTIAL**.
- Code:
  - `intergrax/contracts/decision_verification.py:264` `VerificationResult` [carrier WIRED_TO_HOST]
    - consumers (4 modules): `intergrax/contracts/decision_revision.py:325`, `intergrax/contracts/decision_verification_lifecycle.py:49`, `intergrax/runtime/decision_authorization.py:97`
    - chain: `intergrax/contracts/decision_verification.py:295` <- `intergrax/runtime/decision_verification.py:234` <- `intergrax/applications/_shared/application_decision_composition.py:516` <- `intergrax/applications/_shared/decision_wiring.py:107` <- `intergrax/applications/_shared/harness_host_runtime.py:611` <- `applications/attestation_demo/host/factory.py:77`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/contracts/execution_evidence/verification.py:10` `VerificationResult` [carrier WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/execution_evidence/verify.py:216`
    - chain: `intergrax/runtime/execution_evidence/verify.py:216` <- `applications/governed_contractor_application/host/cli_commands.py:225`; apps: governed_contractor_application
  - `intergrax/runtime/adaptive/verification_models.py:74` `VerificationResult` [carrier INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/adaptive/verification_loop.py:103`
- Tests, historical (1 run of 1 referencing modules): `tests/unit/contracts/test_decision_verification.py`
- Result, historical @3f24b7bdbb: PASS (24 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Three same-named types; none verified as binding criterion ID, evaluator identity and evaluated revision for a goal.
- Base recheck: referenced files 13, changed 4, missing 0; class unchanged; direct consumers same modules; referencing test modules 1->1.

### C08 - Experience record

- Pillar / wave: II-11 / W7. Owner: Memory / AHI / Self-Healing. Cite: ARCH:534.
- Reachability hypothesis: **INTERNAL_ONLY**; contract status **PARTIAL**.
- Code:
  - `intergrax/contracts/self_healing/performance_memory/record.py:28` `SelfHealingStrategyPerformanceExperience` [carrier INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/self_healing/performance_memory/recorder.py:43`
- Search: /class ExperienceRecord/ over non-test .py of intergrax, agents, applications: 2 line hits at this base (`ExperienceRecordStatus`, `ExperienceRecordError`; neither is the record).
- Tests, historical (3 run of 6 referencing modules): `tests/unit/runtime/self_healing/test_strategy_performance_memory_r5_1.py`, `tests/unit/runtime/self_healing/test_strategy_quality_evaluation_r5_2.py`, `tests/unit/runtime/self_healing/test_strategy_recommendation_r5_3.py`
- Result, historical @3f24b7bdbb: PASS (25 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: SelfHealingStrategyPerformanceExperience is self-healing strategy scope only. A tenant/workspace-scoped experience record now exists (TrustedExperienceRecord, M42) but no host composes its service; binding of the general experience contract is open.
- Base recheck: referenced files 5, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 6->6.

### C09 - Resource accounting

- Pillar / wave: II-12 / W5/W8. Owner: Budget subsystem. Cite: ARCH:535.
- Reachability hypothesis: **WIRED_TO_HOST**; contract status **PARTIAL**.
- Code:
  - `intergrax/contracts/run_budget.py:20` `RunBudget` [carrier WIRED_TO_HOST]
    - consumers (16 modules): `intergrax/applications/_shared/cost_runtime_bridge.py:72`, `intergrax/runtime/adaptive/agent_design_search/search_policy.py:182`, `intergrax/runtime/adaptive/agent_design_search/trials.py:281`
    - chain: `intergrax/runtime/execution/host_runtime_config.py:526` <- `intergrax/applications/_shared/runtime_config_bridge.py:137` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/execution/budget/snapshot.py:35` `RunBudgetLedgerSnapshot` [carrier WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/execution/budget/ledger.py:354`, `intergrax/runtime/execution/budget/persistence.py:288`
    - chain: `intergrax/runtime/execution/budget/ledger.py:354` <- `intergrax/runtime/execution/budget/ledger.py:87` <- `intergrax/applications/_shared/production_catalog_tool_child_execution_wiring.py:57` <- `intergrax/applications/_shared/mcp_server_engine.py:334` <- `intergrax/applications/_shared/mcp_application_server.py:126` <- `applications/dispute_sim_application/mcp/server.py:29`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/contracts/autonomous_work/worker_budget_accounting.py:229` `WorkerBudgetAdmissionEvidence` [carrier INTERNAL_ONLY]
    - consumers (2 modules): `intergrax/autonomous_work/in_memory_worker_accounting_repository.py:606`, `intergrax/autonomous_work/worker_budget_admission.py:201`
- Tests, historical (3 run of 79 referencing modules): `tests/unit/runtime/adaptive/test_signal_collector.py`, `tests/unit/runtime/execution/test_child_execution.py`, `tests/unit/tools/providers/cost/test_cost_tools.py`
- Result, historical @3f24b7bdbb: PASS (15 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 10.
- Missing evidence: Budget ledger and worker admission evidence; reservation/settlement with price table exists separately (M41) and is consumed only by the design search; one reconciled per-goal accounting across model, tool and child work not shown.
- Base recheck: referenced files 18, changed 9, missing 0; class unchanged; direct consumers changed: RunBudget; referencing test modules 85->106.

### C10 - Universal Intelligence Consumption Contract (II-OPR-01)

- Pillar / wave: II-01..II-12 / W2/W8. Owner: Execution, Cognition, Governance, Budget, hosts. Cite: ARCH:725.
- Reachability hypothesis: **NOT_FOUND**; contract status **NOT_FOUND**.
- Code: NOT_FOUND.
- Search: /IntelligenceConsumption OR GoalConsumptionContract OR IntelligenceRunId/ over non-test .py of intergrax, agents, applications: 0 line hits.
- Tests: none selected (0 referencing modules).
- Result: NOT_RUN (no test module selected).
- Working status: **not found**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No consumption contract type found; the architecture defers any new API until after W1.
- Base recheck: absence re-searched at base: no implementing symbol found.

### W2-1 - Admitted host / Execution entry

- Pillar / wave: II-01 / W2. Owner: Execution Engine. Cite: MP:84.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/execution/runtime.py:254` `ExecutionRuntime` [WIRED_TO_HOST]
    - consumers (5 modules): `intergrax/integrations/qualification/scoped_adaptive_integration_execution_intake.py:60`, `intergrax/runtime/execution/compensation_side_effect.py:94`, `intergrax/runtime/execution/host_task.py:609`
    - chain: `intergrax/runtime/execution/host_task.py:609` <- `intergrax/runtime/execution/nexus_host_execution.py:58` <- `intergrax/debug/app.py:117` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/execution/boundary.py:57` `ExecutionAdmissionHook` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/execution/catalog_tool_child_work_port.py:54`
  - `intergrax/contracts/execution_identity.py:17` `ExecutionId` [WIRED_TO_HOST]
    - consumers (9 modules): `intergrax/autonomous_work/in_memory_worker_accounting_repository.py:880`, `intergrax/autonomous_work/recovery_episode_serialization.py:203`, `intergrax/queueing/providers/document_store/document_store_task_queue.py:530`
    - chain: `intergrax/contracts/execution_identity.py:66` <- `applications/governed_contractor_application/host/offline_demo.py:432`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 54 referencing modules): `tests/unit/memory/test_mem_ent12_observability.py`, `tests/unit/runtime/diagnostics/test_dg001_multi_agent_diagnostic_qualification_r1.py`, `tests/unit/runtime/execution/test_agent_executor.py`
- Result, historical @3f24b7bdbb: PASS (43 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 149.
- Missing evidence: Reference-case feasibility through a product host not run.
- Base recheck: referenced files 14, changed 8, missing 0; class unchanged; direct consumers same modules; referencing test modules 63->65.

### W2-2 - Planner / validator

- Pillar / wave: II-02 / W2. Owner: Reasoning and Cognition. Cite: MP:84.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/planning/task_planner.py:43` `TaskPlanner` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py:71`, `intergrax/runtime/nexus/nexus_loop.py:447`
    - chain: `intergrax/runtime/nexus/nexus_loop.py:447` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/nexus/planning/plan_validator.py:11` `validate_nexus_plan` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/orchestration/planning_runner.py:303`
    - chain: `intergrax/runtime/nexus/orchestration/planning_runner.py:303` <- `intergrax/runtime/nexus/nexus_loop.py:621` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 7 referencing modules): `tests/unit/applications/test_orchestration_wiring.py`, `tests/unit/runtime/nexus/planning/test_plan_validator.py`, `tests/unit/runtime/planning/test_task_planner_ordering.py`
- Result, historical @3f24b7bdbb: PASS (13 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: See M02, M04.
- Base recheck: referenced files 11, changed 9, missing 0; class unchanged; direct consumers same modules; referencing test modules 7->11.

### W2-3 - Authorized tool path

- Pillar / wave: II-06 / W2. Owner: ToolRuntime + Governance. Cite: MP:84.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/tools/tool_runtime.py:124` `ToolRuntime` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/tools/tool_gateway.py:186`
    - chain: `intergrax/runtime/nexus/tools/tool_gateway.py:186` <- `intergrax/runtime/nexus/tools/uaep_tool_gateway.py:75` <- `intergrax/runtime/nexus/uaep/uaep_executor.py:450` <- `intergrax/runtime/nexus/nexus_loop.py:421` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/policy/policy_engine.py:46` `PolicyEngine` [WIRED_TO_HOST]
    - consumers (5 modules): `intergrax/agents/authoring/acp_run.py:348`, `intergrax/applications/_shared/uc11_compliance_golden.py:50`, `intergrax/llm_adapters/tracking/observability_bridge.py:37`
    - chain: `intergrax/runtime/governance/production_governance_composition.py:136` <- `intergrax/runtime/governance/post_run_governance_binding.py:248` <- `applications/governed_contractor_application/host/strict_post_run_governance_composition.py:128`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 32 referencing modules): `tests/unit/agents/authoring/test_step_loop.py`, `tests/unit/runtime/governance/test_gr13_governance_evidence_gep_emission.py`, `tests/unit/runtime/kernel/test_step_kernel.py`
- Result, historical @3f24b7bdbb: FAIL (35 passed, 5 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_gr13_governance_evidence_gep_emission.py::test_gr13_agentic_tool_plan_or_access_emits_fact` (pre-existing on development); `test_gr13_governance_evidence_gep_emission.py::test_gr13_agentic_tool_invocation_policy_emits_fact` (pre-existing on development); `test_gr13_governance_evidence_gep_emission.py::test_gr13_orchestration_pre_model_emits_fact` (pre-existing on development); `test_gr13_governance_evidence_gep_emission.py::test_gr13_orchestration_tool_plan_or_access_emits_fact` (pre-existing on development); `test_gr13_governance_evidence_gep_emission.py::test_gr13_orchestration_tool_invocation_policy_emits_fact` (pre-existing on development).
- Tickets mentioning a symbol: T-IGX-035-F. Qualification documents mentioning a symbol: 72.
- Missing evidence: Negative authorization trial through a product host not run in this inventory.
- Base recheck: referenced files 17, changed 12, missing 0; class unchanged; direct consumers changed: PolicyEngine; referencing test modules 35->41.

### W2-4 - Canonical evidence

- Pillar / wave: II-09 / W2. Owner: Execution records / observability. Cite: MP:84.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/events/event_bus.py:125` `RuntimeEventBus` [WIRED_TO_HOST]
    - consumers (7 modules): `applications/lab_application/host/wiring.py:67`, `intergrax/applications/_shared/environment_wiring.py:658`, `intergrax/applications/_shared/runtime_event_delivery_wiring.py:236`
    - chain: `applications/lab_application/host/wiring.py:67`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/proofs/receipts/store.py:19` `ProofReceiptStore` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/proofs/receipts/recording.py:35`
    - chain: `intergrax/proofs/receipts/recording.py:35` <- `applications/local_workspace_application/scripts/run-lkw-background-task-proof.py:174`; apps: local_workspace_application
- Tests, historical (3 run of 117 referencing modules): `tests/unit/agents/test_uaep_executor.py`, `tests/unit/proofs/receipts/test_proof_receipt_recording.py`, `tests/unit/runtime/security/test_sec_ent.py`
- Result, historical @3f24b7bdbb: PASS (31 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: T-IGX-031-A. Qualification documents mentioning a symbol: 50.
- Missing evidence: End-to-end traceability not run.
- Base recheck: referenced files 11, changed 4, missing 0; class unchanged; direct consumers same modules; referencing test modules 125->133.

### W2-5 - Minimum verification

- Pillar / wave: II-09 / W2. Owner: Decision Verification. Cite: MP:84.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/runtime/decision_verification_composition.py:181` `build_decision_verification_pipeline` [NO_CONSUMER_FOUND]
- Tests, historical (2 run of 2 referencing modules): `tests/qualification/control_planes/ctrl_x/test_ctrl_x_r2_evaluation_plane.py`, `tests/unit/runtime/test_decision_verification_composition.py`
- Result, historical @3f24b7bdbb: PASS (26 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No host composition of the verification pipeline found.
- Base recheck: referenced files 3, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 3->3.

### W2-6 - Durable recovery (checkpoints)

- Pillar / wave: II-08 / W2. Owner: Execution. Cite: MP:84.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/long_running/store.py:81` `SQLiteTaskCheckpointStore` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/persistence/sqlite_opens.py:52`
    - chain: `intergrax/runtime/persistence/sqlite_opens.py:52` <- `intergrax/runtime/persistence/sqlite_composition.py:118` <- `applications/attestation_demo/host/integration_wiring.py:47`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py:73` `PostgreSQLTaskCheckpointStore` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/persistence/postgresql_opens.py:30`
- Tests, historical (3 run of 50 referencing modules): `tests/unit/applications/test_reliability_profile.py`, `tests/unit/debug/test_g6_api.py`, `tests/unit/runtime/long_running/test_partial_results.py`
- Result, historical @3f24b7bdbb: FAIL (5 passed, 2 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_g6_api.py::test_debug_api_human_response_resume` (pre-existing on development); `test_partial_results.py::test_build_task_progress_view_aggregates_checkpoints` (unknown).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 9.
- Missing evidence: Process-kill recovery not run; PostgreSQL path needs live infrastructure.
- Base recheck: referenced files 10, changed 6, missing 0; class unchanged; direct consumers same modules; referencing test modules 72->94.

### W3-1 - NexusPlan / version carriers

- Pillar / wave: II-02 / W3. Owner: Reasoning and Cognition. Cite: MP:85.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/planning/task_planner.py:31` `NexusPlan` [carrier WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/execution/application_graph_spec_to_plan.py:94`, `intergrax/runtime/nexus/planning/nexus_plan_bridge.py:164`
    - chain: `intergrax/runtime/nexus/planning/task_planner.py:75` <- `intergrax/runtime/nexus/nexus_loop.py:447` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 11 referencing modules): `tests/unit/runtime/hooks/test_tool_and_selection_hooks.py`, `tests/unit/runtime/long_running/test_runtime_checkpoint.py`, `tests/unit/runtime/nexus/planning/test_plan_validator.py`
- Result, historical @3f24b7bdbb: FAIL (15 passed, 2 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_tool_and_selection_hooks.py::test_graph_executor_agent_selection_hook_blocks` (pre-existing on development); `test_tool_and_selection_hooks.py::test_legal_factory_exposes_interaction_intake_route` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 3.
- Missing evidence: No plan version or lineage carrier found (M06).
- Base recheck: referenced files 10, changed 8, missing 0; class unchanged; direct consumers same modules; referencing test modules 11->18.

### W3-2 - Cognition carriers

- Pillar / wave: II-03 / W3. Owner: Reasoning and Cognition. Cite: MP:85.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/contracts/uaep_decision_record.py:14` `DecisionRecord` [WIRED_TO_HOST]
    - consumers (3 modules): `intergrax/runtime/nexus/orchestration/planning_runner.py:338`, `intergrax/runtime/nexus/subagents/delegation_decision.py:20`, `intergrax/runtime/nexus/uaep/uaep_executor.py:697`
    - chain: `intergrax/runtime/nexus/orchestration/planning_runner.py:338` <- `intergrax/runtime/nexus/nexus_loop.py:621` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/tools/core/tool_plan_decision.py:16` `ToolPlanDecision` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/tools/tool_planning_service.py:235`
    - chain: `intergrax/runtime/nexus/tools/tool_planning_service.py:235` <- `intergrax/runtime/nexus/tools/catalog_tool_planner.py:68` <- `intergrax/applications/_shared/llm_routing_runtime_bridge.py:153` <- `intergrax/applications/_shared/runtime_config_bridge.py:252` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 11 referencing modules): `tests/unit/runtime/architecture/test_faudit_remediation.py`, `tests/unit/runtime/nexus/tools/test_parallel_batch_pattern.py`, `tests/unit/runtime/policy/test_policy_engine.py`
- Result, historical @3f24b7bdbb: FAIL (30 passed, 1 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_parallel_batch_pattern.py::test_mutating_calls_stay_serial_after_read_only_batch` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: See M08.
- Base recheck: referenced files 17, changed 11, missing 0; class unchanged; direct consumers same modules; referencing test modules 11->12.

### W3-3 - Validation and lifecycle for plan revisions

- Pillar / wave: II-02 / W3. Owner: Reasoning and Cognition. Cite: MP:85.
- Reachability hypothesis: **NOT_FOUND**.
- Code: NOT_FOUND.
- Search: /PlanRevision OR PlanLifecycle OR validate_plan_revision/ over non-test .py of intergrax, agents, applications: 9 line hits.
- Tests: none selected (0 referencing modules).
- Result: NOT_RUN (no test module selected).
- Working status: **not found**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Not found: plan validation (M04) and PLAN_CREATED/UPDATED/FAILED event payloads exist; no revision validation or lifecycle owner.
- Base recheck: absence re-searched at base: no implementing symbol found.

### W4-1 - Agent assembly / catalog

- Pillar / wave: II-04 / W4. Owner: Agent Contracts and Assembly. Cite: MP:86.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/registry/agent_assembly_resolver.py:134` `validate_agent_assembly` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/agents/readiness/scoreboard.py:173`, `intergrax/applications/_shared/cross_host_agent_certification.py:39`
    - chain: `intergrax/runtime/registry/agent_assembly_resolver.py:145` <- `intergrax/runtime/registry/agent_registry.py:65` <- `intergrax/applications/_shared/wiring.py:533` <- `intergrax/applications/_shared/registry_projection.py:466` <- `applications/governed_contractor_application/host/strict_sanctioned_external_work_registry_projection.py:132`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/registry/agent_registry.py:37` `AgentRegistry` [WIRED_TO_HOST]
    - consumers (4 modules): `intergrax/applications/_shared/scenario_runtime_baseline.py:182`, `intergrax/applications/_shared/scenario_runtime_profiles.py:100`, `intergrax/applications/_shared/wiring.py:533`
    - chain: `intergrax/applications/_shared/wiring.py:533` <- `intergrax/applications/_shared/registry_projection.py:466` <- `applications/governed_contractor_application/host/strict_sanctioned_external_work_registry_projection.py:132`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 193 referencing modules): `tests/unit/debug/test_g6_api.py`, `tests/unit/runtime/registry/test_agent_assembly_resolver.py`, `tests/unit/runtime/security/test_sec_ent.py`
- Result, historical @3f24b7bdbb: FAIL (25 passed, 1 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_g6_api.py::test_debug_api_human_response_resume` (pre-existing on development).
- Tickets mentioning a symbol: T-IGX-041-A, T-IGX-043-A, T-IGX-051-B. Qualification documents mentioning a symbol: 12.
- Missing evidence: See M09, M19.
- Base recheck: referenced files 12, changed 9, missing 0; class unchanged; direct consumers same modules; referencing test modules 203->237.

### W4-2 - Topology submission

- Pillar / wave: II-05 / W4. Owner: Orchestration. Cite: MP:86.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/execution/orchestration_topology_submission.py:95` `CanonicalOrchestrationTopologySubmissionPort` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/execution/fan_out_orchestration_adapter.py:425`
    - chain: `intergrax/runtime/execution/orchestration_topology_submission.py:373` <- `intergrax/runtime/execution/orchestration_topology_submission.py:386` <- `intergrax/runtime/execution/orchestration_topology_production_composition.py:113` <- `intergrax/runtime/execution/harness_host_topology_submission_wiring.py:35` <- `intergrax/applications/_shared/governed_contractor_orchestration_topology_production.py:33` <- `applications/governed_contractor_application/host/factory.py:409`; apps: governed_contractor_application
  - `intergrax/applications/_shared/harness_host_orchestration_topology_wiring.py:35` `StrictOrchestrationTopologySubmissionPortBuilder` [NO_CONSUMER_FOUND]
  - `intergrax/applications/_shared/harness_host_orchestration_topology_wiring.py:57` `build_harness_host_orchestration_topology_wiring` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/harness_host_runtime.py:851`
    - chain: `intergrax/applications/_shared/harness_host_runtime.py:851` <- `applications/attestation_demo/host/factory.py:77`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/applications/_shared/harness_orchestration_topology_production_composition.py:9` `build_harness_host_production_orchestration_topology_submission_port` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/harness_host_orchestration_topology_wiring.py:84`
    - chain: `intergrax/applications/_shared/harness_host_orchestration_topology_wiring.py:84` <- `intergrax/applications/_shared/harness_host_runtime.py:851` <- `applications/attestation_demo/host/factory.py:77`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 5 referencing modules): `tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py`, `tests/unit/runtime/architecture/test_gr10_r9_r5_topology_factory_fail_closed.py`, `tests/unit/runtime/architecture/test_npsc5e_r3_child_fanout_partial_recovery.py`
- Result, historical @3f24b7bdbb: FAIL (30 passed, 8 failed, 0 errors, 1 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_gr10_r13_r3_production_host_reliability_adoption.py::test_strict_process_app_missing_store_fails_at_factory` (pre-existing on development); `test_gr10_r13_r3_production_host_reliability_adoption.py::test_strict_process_app_non_durable_store_fails` (pre-existing on development); `test_gr10_r13_r3_production_host_reliability_adoption.py::test_runtime_exposes_topology_submission_from_factory` (pre-existing on development); `test_gr10_r13_r3_production_host_reliability_adoption.py::test_real_host_success_e2e_via_runtime_port` (pre-existing on development); `test_gr10_r13_r3_production_host_reliability_adoption.py::test_real_host_unknown_e2e_via_runtime_port` (pre-existing on development); `test_gr10_r13_r3_production_host_reliability_adoption.py::test_real_host_definitive_failure_e2e_via_runtime_port` (pre-existing on development); `test_gr10_r13_r3_production_host_reliability_adoption.py::test_restart_visibility_via_shared_backing_and_rebuilt_host` (pre-existing on development); `test_npsc5e_r3_child_fanout_partial_recovery.py::test_mandatory_frozen_suite_passes[R2 Final]` (unknown).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 1.
- Missing evidence: StrictOrchestrationTopologySubmissionPortBuilder is a Protocol (parameter type, a port); the default implementation searched and found is build_harness_host_production_orchestration_topology_submission_port. Host-invoked behaviour not shown by this static method.
- Base recheck: referenced files 12, changed 3, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### W4-3 - Scoped context and deliberation

- Pillar / wave: II-05/II-07 / W4. Owner: Orchestration / Decision Deliberation. Cite: MP:86.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/context/shared_task_context.py:34` `SharedTaskContext` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/agents/shared_context_bridge.py:60`
    - chain: `intergrax/runtime/nexus/context/shared_task_context.py:57` <- `intergrax/runtime/nexus/context/context_manager.py:147` <- `intergrax/runtime/execution/application_environment_context_composition.py:107` <- `intergrax/applications/_shared/host_orchestration_backend_spec_builder.py:169` <- `intergrax/applications/_shared/harness_host_runtime.py:673` <- `applications/attestation_demo/host/factory.py:77`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/execution/council_deliberation.py:354` `execute_council_deliberation` [NO_CONSUMER_FOUND]
- Tests, historical (2 run of 2 referencing modules): `tests/unit/runtime/execution/test_council_deliberation.py`, `tests/unit/runtime/nexus/context/test_shared_task_context.py`
- Result, historical @3f24b7bdbb: PASS (28 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 1.
- Missing evidence: See M12, M14.
- Base recheck: referenced files 10, changed 6, missing 0; class unchanged; direct consumers same modules; referencing test modules 3->3.

### W4-4 - Parent budget, cancellation and concurrency admission

- Pillar / wave: II-12 / W4. Owner: Budget / Execution / Capacity. Cite: MP:86.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/execution/budget/ledger.py:105` `RunBudgetExecutionBudgetLedgerFactory` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/execution/runtime.py:314`
    - chain: `intergrax/runtime/execution/runtime.py:314` <- `intergrax/runtime/execution/host_task.py:609` <- `intergrax/runtime/execution/nexus_host_execution.py:58` <- `intergrax/debug/app.py:117` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/cancellation/coordinator.py:29` `CancellationCoordinator` [WIRED_TO_HOST]
    - consumers (8 modules): `intergrax/applications/_shared/mcp_catalog_invocation_bridge.py:361`, `intergrax/applications/_shared/task_control.py:97`, `intergrax/runtime/cancellation/runtime_execution_cancellation_view.py:28`
    - chain: `intergrax/applications/_shared/task_control.py:174` <- `intergrax/applications/_shared/harness_task_routes.py:227` <- `intergrax/applications/_shared/task_control_wiring.py:139` <- `applications/attestation_demo/host/factory.py:137`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/execution/local_execution_capacity_admission.py:93` `LocalExecutionCapacityAdmission` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 27 referencing modules): `tests/unit/runtime/architecture/test_ee_b2_compound_failure.py`, `tests/unit/runtime/execution/test_ue_11d_parallel_root_isolation.py`, `tests/unit/runtime/task/test_active_task_registry.py`
- Result, historical @3f24b7bdbb: PASS (102 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 24.
- Missing evidence: W4-07 prerequisite: concurrency admission class has no production consumer; approved split/resequence question stays open.
- Base recheck: referenced files 16, changed 12, missing 0; class unchanged; direct consumers same modules; referencing test modules 28->32.

### W5-1 - ToolRuntime owner path

- Pillar / wave: II-06 / W5. Owner: ToolRuntime. Cite: MP:87.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/tools/tool_runtime.py:124` `ToolRuntime` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/nexus/tools/tool_gateway.py:186`
    - chain: `intergrax/runtime/nexus/tools/tool_gateway.py:186` <- `intergrax/runtime/nexus/tools/uaep_tool_gateway.py:75` <- `intergrax/runtime/nexus/uaep/uaep_executor.py:450` <- `intergrax/runtime/nexus/nexus_loop.py:421` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 8 referencing modules): `tests/unit/runtime/nexus/tools/test_tool_gateway.py`, `tests/unit/runtime/nexus/tools/test_tool_runtime_catalog_dispatch.py`, `tests/unit/runtime/nexus/tools/test_tool_runtime_scope_provenance.py`
- Result, historical @3f24b7bdbb: PASS (11 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: T-IGX-035-F. Qualification documents mentioning a symbol: 62.
- Missing evidence: See M16.
- Base recheck: referenced files 11, changed 10, missing 0; class unchanged; direct consumers same modules; referencing test modules 9->11.

### W5-2 - UCL owner path

- Pillar / wave: II-07 / W5. Owner: UCL. Cite: MP:87.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/runtime/context_lifecycle/sqlite_repository.py:127` `SQLiteOptimizationArtifactRepository` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/context_lifecycle/default_ucl_reference_reader.py:108` `DefaultUclReferenceReader` [NO_CONSUMER_FOUND]
- Tests, historical (3 run of 11 referencing modules): `tests/unit/ucl/test_ucl_mp5f_b3_ucl_reference_read.py`, `tests/unit/ucl/test_ucl_mp5f_b3b_c1_resource_scoped_reference_read.py`, `tests/unit/ucl/test_ucl_mp5f_b3b_workspace_scoped_reference_read.py`
- Result, historical @3f24b7bdbb: PASS (62 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 4.
- Missing evidence: See M22.
- Base recheck: referenced files 5, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 12->13.

### W5-3 - Memory owner path

- Pillar / wave: II-11 / W5. Owner: Memory. Cite: MP:87.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/session/session_manager.py:44` `SessionManager` [WIRED_TO_HOST]
    - consumers (6 modules): `intergrax/applications/_shared/environment_wiring.py:503`, `intergrax/applications/_shared/memory_wiring.py:650`, `intergrax/runtime/execution/agent_in_memory_session_factory.py:12`
    - chain: `intergrax/applications/_shared/environment_wiring.py:503` <- `applications/attestation_demo/host/wiring.py:27`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/memory/user_profile_manager.py:58` `UserProfileManager` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/memory_vector_wiring.py:283`
    - chain: `intergrax/applications/_shared/memory_vector_wiring.py:283` <- `intergrax/applications/_shared/environment_wiring.py:516` <- `applications/attestation_demo/host/wiring.py:27`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 42 referencing modules): `tests/unit/memory/test_mem_ent14_isolation.py`, `tests/unit/memory/test_memory_maint_depth.py`, `tests/unit/runtime/nexus/session/test_session_manager_ltm_recall_plane.py`
- Result, historical @3f24b7bdbb: PASS (14 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 5.
- Missing evidence: See M31.
- Base recheck: referenced files 10, changed 5, missing 0; class unchanged; direct consumers same modules; referencing test modules 48->48.

### W5-4 - Model routing owner path

- Pillar / wave: II-12 / W5. Owner: Routing. Cite: MP:87.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/llm_adapters/registry/model_router.py:27` `ModelRouter` [WIRED_TO_HOST]
    - consumers (3 modules): `intergrax/applications/_shared/llm_routing_wiring.py:124`, `intergrax/llm_adapters/registry/profile.py:61`, `intergrax/runtime/wiring/llm_resolver.py:204`
    - chain: `intergrax/applications/_shared/llm_routing_wiring.py:124` <- `intergrax/applications/_shared/llm_resolver.py:46` <- `intergrax/applications/_shared/llm_resolver.py:223` <- `applications/local_workspace_application/host/agent_factories.py:74`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 5 referencing modules): `tests/unit/architecture/test_ebh_2e_r6_typed_composition_routing_contract_closure.py`, `tests/unit/llm_adapters/test_model_router.py`, `tests/unit/runtime/architecture/test_faudit_remediation.py`
- Result, historical @3f24b7bdbb: PASS (29 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 1.
- Missing evidence: See M35.
- Base recheck: referenced files 9, changed 2, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### W5-5 - Aggregate reservation / settlement

- Pillar / wave: II-12 / W5. Owner: Budget subsystem. Cite: MP:87.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/execution/budget/ledger.py:155` `InMemoryExecutionBudgetLedger` [WIRED_TO_HOST]
    - chain: `intergrax/runtime/execution/budget/ledger.py:87` <- `intergrax/applications/_shared/production_catalog_tool_child_execution_wiring.py:57` <- `intergrax/applications/_shared/mcp_server_engine.py:334` <- `intergrax/applications/_shared/mcp_application_server.py:126` <- `applications/dispute_sim_application/mcp/server.py:29`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/execution/budget/persistence.py:547` `DurableRunBudgetLedgerFactory` [WIRED_TO_HOST]
    - chain: `intergrax/runtime/execution/budget/persistence.py:662` <- `intergrax/runtime/execution/worker_host_task_execution_composition.py:86` <- `intergrax/runtime/task/nexus_worker_execution.py:144` <- `intergrax/runtime/task/worker_bootstrap.py:123` <- `intergrax/runtime/task/worker_bootstrap.py:248` <- `intergrax/applications/_shared/queue_worker_wiring.py:250` <- `applications/dispute_sim_application/host/factory.py:163`; apps: dispute_sim_application, legal_application
  - `intergrax/contracts/execution_budget_ledger_port.py:41` `ExecutionBudgetLedgerPort` [NO_CONSUMER_FOUND]
- Tests, historical (2 run of 2 referencing modules): `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py`, `tests/unit/runtime/execution/test_ue_11d_parallel_root_isolation.py`
- Result, historical @3f24b7bdbb: PASS (94 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 1.
- Missing evidence: Durable ledger factory has no production consumer. ExecutionAggregateAccounting (M41) adds durable reserve/settle for the design search only.
- Base recheck: referenced files 16, changed 13, missing 0; class unchanged; direct consumers same modules; referencing test modules 2->3.

### W6-1 - Typed ERL / Self-Healing failure paths

- Pillar / wave: II-08 / W6. Owner: ERL / Self-Healing. Cite: MP:88.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/self_healing/decision_engine.py:21` `SelfHealingDecisionEngine` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/enterprise_reliability/reconciliation_orchestration.py:84` `plan_external_effect_reconciliation` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:132`
    - chain: `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:132` <- `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:80` <- `applications/governed_contractor_application/host/provider_invocation_reconciliation.py:117`; apps: governed_contractor_application
- Tests, historical (3 run of 8 referencing modules): `tests/unit/runtime/architecture/test_hardening_5_plugin_architecture_gate.py`, `tests/unit/runtime/enterprise_reliability/test_reconciliation_execution.py`, `tests/unit/runtime/enterprise_reliability/test_reconciliation_orchestration.py`
- Result, historical @3f24b7bdbb: PASS (11 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: See M23, M24.
- Base recheck: referenced files 7, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 8->8.

### W6-2 - Effect reconciliation

- Pillar / wave: II-08 / W6. Owner: ERL / Execution. Cite: MP:88.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/enterprise_reliability/reconciliation_execution.py:53` `execute_external_effect_reconciliation_probe` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:179`
    - chain: `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:179` <- `intergrax/runtime/enterprise_reliability/provider_invocation_reconciliation.py:80` <- `applications/governed_contractor_application/host/provider_invocation_reconciliation.py:117`; apps: governed_contractor_application
- Tests, historical (2 run of 2 referencing modules): `tests/unit/platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/test_reconciliation_plugin_integration.py`, `tests/unit/runtime/enterprise_reliability/test_reconciliation_execution.py`
- Result, historical @3f24b7bdbb: PASS (11 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: See M24.
- Base recheck: referenced files 5, changed 0, missing 0; class unchanged; direct consumers same modules; referencing test modules 2->2.

### W6-3 - Decision Verification

- Pillar / wave: II-09 / W6. Owner: Decision Verification. Cite: MP:88.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/runtime/decision_verification_composition.py:181` `build_decision_verification_pipeline` [NO_CONSUMER_FOUND]
- Tests, historical (2 run of 2 referencing modules): `tests/qualification/control_planes/ctrl_x/test_ctrl_x_r2_evaluation_plane.py`, `tests/unit/runtime/test_decision_verification_composition.py`
- Result, historical @3f24b7bdbb: PASS (26 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: See M26.
- Base recheck: referenced files 3, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 3->3.

### W7-1 - AHI proposal / approval / version

- Pillar / wave: II-10 / W7. Owner: AHI. Cite: MP:89.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/adaptive/proposal_store.py:59` `SQLiteProposalStore` [WIRED_TO_HOST]
    - consumers (2 modules): `applications/lab_application/host/factory.py:197`, `intergrax/applications/_shared/adaptive_wiring.py:103`
    - chain: `applications/lab_application/host/factory.py:197`; apps: governed_contractor_application, lab_application
  - `intergrax/runtime/adaptive/policy_learning_approval.py:29` `InMemoryPolicyLearningApprovalStore` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/adaptive_wiring.py:95`
    - chain: `intergrax/applications/_shared/adaptive_wiring.py:95` <- `intergrax/applications/_shared/runtime_config_bridge.py:208` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: governed_contractor_application
  - `intergrax/runtime/adaptive/profile_version_store.py:129` `SQLiteProfileVersionStore` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/applications/_shared/adaptive_wiring.py:91`, `intergrax/applications/_shared/llm_routing_wiring.py:59`
    - chain: `intergrax/applications/_shared/adaptive_wiring.py:91` <- `intergrax/applications/_shared/runtime_config_bridge.py:208` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 6 referencing modules): `tests/unit/runtime/adaptive/test_adaptation_engine_wave2.py`, `tests/unit/runtime/adaptive/test_adaptive_apply_wave4.py`, `tests/unit/runtime/adaptive/test_ahi_control_plane_governance.py`
- Result, historical @3f24b7bdbb: PASS (48 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: See M28, M29.
- Base recheck: referenced files 11, changed 8, missing 0; class unchanged; direct consumers changed: SQLiteProposalStore; referencing test modules 6->12.

### W7-2 - Memory for experience

- Pillar / wave: II-11 / W7. Owner: Memory. Cite: MP:89.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/nexus/session/session_manager.py:44` `SessionManager` [WIRED_TO_HOST]
    - consumers (6 modules): `intergrax/applications/_shared/environment_wiring.py:503`, `intergrax/applications/_shared/memory_wiring.py:650`, `intergrax/runtime/execution/agent_in_memory_session_factory.py:12`
    - chain: `intergrax/applications/_shared/environment_wiring.py:503` <- `applications/attestation_demo/host/wiring.py:27`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 19 referencing modules): `tests/unit/agents/test_configure_run_strict.py`, `tests/unit/runtime/attestation/test_boundary_emitter.py`, `tests/unit/runtime/nexus/context/test_engine_history_layer.py`
- Result, historical @3f24b7bdbb: PASS (19 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 4.
- Missing evidence: No experience-specific memory path (C08). Trusted experience port exists (M42), not host-composed.
- Base recheck: referenced files 8, changed 3, missing 0; class unchanged; direct consumers same modules; referencing test modules 21->21.

### W7-3 - Telemetry / signal collection

- Pillar / wave: II-10 / W7. Owner: Observability / AHI. Cite: MP:89.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/adaptive/signal_collector.py:74` `SignalCollector` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/applications/_shared/adaptive_wiring.py:116`
    - chain: `intergrax/applications/_shared/adaptive_wiring.py:116` <- `intergrax/applications/_shared/runtime_config_bridge.py:208` <- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py:160`; apps: governed_contractor_application
  - `intergrax/runtime/adaptive/signal_store.py:67` `SQLiteSignalStore` [WIRED_TO_HOST]
    - consumers (2 modules): `applications/lab_application/host/factory.py:196`, `intergrax/applications/_shared/adaptive_wiring.py:115`
    - chain: `applications/lab_application/host/factory.py:196`; apps: governed_contractor_application, lab_application
- Tests, historical (3 run of 5 referencing modules): `tests/unit/runtime/adaptive/test_phase_w_adapt_report.py`, `tests/unit/runtime/adaptive/test_signal_collector.py`, `tests/unit/runtime/adaptive/test_signal_store.py`
- Result, historical @3f24b7bdbb: PASS (8 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: W7 telemetry list (DEC-05) is a W1-07 output, not derived here.
- Base recheck: referenced files 9, changed 4, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->5.

### W7-4 - Experiment mechanisms

- Pillar / wave: II-10 / W7. Owner: Experiments / AHI. Cite: MP:89.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/experiments/store.py:32` `SQLiteExperimentStore` [WIRED_TO_HOST]
    - consumers (1 modules): `intergrax/runtime/persistence/sqlite_opens.py:64`
    - chain: `intergrax/runtime/persistence/sqlite_opens.py:64` <- `intergrax/runtime/persistence/sqlite_composition.py:121` <- `applications/attestation_demo/host/integration_wiring.py:47`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (3 run of 5 referencing modules): `tests/unit/experiments/test_experiment_store.py`, `tests/unit/experiments/test_experiment_workflow.py`, `tests/unit/experiments/test_wf_experiment_store_tenant.py`
- Result, historical @3f24b7bdbb: PASS (22 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Randomized arms, canary and contamination control not traced. Design-search experiments, promotion and rollback monitor exist (M40), not host-composed.
- Base recheck: referenced files 9, changed 5, missing 0; class unchanged; direct consumers same modules; referencing test modules 5->7.

### W8-1 - Multi-worker capacity

- Pillar / wave: II-12 / W8. Owner: Capacity / Background Tasks. Cite: MP:90.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/queueing/providers/document_store/document_store_task_queue.py:320` `DocumentStoreTaskQueue` [WIRED_TO_HOST]
    - consumers (4 modules): `applications/local_workspace_application/workspaces/connected_source_sync_enqueue.py:95`, `applications/local_workspace_application/workspaces/sync_runtime.py:204`, `intergrax/applications/_shared/queue_worker_wiring.py:217`
    - chain: `applications/local_workspace_application/workspaces/connected_source_sync_enqueue.py:95`; apps: dispute_sim_application, legal_application, local_workspace_application
  - `intergrax/applications/_shared/queue_worker_wiring.py:55` `QueueWorkerWiring` [WIRED_TO_HOST]
    - chain: `intergrax/applications/_shared/queue_worker_wiring.py:77` <- `intergrax/applications/_shared/queue_worker_wiring.py:164` <- `applications/dispute_sim_application/host/factory.py:163`; apps: dispute_sim_application, legal_application
- Tests, historical (3 run of 29 referencing modules): `applications/legal_application/tests/host/test_legal_queue_worker_wiring.py`, `tests/unit/queueing/test_document_store_task_queue.py`, `tests/unit/runtime/vendor_knowledge/test_sync_jobs.py`
- Result, historical @3f24b7bdbb: FAIL (37 passed, 3 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_legal_queue_worker_wiring.py::test_legal_backend_builds_with_queue_worker_disabled` (pre-existing on development); `test_legal_queue_worker_wiring.py::test_legal_backend_builds_with_queue_worker_and_platform_storage` (pre-existing on development); `test_legal_queue_worker_wiring.py::test_legal_backend_queue_worker_fails_closed_without_platform_storage` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 5.
- Missing evidence: No multi-worker run.
- Base recheck: referenced files 9, changed 9, missing 0; class unchanged; direct consumers same modules; referencing test modules 34->48.

### W8-2 - Claim / fencing

- Pillar / wave: II-05/II-12 / W8. Owner: Queueing / Execution. Cite: MP:90.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/contracts/idempotency_store.py:85` `InvocationClaim` [WIRED_TO_HOST]
    - consumers (4 modules): `intergrax/distributed/providers/redis_idempotency_store.py:583`, `intergrax/queueing/providers/document_store/task_row_lease.py:35`, `intergrax/runtime/tools/in_memory_idempotency_store.py:91`
    - chain: `intergrax/queueing/providers/document_store/task_row_lease.py:35` <- `intergrax/queueing/providers/document_store/document_store_task_queue.py:859` <- `applications/local_workspace_application/workspaces/connected_source_sync_enqueue.py:95`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/queueing/providers/document_store/document_store_task_queue.py:134` `DocumentStoreWakeClaim` [WIRED_TO_HOST]
    - chain: `intergrax/queueing/providers/document_store/document_store_task_queue.py:1015` <- `applications/local_workspace_application/workspaces/connected_source_sync_enqueue.py:95`; apps: dispute_sim_application, legal_application, local_workspace_application
- Tests, historical (3 run of 5 referencing modules): `tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py`, `tests/unit/queueing/worker/test_execution.py`, `tests/unit/runtime/tools/test_tools_side_effect_safety.py`
- Result, historical @3f24b7bdbb: PASS (112 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Fencing under process loss not run. Claim renewal added (runtime/tools/ledger_claim_heartbeat.py); multi-process behaviour not run.
- Base recheck: referenced files 12, changed 12, missing 0; class unchanged; direct consumers same modules; referencing test modules 6->8.

### W8-3 - Durable stores

- Pillar / wave: II-08 / W8. Owner: Persistence owners. Cite: MP:90.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py:73` `PostgreSQLTaskCheckpointStore` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/persistence/postgresql_opens.py:30`
  - `intergrax/runtime/execution/budget/persistence.py:426` `DurableExecutionBudgetLedger` [WIRED_TO_HOST]
    - chain: `intergrax/runtime/execution/budget/persistence.py:579` <- `intergrax/runtime/execution/budget/persistence.py:662` <- `intergrax/runtime/execution/worker_host_task_execution_composition.py:86` <- `intergrax/runtime/task/nexus_worker_execution.py:144` <- `intergrax/runtime/task/worker_bootstrap.py:123` <- `intergrax/runtime/task/worker_bootstrap.py:248` <- `intergrax/applications/_shared/queue_worker_wiring.py:250` <- `applications/dispute_sim_application/host/factory.py:163`; apps: dispute_sim_application, legal_application
  - `intergrax/autonomous_work/postgresql_repository.py:1184` `PostgreSQLGoalEvaluationCadenceStateRepository` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/integrations/providers/relational_store/postgresql/bundle.py:160`
- Tests, historical (1 run of 3 referencing modules): `tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py`
- Result, historical @3f24b7bdbb: FAIL (309 passed, 4 failed, 0 errors, 5 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_q07_cross_tenant_adversarial_isolation` (pre-existing on development); `test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_q13_crash_window_no_second_resume` (pre-existing on development); `test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_q35_custom_provider_usable_with_scheduler` (pre-existing on development); `test_state_x_r3_auxiliary_durable_state.py::test_r3_r4_r1_q18_custom_provider_scheduler_execution_still_works` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 1.
- Missing evidence: Live PostgreSQL not used.
- Base recheck: referenced files 11, changed 7, missing 0; class unchanged; direct consumers same modules; referencing test modules 9->13.

### W8-4 - Tenant boundary

- Pillar / wave: II-05 / W8. Owner: Governance / security boundaries. Cite: MP:90.
- Reachability hypothesis: **INTERNAL_ONLY**.
- Code:
  - `intergrax/contracts/runtime_inspection/errors.py:48` `RuntimeInspectionTenantBoundaryError` [INTERNAL_ONLY]
    - consumers (3 modules): `intergrax/runtime/runtime_inspection/adapters/governance_read.py:44`, `intergrax/runtime/runtime_inspection/adapters/scope_integrity.py:33`, `intergrax/runtime/runtime_inspection/federation.py:116`
  - `intergrax/integrations/credentials/scope_validation.py:77` `assert_tenant_consistency` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/integrations/credentials/broker.py:52`
- Tests, historical (3 run of 4 referencing modules): `tests/qualification/inspect_01/test_inspect_01a_federation.py`, `tests/qualification/inspect_01/test_inspect_01b_c1_governance_integrity.py`, `tests/qualification/inspect_01/test_inspect_01c_extended_domains.py`
- Result, historical @3f24b7bdbb: PASS (59 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No tenant-boundary proof for agent cooperation; only per-domain checks located.
- Base recheck: referenced files 8, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 4->4.

### W8-5 - Autonomous Work dispatch

- Pillar / wave: II-01 / W8. Owner: Autonomous Work. Cite: MP:90.
- Reachability hypothesis: **NO_CONSUMER_FOUND**.
- Code:
  - `intergrax/autonomous_work/worker_execution_dispatch.py:80` `WorkerExecutionDispatchService` [NO_CONSUMER_FOUND]
- Tests, historical (2 run of 2 referencing modules): `tests/unit/autonomous_work/test_aw_7c_p4_scoped_adaptive_integration_execution.py`, `tests/unit/autonomous_work/test_worker_execution_dispatch.py`
- Result, historical @3f24b7bdbb: PASS (32 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 2.
- Missing evidence: See M36.
- Base recheck: referenced files 3, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 2->2.

### W8-6 - Existing host contracts

- Pillar / wave: II-01 / W8. Owner: Hosting / applications contracts. Cite: MP:90.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/applications/contracts/graph_spec.py:22` `ApplicationGraphSpec` [carrier WIRED_TO_HOST]
    - consumers (5 modules): `applications/local_workspace_application/host/environment_profile.py:66`, `intergrax/applications/_shared/evaluator_loop_graph_templates.py:33`, `intergrax/applications/_shared/graph_editor_wiring.py:44`
    - chain: `applications/local_workspace_application/host/environment_profile.py:66`; apps: local_workspace_application
- Tests, historical (3 run of 14 referencing modules): `tests/unit/applications/test_graph_spec_to_plan.py`, `tests/unit/applications/test_package_wiring.py`, `tests/unit/harness/test_spec_roundtrip.py`
- Result, historical @3f24b7bdbb: FAIL (14 passed, 1 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Failing items, historical (section 3): `test_package_wiring.py::test_strict_product_package_closure_passes` (pre-existing on development).
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 3.
- Missing evidence: Contract suitability for a second consumer not shown.
- Base recheck: referenced files 7, changed 3, missing 0; class unchanged; direct consumers same modules; referencing test modules 15->16.

### W9-1 - Qualification and certification mechanisms

- Pillar / wave: II-09 / W9. Owner: Existing qualification / certification owners. Cite: MP:91.
- Reachability hypothesis: **INTERNAL_ONLY**.
- Code:
  - `intergrax/platform/enterprise_audit/evidence.py:143` `verify_evidence_manifest` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/platform/enterprise_audit/validators.py:360`
- Tests, historical (2 run of 2 referencing modules): `tests/qualification/ent_audit_x/integration/test_adversarial_adv01_30.py`, `tests/qualification/ent_audit_x/unit/test_evidence_publication_strict.py`
- Result, historical @3f24b7bdbb: PASS (34 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 1.
- Missing evidence: Certification authority, evidence access and publication authority are organizational; no code proof of availability.
- Base recheck: referenced files 4, changed 1, missing 0; class unchanged; direct consumers same modules; referencing test modules 2->2.

### W9-2 - Sealed benchmark / publication authority

- Pillar / wave: II-09 / W9. Owner: Operator / program. Cite: MP:91.
- Reachability hypothesis: **NOT_FOUND**.
- Code: NOT_FOUND.
- Search: /SealedBenchmark OR sealed_benchmark OR EvidencePublication/ over non-test .py of intergrax, agents, applications: 0 line hits.
- Tests: none selected (0 referencing modules).
- Result: NOT_RUN (no test module selected).
- Working status: **not found**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: No sealed-benchmark or publication component found; authority is external.
- Base recheck: absence re-searched at base: no implementing symbol found.

### M39 - Bounded agent-step replan (decision, policy interrupt, budget)

- Pillar / wave: II-02/II-08 / W3/W6. Owner: Cognition / UAEP. Cite: ARCH:128.
- Reachability hypothesis: **WIRED_TO_HOST**.
- Code:
  - `intergrax/agents/authoring/decisions.py:88` `request_replan` [NO_CONSUMER_FOUND]
  - `intergrax/applications/_shared/reasoning_wiring.py:30` `resolve_replan_policy_context` [WIRED_TO_HOST]
    - chain: `intergrax/applications/_shared/reasoning_wiring.py:46` <- `intergrax/applications/_shared/reliability_wiring.py:114` <- `applications/lab_application/host/factory.py:154`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/interrupts/handler.py:93` `ExecutionInterruptHandler` [WIRED_TO_HOST]
    - consumers (3 modules): `intergrax/runtime/nexus/nexus_loop.py:366`, `intergrax/runtime/nexus/tools/declarative_policy_hitl_bridge.py:155`, `intergrax/runtime/nexus/uaep/uaep_executor.py:207`
    - chain: `intergrax/runtime/nexus/nexus_loop.py:366` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
  - `intergrax/runtime/execution/budget/consumption.py:75` `consume_replan` [WIRED_TO_HOST]
    - consumers (2 modules): `intergrax/runtime/nexus/budget/budget_ticks.py:164`, `intergrax/runtime/nexus/uaep/uaep_executor.py:747`
    - chain: `intergrax/runtime/nexus/uaep/uaep_executor.py:747` <- `intergrax/runtime/nexus/nexus_loop.py:421` <- `intergrax/runtime/execution/debug_lab_nexus_loop.py:29` <- `intergrax/debug/app.py:97` <- `applications/attestation_demo/host/factory.py:116`; apps: attestation_demo, dispute_sim_application, governed_contractor_application, intergrax_assistant_application, lab_application, legal_application, local_workspace_application, poc_template_application, research_application
- Tests, historical (4 run of 11 referencing modules): `tests/acceptance/agent_os/test_cog_maint_replan.py`, `tests/unit/agents/authoring/test_decisions.py`, `tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py`, `tests/unit/runtime/execution/budget/test_ue_8b2_runtime_consumption.py`
- Result, historical @3f24b7bdbb: PASS (94 passed, 0 failed, 0 errors, 0 skipped).
- Working status: **exists, not verified at this base**.
- Tickets mentioning a symbol: none. Qualification documents mentioning a symbol: 0.
- Missing evidence: Replan is bounded and counted; it is not a plan revision with preserved valid work.
- Base recheck: referenced files 17, changed 8, missing 0; class unchanged; direct consumers same modules; referencing test modules 11->11.

### M40 - Agent design search (ADAS): candidate search, trials, stopping, experience, promotion and rollback

- Pillar / wave: II-10/II-11 / W7. Owner: Adaptive Harness (runtime/adaptive/agent_design_search); described, not changed. Cite: ARCH:379.
- Reachability hypothesis: **INTERNAL_ONLY**.
- Code:
  - `intergrax/runtime/adaptive/agent_design_search/search_controller.py:424` `AgentDesignSearchController` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py:189`
  - `intergrax/runtime/adaptive/agent_design_search/w2_search.py:107` `W2DesignSearchController` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py:222`
  - `intergrax/runtime/adaptive/agent_design_search/adaptive_stopping.py:131` `decide_continuation` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/adaptive/agent_design_search/promotion_bridge.py:123` `AgentCandidatePromotionBridge` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/adaptive/agent_design_search/promotion_rollback_monitor.py:83` `AdasRollbackMonitor` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/adaptive/agent_design_search/experience_strategy.py:94` `ExperienceGuidedVariantStrategy` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py:162`
- Tests: none run; 15 referencing modules, e.g. `tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py`, `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py`, `tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py`
- Result: NOT_RUN.
- Working status: **exists, not verified at this base**.
- Missing evidence: No host or application composes it (LAB composition functions are called by tests only). Publishes versioned consumer contracts and an IntelligenceEvidenceMap for II-W7-01..06 (consumer_contracts.py, intelligence_evidence.py).
- Base recheck: new since prior pin; module path search /agent_design_search/ outside the package: impact map strings only; referencing test modules 15.

### M41 - Aggregate model-usage accounting (price table, reserve, settle, durable event log)

- Pillar / wave: II-12 / W5/W8. Owner: Execution (runtime/execution/budget). Cite: ARCH:399.
- Reachability hypothesis: **INTERNAL_ONLY**.
- Code:
  - `intergrax/runtime/execution/budget/aggregate_accounting.py:445` `ExecutionAggregateAccounting` [INTERNAL_ONLY]
    - consumers (2 modules): `intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py:97`, `intergrax/runtime/execution/budget/owner_accounting_factory.py:81`
  - `intergrax/runtime/execution/budget/owner_accounting_factory.py:84` `build_owner_accounting_from_environment` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/adaptive/agent_design_search/search_controller.py:478`
  - `intergrax/runtime/execution/budget/sqlite_accounting_store.py:65` `SqliteAccountingEventLog` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/execution/budget/owner_accounting_factory.py:77`
  - `intergrax/runtime/execution/budget/aggregate_accounting.py:269` `AggregateAccountingPort` [carrier NO_CONSUMER_FOUND]
- Tests: none run; 6 referencing modules, e.g. `tests/unit/runtime/adaptive/agent_design_search/test_adas_store_schema_versions.py`, `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py`, `tests/unit/runtime/adaptive/agent_design_search/test_ahs_xp_02_aggregate_accounting.py`
- Result: NOT_RUN.
- Working status: **exists, not verified at this base**.
- Missing evidence: Only production consumer is the design search (M40); no host composes build_owner_accounting_from_environment. Tool and non-model cost are not shown to be covered.
- Base recheck: new since prior pin; referencing test modules 6.

### M42 - Trusted experience port and stores (scoped publish, retrieve, delete, legal hold, consent)

- Pillar / wave: II-11 / W7. Owner: Memory (intergrax/memory). Cite: ARCH:389.
- Reachability hypothesis: **INTERNAL_ONLY**.
- Code:
  - `intergrax/memory/contracts/trusted_experience.py:140` `TrustedExperiencePort` [carrier NO_CONSUMER_FOUND]
  - `intergrax/memory/contracts/trusted_experience.py:108` `TrustedExperienceRecord` [carrier INTERNAL_ONLY]
    - consumers (2 modules): `intergrax/memory/stores/sqlite_trusted_experience_store.py:192`, `intergrax/memory/trusted_experience_service.py:140`
  - `intergrax/memory/trusted_experience_service.py:111` `InMemoryTrustedExperienceService` [NO_CONSUMER_FOUND]
  - `intergrax/memory/stores/sqlite_trusted_experience_store.py:100` `SQLiteTrustedExperienceService` [NO_CONSUMER_FOUND]
  - `intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py:169` `build_default_experience_memory` [INTERNAL_ONLY]
    - consumers (1 modules): `intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py:148`
- Tests: none run; 4 referencing modules, e.g. `tests/unit/memory/test_experience_consent_registry.py`, `tests/unit/memory/test_sqlite_trusted_experience_store.py`, `tests/unit/memory/test_trusted_experience_port.py`
- Result: NOT_RUN.
- Working status: **exists, not verified at this base**.
- Missing evidence: No host composes a service; only the LAB design-search composition reaches it. No caller supplies a publication consent (lab_experience_composition.py docstring).
- Base recheck: new since prior pin; referencing test modules 4.

## 7. Wave availability lines (MP section 3.1)

W0 and W1 have no availability line: their commands are bound by their own tickets (MP section 3.1).

| Wave | Items (reachability) |
|---|---|
| W2 | W2-1 Admitted host / Execution entry (WIRED_TO_HOST); W2-2 Planner / validator (WIRED_TO_HOST); W2-3 Authorized tool path (WIRED_TO_HOST); W2-4 Canonical evidence (WIRED_TO_HOST); W2-5 Minimum verification (NO_CONSUMER_FOUND); W2-6 Durable recovery (checkpoints) (WIRED_TO_HOST) |
| W3 | W3-1 NexusPlan / version carriers (WIRED_TO_HOST); W3-2 Cognition carriers (WIRED_TO_HOST); W3-3 Validation and lifecycle for plan revisions (NOT_FOUND) |
| W4 | W4-1 Agent assembly / catalog (WIRED_TO_HOST); W4-2 Topology submission (WIRED_TO_HOST); W4-3 Scoped context and deliberation (WIRED_TO_HOST); W4-4 Parent budget, cancellation and concurrency admission (WIRED_TO_HOST) |
| W5 | W5-1 ToolRuntime owner path (WIRED_TO_HOST); W5-2 UCL owner path (NO_CONSUMER_FOUND); W5-3 Memory owner path (WIRED_TO_HOST); W5-4 Model routing owner path (WIRED_TO_HOST); W5-5 Aggregate reservation / settlement (WIRED_TO_HOST) |
| W6 | W6-1 Typed ERL / Self-Healing failure paths (WIRED_TO_HOST); W6-2 Effect reconciliation (WIRED_TO_HOST); W6-3 Decision Verification (NO_CONSUMER_FOUND) |
| W7 | W7-1 AHI proposal / approval / version (WIRED_TO_HOST); W7-2 Memory for experience (WIRED_TO_HOST); W7-3 Telemetry / signal collection (WIRED_TO_HOST); W7-4 Experiment mechanisms (WIRED_TO_HOST) |
| W8 | W8-1 Multi-worker capacity (WIRED_TO_HOST); W8-2 Claim / fencing (WIRED_TO_HOST); W8-3 Durable stores (WIRED_TO_HOST); W8-4 Tenant boundary (INTERNAL_ONLY); W8-5 Autonomous Work dispatch (NO_CONSUMER_FOUND); W8-6 Existing host contracts (WIRED_TO_HOST) |
| W9 | W9-1 Qualification and certification mechanisms (INTERNAL_ONLY); W9-2 Sealed benchmark / publication authority (NOT_FOUND) |

W4 delegation: `DelegatedSubtaskService` is INTERNAL_ONLY; `DelegatedSubtaskServiceFactory` and
`build_delegated_subtask_service_factory` have no production consumer found. Hosts reach only `ProductionAgentCapabilityRuntime` (carrier, M11).

## 8. Package coverage

All 69 master plan packages (IIS-Wn-nn has the same number as II-Wn-nn). A mapped row is an inventory entry, not readiness.

| Package | MP line | Title | Rows | Gap / note |
|---|---|---|---|---|
| II-W0-01 | 222 | Three-layer strategic architecture | - | document package; w0/II-W0-01_LAYER_TIER_BOUNDARIES.md; no code row |
| II-W0-02 | 264 | Intelligence capability contract | - | document package; w0/II-W0-02_CAPABILITY_CONTRACT.md; code gap C10 |
| II-W0-03 | 306 | Twelve architectural invariants | - | document package; w0/II-W0-03_INVARIANT_TRACEABILITY.md; no code row |
| II-W0-04 | 348 | Ownership model | - | document package; w0/II-W0-04_SEMANTIC_OWNERSHIP.md; no code row |
| II-W0-05 | 390 | Main architecture documentation | - | document package; open; w0/II-W0-05_* are registers, not acceptance |
| II-W0-06 | 432 | Roadmap dependency amendments | - | document package; open; w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md is a proposal |
| II-W1-01 | 474 | Mechanism and contract inventory | - | this candidate |
| II-W1-02 | 516 | Documentation/code reconciliation | - | GAP: no reconciliation output under w1/ at the pinned SHA |
| II-W1-03 | 558 | Runtime connectivity audit | - | GAP: static chains here are input only; no runtime connectivity audit |
| II-W1-04 | 600 | Duplicate responsibility audit | M27, C07, M41, M42 | duplicate names and new overlaps found (1.4); classification not done |
| II-W1-05 | 642 | Reference workload suite | - | GAP: workload families and fixtures not inventoried as runnable suite |
| II-W1-06 | 684 | Measure existing harness | - | GAP: no baseline measurement |
| II-W1-07 | 726 | Classify gaps and execution packages | - | GAP: no gap classification or execution packages |
| II-W2-01 | 768 | Goal and success criteria contract | C01, M01 | no single-execution accepted-goal revision with criteria, constraints and autonomy envelope |
| II-W2-02 | 810 | Goal-to-Execution binding | W2-1, M05 | no binding of accepted goal identity/revision to Execution admission |
| II-W2-03 | 852 | Goal authorization and budget | W2-3, M32 | no goal-scoped authorization envelope and budget; only run budget and tool policy |
| II-W2-04 | 894 | Progress and completion projection | C05 | no criterion-status projection for a single execution (Worker scope only) |
| II-W2-05 | 936 | Durable checkpoint | W2-6 | checkpoint stores exist; goal revision, criteria and progress not shown to be persisted |
| II-W2-06 | 978 | First reference E2E scenario | W2-1, W2-2, W2-4, W2-5 | no reference E2E scenario located; verification pipeline not host-composed |
| II-W3-01 | 1020 | Improve Nexus plan generation | M02, M03 | plan quality on unseen objectives not measured |
| II-W3-02 | 1062 | Iterative plan validation and repair | M04, M06 | no typed plan revision or repair loop (M06 NOT_FOUND) |
| II-W3-03 | 1104 | Dynamic decomposition | M02 | dynamic decomposition of a running plan not located |
| II-W3-04 | 1146 | Dependency and ordering revision | M06, M39 | no dependency/ordering revision preserving valid work; replan is bounded count only |
| II-W3-05 | 1188 | Three-plane cognition integration | M08 | binding of the three planes to revision decisions not shown |
| II-W3-06 | 1230 | Non-progress detection | M07 | no execution stagnation detector (M07 NOT_FOUND) |
| II-W4-01 | 1272 | Capability-based agent selection | M09, M10, M19 | selection by capability on the canonical path not shown; catalog INTERNAL_ONLY |
| II-W4-02 | 1314 | Delegation and responsibility hierarchy | M11, C03 | delegated-subtask service has no production composition |
| II-W4-03 | 1356 | SharedTaskContext and artifact cooperation | M12 | versioned artifact cooperation behaviour not shown |
| II-W4-04 | 1398 | Typed questions, answers and handoffs | M13, C04 | no typed question/answer envelope with correlation and delivery status (C04 NOT_FOUND) |
| II-W4-05 | 1440 | Conflict and disagreement resolution | M14 | council deliberation has no production caller |
| II-W4-06 | 1482 | Dynamic team replacement | M10, M11 | no team replacement behaviour located |
| II-W4-07 | 1524 | Local blocker isolation and safe parallelism | M13, M34, W4-4 | no local-blocker isolation rule located; capacity admission local only |
| II-W5-01 | 1566 | Tool selection quality | M17 | selection quality not measured |
| II-W5-02 | 1608 | Intelligent tool operation composition | M15, M16 | typed multi-operation composition not located |
| II-W5-03 | 1650 | Result verification and alternatives | M18 | no result critic or postcondition verification (M18 NOT_FOUND) |
| II-W5-04 | 1692 | Dynamic context distribution | M20, M22 | UCL artifacts not consumed by a host; per-role distribution not shown |
| II-W5-05 | 1734 | Evidence-preserving compaction | M21, M22 | only no-op compaction wired; evidence preservation not shown |
| II-W5-06 | 1776 | Task-appropriate model routing | M35 | task-appropriate selection quality not measured |
| II-W5-07 | 1818 | Aggregate cost and execution budget | M32, M33, W5-5, M41 | aggregate accounting (M41) and worker admission (M33) not host-composed |
| II-W6-01 | 1860 | Common obstacle classification | M25, C06 | no cross-owner obstacle classification; Worker scope only, INTERNAL_ONLY |
| II-W6-02 | 1902 | Recovery strategy selection | M23, M25 | no host composition of strategy selection; replan port unavailable by default |
| II-W6-03 | 1944 | Local work correction | M39 | local correction with preserved valid work not shown |
| II-W6-04 | 1986 | Global strategy revision | M06, M39 | no global plan revision (M06 NOT_FOUND) |
| II-W6-05 | 2028 | Independent branch continuation | M13 | independent branch continuation after a failed branch not shown |
| II-W6-06 | 2070 | Goal completeness verification | M26, C05 | no goal completeness verification |
| II-W6-07 | 2112 | Independent outcome evaluation | M26, C07 | pipeline has no production caller; independent evaluator binding absent |
| II-W6-08 | 2154 | Controlled stop and escalation | M34, M39 | no single controlled stop/escalation contract for a goal; durable human decision store exists outside this row set |
| II-W7-01 | 2196 | Feed verified outcomes into AHI | M28, M40 | no feed from verified goal outcomes into AHI on a host |
| II-W7-02 | 2238 | Identify successful strategy patterns | M30, M40, M42 | pattern mining has no consumer; design-search experience is LAB only |
| II-W7-03 | 2280 | Experience reuse in future executions | M30, M31, C08, M42 | no reuse of experience in host planning/execution |
| II-W7-04 | 2322 | Model/tool optimization recommendations | M35, M17, M38, M40 | recommendation exists only inside design search (AdasResourceRecommendation); no host consumer |
| II-W7-05 | 2364 | Durable governance of adaptation decisions | M29 | adaptation approvals not durable on the host path |
| II-W7-06 | 2406 | Controlled experiments, promotion and rollback | W7-4, M28, M40 | promotion/rollback monitor (M40) not host-composed; host path unproven |
| II-W8-01 | 2448 | Resolve process-local parallelism limitations | M13, M37 | process-local parallelism limits not resolved or measured |
| II-W8-02 | 2490 | Distributed budget enforcement | W5-5, M32, M41 | distributed budget enforcement across processes not shown (M41 store is SQLite) |
| II-W8-03 | 2532 | Recovery after process loss | W2-6, W8-3 | goal-level recovery after process loss not shown |
| II-W8-04 | 2574 | Tenant isolation in cooperation | W8-4 | no tenant-boundary proof for agent cooperation |
| II-W8-05 | 2616 | Adversarial and security qualification | W8-4 | no intelligence-specific adversarial suite located |
| II-W8-06 | 2658 | Autonomous Work integration | M36, W8-5 | dispatch and recovery services not host-composed |
| II-W8-07 | 2700 | SFX and SEF consumer contract | C10, W8-6, M40 | no consumption contract (C10 NOT_FOUND); M40 consumer contracts are design-search advice only |
| II-W8-08 | 2742 | ARCH-FREEZE impact and regression | - | no Intelligence impact analysis; intergrax/platform/enterprise_audit/impact_map.py and core/qualification/campaign_c_requalification.py are candidate inputs, not evaluated |
| II-W9-01 | 2784 | Final behavioral benchmark | W9-2 | W9-2 NOT_FOUND |
| II-W9-02 | 2826 | Comparison with W1 baseline | W9-2 | GAP: depends on W1-06 baseline |
| II-W9-03 | 2868 | Multi-domain qualification | W9-1 | GAP: multi-domain qualification not located |
| II-W9-04 | 2910 | Cost and latency verification | M32 | GAP: depends on W1-06 baseline; exists, not verified working: M32 |
| II-W9-05 | 2952 | Independent architecture audit | W9-1 | GAP: independent audit is a process obligation |
| II-W9-06 | 2994 | Enterprise delta certification | W9-1 | W9-1 INTERNAL_ONLY |
| II-W9-07 | 3036 | Documentation and evidence publication | W9-2 | W9-2 NOT_FOUND |
| II-W9-08 | 3078 | Consumer gate opening | W9-2 | W9-2 NOT_FOUND |

## 9. Limitations

- Static name and import analysis: string registration, entry-point discovery, dynamic import and port injection are not followed;
  a NO_CONSUMER_FOUND class can still be consumed that way, and a WIRED_TO_HOST chain can be disabled by configuration.
- Row symbols were chosen by the implementer; the census is not exhaustive. New modules since the prior pin were screened by name and class list only.
- Re-inspection is by automated re-derivation for symbols, consumers and reachability, plus manual review of the items listed in 1.2-1.4 and in the changed notes; diffs of changed files were not read in full. Row owners were not re-confirmed with domain owners.
- Two test files did not parse and are outside the index: `tests/integration/applications/architecture/harden_2a_concurrency_proof_worker.py`, `tests/unit/runtime/vendor_knowledge/test_remote_resource_discovery.py`.
- Referencing-test counts in `base_recheck` use one method at both pins; the `test_files_referencing` column and the historical "Tests" lines keep the prior counts (different method).
- No test, benchmark, fault injection, live provider, PostgreSQL or multi-worker run at this base. No independent reproduction yet.
- Phase B must: run the row tests at the candidate SHA, re-diagnose the 30 historical failing items, and reproduce the inventory independently.

## 10. Re-pin from `3f24b7bdbb` to `e500a5d7f1`

### 10.1 Method and result

- All 82 prior rows: every referenced path and symbol exists at the base (0 missing, 0 moved between files); 32 symbol line anchors changed; 66 rows reference at least one changed file.
- The census script reproduced every recorded class at the prior pin (0 mismatches) before being applied to the base.
- Reachability changes: one symbol, `BackgroundActiveWorkController` (M37) NO_CONSUMER_FOUND -> WIRED_TO_HOST. No row class changed.
- New direct-consumer modules: M29, M32, M37, C09, W2-3, W7-1 (see `base_recheck`).
- Three rows added: M40, M41, M42.
- The prior 2026-12-07 drift check is superseded by this section.

### 10.2 Absence searches repeated at the base (`git grep` over non-test `.py` of intergrax, agents, applications)

| Row | Recorded search |
|---|---|
| M06 | /PlanRevision OR PlanLineage OR PlanRepair OR repair_\w*plan OR parent_plan/ over non-test .py of intergrax, agents, applications: 0 line hits |
| M07 | /(?i)stagnat OR non[_-]progress OR doom[_ ]loop/ over non-test .py of intergrax, agents, applications: 4 line hits |
| M18 | /ResultCritic OR result_critic OR PostCondition OR postcondition_verif/ over non-test .py of intergrax, agents, applications: 0 line hits |
| C04 | /class CollaborationEnvelope OR class AgentMessage OR class CollaborationMessage/ over non-test .py of intergrax, agents, applications: 0 line hits |
| C10 | /IntelligenceConsumption OR GoalConsumptionContract OR IntelligenceRunId/ over non-test .py of intergrax, agents, applications: 0 line hits |
| W3-3 | /PlanRevision OR PlanLifecycle OR validate_plan_revision/ over non-test .py of intergrax, agents, applications: 9 line hits |
| W9-2 | /SealedBenchmark OR sealed_benchmark OR EvidencePublication/ over non-test .py of intergrax, agents, applications: 0 line hits |

Fresh variants also searched: class names with PlanRevision/Lineage/Repair/Amendment/Replan, Stagnation/NonProgress/NoProgress/Stall,
Critic/Postcondition/OutcomeVerif, Collaborat/Envelope, GoalContract/AcceptedGoal/IntelligenceConsum, Benchmark/Sealed/HeldOut.
None yielded an implementing symbol for a NOT_FOUND row.
All nine recorded row searches were rerun: hit counts are unchanged except `class ExperienceRecord` (C08, 0 -> 2, both prefix matches of status/error classes). NO_CONSUMER_FOUND rows were re-derived by the census.
