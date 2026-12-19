# T-IGX-093-D — AHE ACC-01 complete ADAS LAB adaptive loop

## Scope

Batch **AHE-ACC-01-COMPLETE-LAB**: implement bounded ADAS runtime modules (static gate, search policy, strategies, experiment bridge, candidate evaluator, search controller), unit and integration qualification witnesses, and two historical adaptive event test fixture corrections on integration candidate starting at `e8fac6e593792fcedd7900c070703c34e6100c4e`, integration branch `integrate/ahe-w1-b01-cross-01`, PR **#815**, target `development`.

Canonical plan: [`plans/PLAN_T-IGX-093-D.md`](plans/PLAN_T-IGX-093-D.md).

Canonical integration branch `integrate/ahe-w1-b01-cross-01`, PR **#815**. Execution authorized under **OD-AHE-08** (see below).

## Plan digest

Plan digest: 2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c

## Approved

Approved: operator @ 2026-11-28T20:31:40+01:00

**OD-AHE-08 — APPROVED.** Zatwierdzam OD-AHE-08, plan T-IGX-093-D o digescie 2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c, zmianę kolejności autoryzacji roadmapy oraz wspólną publikację B01–B03 w PR #815. Autoryzuję wykonanie pełnego batcha TASK-02–08 z zachowaniem obowiązkowych bram kwalifikacji, CI i niezależnej certyfikacji.

Approved plan digest: 2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c

## Test contract

**Governance:**

- `uv run --no-sync python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-093-D.md`
- `uv run --no-sync python -m scripts.governance.igx_gov ticket`

**Focused ADAS qualification:**

- `uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/ tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py`

**Adjacent adaptive regression:**

- `uv run --no-sync pytest -q tests/unit/runtime/adaptive/ --ignore=tests/unit/runtime/adaptive/agent_design_search/`

**Experiment workflow and persistence regression:**

- `uv run --no-sync pytest -q tests/unit/experiments/test_experiment_workflow.py tests/unit/experiments/test_experiment_persistence_port.py tests/qualification/pdc_x/d5_repair/test_d5r_experiment_session.py`

**Evaluation and comparative evidence regression:**

- `uv run --no-sync pytest -q tests/qualification/pdc_x/d5/test_d5_evaluators.py tests/qualification/pdc_x/d5/test_d5_comparison.py tests/qualification/pdc_x/d5/test_d5_evidence_and_tenant.py tests/qualification/pdc_x/d5_repair/test_d5r_evidence_and_comparison.py tests/qualification/pdc_x/xd/test_xd_08_evaluation.py tests/qualification/pdc_x/d5/test_xd08_eval_pass_cannot_authorize_promotion.py`

**Execution-budget regression (61 architect-pinned modules — consolidated invocation):**

- See `## OD-AHE-08` registration block in this ticket for the full deterministic module list and single pytest command.

**Implementation quality gates:**

- Ruff, Pyright, compileall and `igx_gov ticket` on the 15-path implementation write set

## Out of scope

B01 contract, export, archive, manifest or impact-map changes; new execution engine or budget authority; production activation or promotion; merge to `development` without authorized integration procedure; W1 closure; bypass of branch protection, independent certification or mandatory CI; fabrication of `Approved:` or OD-AHE-08; full local Enterprise FAST.

## Lifecycle state

plan_approved

## OD-AHE-08

Status: APPROVED.

Registration timestamp: 2026-11-28T20:31:40+01:00

Approved plan digest: 2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c

Operator decision (exact): Zatwierdzam OD-AHE-08, plan T-IGX-093-D o digescie 2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c, zmianę kolejności autoryzacji roadmapy oraz wspólną publikację B01–B03 w PR #815. Autoryzuję wykonanie pełnego batcha TASK-02–08 z zachowaniem obowiązkowych bram kwalifikacji, CI i niezależnej certyfikacji.

Execution-budget regression module inventory (61 modules): `tests/integration/decision_system/test_budget_exhaustion.py`, `tests/integration/runtime/test_context_engine_paths.py`, `tests/integration/runtime/test_tool_loop_integration.py`, `tests/qualification/harness_02/test_harness_02_gates.py`, `tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py`, `tests/unit/runtime/architecture/test_diag_foundation_4_entrypoint_consistency.py`, `tests/unit/runtime/architecture/test_npsc5b_final_production_fanout_fanin_qualification.py`, `tests/unit/runtime/architecture/test_npsc5c_decision_execution_e2e.py`, `tests/unit/runtime/architecture/test_npsc5d_r3_governed_continuation.py`, `tests/unit/runtime/architecture/test_npsc5e_r3_child_fanout_partial_recovery.py`, `tests/unit/runtime/architecture/test_platform_execution_unification_u4_child_execution_closure.py`, `tests/unit/runtime/architecture/test_ue_8b1_budget_policy_composition.py`, `tests/unit/runtime/background_execution/test_ue_11e_redelivery_recovery.py`, `tests/unit/runtime/background_execution/test_ue_9a_background_identity_redelivery.py`, `tests/unit/runtime/diagnostics/test_dg001_multi_agent_diagnostic_qualification_r1.py`, `tests/unit/runtime/execution/authority/test_child_execution_authority_policy.py`, `tests/unit/runtime/execution/budget/test_child_execution_budget.py`, `tests/unit/runtime/execution/budget/test_execution_budget_allocation_policy_registry.py`, `tests/unit/runtime/execution/budget/test_execution_budget_ledger.py`, `tests/unit/runtime/execution/budget/test_execution_budget_ledger_concurrency.py`, `tests/unit/runtime/execution/budget/test_ue_11c_budget_execution_identity_mismatch.py`, `tests/unit/runtime/execution/budget/test_ue_8b1r1_ledger_lifecycle.py`, `tests/unit/runtime/execution/budget/test_ue_8b1r1_shared_under_reserved.py`, `tests/unit/runtime/execution/budget/test_ue_8b1r2_preserve_run_budget_through_nexus_entry.py`, `tests/unit/runtime/execution/budget/test_ue_8b2_runtime_consumption.py`, `tests/unit/runtime/execution/budget/test_ue_8b2r1_partial_child_budget_reservations.py`, `tests/unit/runtime/execution/budget/test_ue_8b2r2_partial_reservation_shared_fallback.py`, `tests/unit/runtime/execution/budget/test_ue_9ar1_preserve_run_budget_across_redelivery.py`, `tests/unit/runtime/execution/continuation/test_gr5_r2_r3_canonical_continuation_identity_enforcement.py`, `tests/unit/runtime/execution/continuation/test_gr5_r2_r4_continuation_capability_activation.py`, `tests/unit/runtime/execution/deadline_authority/test_harness_02_r1_qualification.py`, `tests/unit/runtime/execution/deadline_authority/test_harness_02_r1a_qualification.py`, `tests/unit/runtime/execution/deadline_authority/test_harness_02_r1b_qualification.py`, `tests/unit/runtime/execution/deadline_authority/test_harness_02_r1c_qualification.py`, `tests/unit/runtime/execution/deadline_authority/test_harness_02_r2_qualification.py`, `tests/unit/runtime/execution/lineage/test_child_lineage_admission_failure.py`, `tests/unit/runtime/execution/lineage/test_execution_lineage_admission_order.py`, `tests/unit/runtime/execution/test_active_execution_authority.py`, `tests/unit/runtime/execution/test_child_execution.py`, `tests/unit/runtime/execution/test_council_deliberation.py`, `tests/unit/runtime/execution/test_decision_execution_work.py`, `tests/unit/runtime/execution/test_decision_orchestration_recovery.py`, `tests/unit/runtime/execution/test_delegated_execution_adoption.py`, `tests/unit/runtime/execution/test_delegated_execution_invocation_binding_issuance.py`, `tests/unit/runtime/execution/test_delegated_execution_provider.py`, `tests/unit/runtime/execution/test_delegated_execution_subprocess_provider_s2d.py`, `tests/unit/runtime/execution/test_delegated_invocation_correlation_durability.py`, `tests/unit/runtime/execution/test_enterprise_scale_resilience_w1.py`, `tests/unit/runtime/execution/test_execution_facade.py`, `tests/unit/runtime/execution/test_execution_runtime.py`, `tests/unit/runtime/execution/test_ue_11d_parallel_root_isolation.py`, `tests/unit/runtime/execution/test_ue_11e_resume_recovery.py`, `tests/unit/runtime/execution/test_ue_11e_retry_recovery.py`, `tests/unit/runtime/nexus/budget/test_budget_models.py`, `tests/unit/runtime/nexus/budget/test_budget_ticks.py`, `tests/unit/runtime/nexus/budget/test_runtime_config_budget.py`, `tests/unit/runtime/nexus/test_handle_task_execution_identity.py`, `tests/unit/runtime/nexus/test_nexus_runtime_event_metric_scope_r3.py`, `tests/unit/runtime/nexus/test_nexus_runtime_event_metric_scope_r4.py`, `tests/unit/runtime/observability/reconstruction/test_p5_r1_policy_profile_provenance.py`, `tests/unit/runtime/tools/test_tool_eng_rx_invocation_wiring.py`.

## OD-AHE-W1-DELIVERY-RECOVERY-01 — W1 guarded DIRECT_DEVELOPMENT continuation

**Decision ID:** OD-AHE-W1-DELIVERY-RECOVERY-01 — APPROVED (registration timestamp 2026-12-01; transcription under explicit Operator authorization in the assigned Coordinator conversation; not approval by the implementing agent).

**Operator statement (binding, verbatim):** „Zatwierdzam OD-AHE-W1-DELIVERY-RECOVERY-01 dokładnie w przedstawionym zakresie. Autoryzuję dalszą realizację W1 przez guarded DIRECT_DEVELOPMENT z zachowaniem wszystkich obowiązkowych bram i niezależnej certyfikacji.”

**Scope of decision:**

- Continuation of W1 within existing approved plans and authorized file scopes (including AHE-0002 fail-closed resource accounting) via guarded `DIRECT_DEVELOPMENT`.
- Mandatory tests, CI, and independent certification unchanged; no scope expansion, bypass, or retroactive legalization of prior integration attempts.
- Prospective publication route for already-authorized W1 product work; does not amend the approved plan digest, OD-AHE-08 lifecycle, historical PR #815 restriction record, or formal W1 closure.