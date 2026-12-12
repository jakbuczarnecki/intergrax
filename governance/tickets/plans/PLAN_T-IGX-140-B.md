# PLAN T-IGX-140-B - II-W1-02 documentation and code reconciliation

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-02` (`_wt/intergrax/ii-w1-02`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:516). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Reconcile historical II-AUD-01..07 (MP:3252-3258) and current documents against actual source and owner evidence at the accepted Foundation SHA. Distinguish code presence, wiring and behavior. Final acceptance per the package block: II-AC-01 (see flags).

## Capability moved forward

- Pillar: II-01 and II-08.
- Product behaviour: Autonomous Work goal evaluation -> execution dispatch -> recovery replan: today the replan port defaults to `UnavailableWorkerRecoveryReplanPort`, and the goal evaluation, dispatch, budget admission and recovery services lack a shown production composition. The product behaviour to be unblocked: a Worker goal evaluated as unmet is dispatched to execution and, on an obstacle, receives a replan or an explicit refusal (MP:540).
- Inventory rows (unaccepted candidate, `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`): M01, M25, M33, M36.
- How this package moves it: Gives each of the dispatch and recovery ports, their authority and consumer dependencies a source-backed disposition with an owner-specific correction, so no downstream package assumes a connected path that does not exist or rebuilds one that does.
- Downstream: II-W1-07 dispositions and refinement of the W2 recovery work and the W3 planning work.
- W1 changes no product behaviour.
- Runnable deliverable: none runnable. Output is one findings table whose correction rows a W2 ticket executes directly, backed by a real pytest run.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-01 accepted (MP:528).
- Execution order in the W1 package (orchestrator decision 2026-12-05; master plan dependencies bind): E (II-W1-05) -> C (II-W1-03) -> B and D (II-W1-02, II-W1-04, minimal) -> F (II-W1-06) -> G (II-W1-07).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-02_FINDINGS.csv`
- `governance/tickets/T-IGX-140-B.md`
- `governance/tickets/plans/PLAN_T-IGX-140-B.md`

Read-only: `intergrax/`, `agents/`, `applications/`, `tests/`. Proof files only under `.tmp/proof/T-IGX-140-B/<run>/`.
Out of scope: product code, tests, dependencies, environment, gate records, register rows, master plan edits.

## Facts to check

Source: II-W1-01 candidate inventory section 1 and test list at 3f24b7bd (unaccepted; hypotheses to replay against the
accepted II-W1-01 output, not evidence). Reachability there is static and over-approximated.

- II-AUD-01: Autonomous Work docs against code. `docs/project/architecture/AUTONOMOUS_WORK.md` keeps AW-0 "not implemented" wording next to a later note recording increments as done (prior proposal, unverified). `WorkerGoalEvaluationService`, `WorkerExecutionDispatchService`, `WorkerBudgetAdmissionService`, `WorkerRecoveryOrchestrationService` (`intergrax/autonomous_work/`) had no production consumer; the replan port defaults to `UnavailableWorkerRecoveryReplanPort` (`recovery_orchestration_ports.py`).
- II-AUD-02: Execution sole authority and child execution wiring: `ExecutionRuntime` (`intergrax/runtime/execution/runtime.py`), `build_delegated_subtask_service_factory` (`intergrax/applications/_shared/production_agent_capability_runtime.py`, no production consumer).
- II-AUD-03: `NexusPlanningRunner`, `build_nexus_plan_from_llm` (no direct test reference), `SharedTaskContext`: failure and budget handling.
- II-AUD-04: AHI as governed configuration adaptation: `AdaptationEngine`, `PolicyLearningEngine`, `VerificationLoop` (`intergrax/runtime/adaptive/`), `InMemoryPolicyLearningApprovalStore` wired at `intergrax/applications/_shared/adaptive_wiring.py:82` (approvals lost on restart).
- II-AUD-05: ERI is not a control authority: `RuntimeIntelligenceService` (`intergrax/runtime/runtime_intelligence/service.py`, no production consumer).
- II-AUD-06: reuse candidates: `SelfHealingDecisionEngine`, `GovernedSelfHealingOrchestrator`, `build_decision_verification_pipeline` (no production caller).
- II-AUD-07: SFX and SEF dependency changes need ratification: locate the ratification record or report NOT_FOUND.
- Claims of absence to test against NOT_FOUND rows: plan revision/lineage (M06), non-progress detector (M07), tool result critic (M18), collaboration envelope (C04), II-OPR-01 consumption contract (C10), sealed benchmark component (W9-2). `VerificationResult` exists three times, so C07 is not absent.
- Failing test relevant to a doc claim: `tests/unit/autonomous_work/test_principal_binding.py::test_worker_contracts_contain_no_permission_grant_fields`.

## Reproduction commands

Run from the execution worktree, one `uv` process at a time. Search hit counts and exit codes are recorded.

Bounded document set for "current documents / stale claims" (MP:520, MP:526: AW, AHI, ERI, execution, SFX/SEF). A document outside it is read only to follow a link from a hit, and is recorded.

```bash
DOCS="docs/project/architecture/AUTONOMOUS_WORK.md docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md docs/project/architecture/ENTERPRISE_RUNTIME_INTELLIGENCE.md docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md docs/project/architecture/UNIFIED_EXECUTION_RUNTIME.md docs/project/architecture/UNIFIED_EXECUTION_IMPLEMENTATION_MAP.md docs/project/architecture/GOVERNED_EXECUTION.md docs/project/architecture/NEXUS_EXECUTION_FLOW.md docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md docs/project/capabilities/architecture/SCENARIO_FACTORY.md"
# II-AUD-01
git grep -niE "not implemented|NOT_STARTED|AW-0" -- $DOCS
# II-AUD-02
git grep -nE "ExecutionRuntime|child execution|build_delegated_subtask_service_factory" -- $DOCS intergrax agents applications
# II-AUD-03
git grep -nE "NexusPlanningRunner|build_nexus_plan_from_llm|SharedTaskContext" -- $DOCS intergrax tests
# II-AUD-04
git grep -nE "AdaptationEngine|PolicyLearningEngine|VerificationLoop|model training|autonomous promotion" -- $DOCS intergrax applications
# II-AUD-05
git grep -niE "RuntimeIntelligenceService|control authority" -- $DOCS intergrax applications
# II-AUD-06
git grep -nE "GovernedSelfHealingOrchestrator|SelfHealingDecisionEngine|build_decision_verification_pipeline" -- $DOCS intergrax agents applications
# II-AUD-07
git grep -nwE "SFX|SEF" -- $DOCS governance
# inventory claim ids
git grep -n "II-AUD-0" -- docs governance
git grep -nE "WorkerGoalEvaluationService|WorkerExecutionDispatchService|WorkerBudgetAdmissionService|WorkerRecoveryOrchestrationService|UnavailableWorkerRecoveryReplanPort|InMemoryPolicyLearningApprovalStore" -- intergrax agents applications tests docs
```

Single pytest process (modules from CSV column `tests_run`: M25 for II-AUD-01; M11 for II-AUD-02; M05, M12 for II-AUD-03; M28 for II-AUD-04; M38 for II-AUD-05; M23, M26 for II-AUD-06; plus the principal-binding module and the tier gate). `$DOCS` is set in the same shell as the searches.

```bash
uv run pytest tests/unit/autonomous_work/test_principal_binding.py tests/unit/autonomous_work/test_worker_obstacle_recovery.py tests/unit/autonomous_work/test_worker_recovery_orchestration.py tests/unit/autonomous_work/test_worker_recovery_orchestration_architecture_gates.py tests/unit/agent_distribution/test_delegated_subtasks.py tests/unit/agent_distribution/test_physical_delegation_governance_boundary.py tests/unit/runtime/architecture/test_npsc5d_r2_final_qualification.py tests/unit/runtime/events/test_planning_decision_event_phase.py tests/unit/runtime/governance/test_gr13_governance_evidence_gep_emission.py tests/unit/runtime/nexus/context/test_shared_task_context.py tests/unit/runtime/adaptive/test_ahi_control_plane_governance.py tests/unit/runtime/adaptive/test_package_imports.py tests/unit/runtime/adaptive/test_verification_loop_wave5.py tests/unit/runtime/runtime_intelligence/test_w6_e_runtime_intelligence_integration_boundary.py tests/unit/runtime/self_healing/test_autonomous_enterprise_self_healing_orchestration_r2_q.py tests/unit/runtime/self_healing/test_autonomous_enterprise_self_healing_orchestration_r3_q.py tests/unit/runtime/self_healing/test_autonomous_enterprise_self_healing_strategy_r1_q.py tests/unit/runtime/decision_verification_stages/test_domain_stage.py tests/unit/runtime/decision_verification_stages/test_full_pipeline_integration.py tests/unit/runtime/test_decision_verification_composition.py tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py -q -rfE --tb=short
uv run python scripts/docs/check_docs_domain_pairs.py
```

## Test contract

One pytest process (command above); the result is recorded as observed. A failure is not fixed.
Ticket validators: see "Validator commands".

## Acceptance

- One table `II-W1-02_FINDINGS.csv` holds the whole comparison; each correction row is an input a W2 ticket executes directly (target path, change, verifying command, owner).
- II-AUD-01..07 each has a finding with historical claim, current source evidence, verdict and proposed owner-specific correction (MP:536-540).
- Autonomous Work dispatch and recovery ports, authority and consumer dependencies have explicit supported dispositions (MP:540).
- Negative: no stale maturity promotion and no false claim of absent runtime (MP:542).
- Code presence, wiring and behavior are separate columns (MP:532); independently reproduced (MP:544).
- Corrections are proposals only; applying them needs a separate authorized ticket.
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Validator commands

One command per step, from the execution worktree.

1. `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-140-B.md` (output equals the ticket `Plan digest`).
2. `uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-140-B.md --plan governance/tickets/plans/PLAN_T-IGX-140-B.md` (run at execution start; it cannot pass before an Operator approval is recorded).
3. `uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-140-B.md --plan governance/tickets/plans/PLAN_T-IGX-140-B.md`
4. `uv run python scripts/docs/check_docs_domain_pairs.py`
5. `uv run python -m scripts.governance.igx_gov ticket`

## Regression scope

MP:546 scope, selected under EVOL-X / ENT-AUDIT-X:

- Selected: tier gate `tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py` and the adjacent AW/AHI/ERI/execution modules, all in the single pytest command; `uv run python scripts/docs/check_docs_domain_pairs.py`; `git diff --name-only <FOUNDATION_SHA>...HEAD -- intergrax agents applications` (expected empty).
- N/A: EVOL-X change workflow (`scripts/qualification/evol_x_*.py`): no product change-set. ENT-AUDIT-X control matrix (`docs/project/maintainers/qualification/ent_audit_x/ANNEX_C_CONTROL_MATRIX.md`): no runtime, security or tenant behaviour changes.

## EQO C01-C25 applicability

Bound to the classification accepted by the EQO owner in `governance/tickets/T-IGX-079-F.md` R6, proposal `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` section 6.0.2: REQUIRED C08, C10, C11, C12, C13, C15, C16, C17, C19, C22; SCOPED (finite obligations of section 6.4) C01, C02, C03, C04, C05, C07, C09, C14, C18, C20, C21, C23; INHERITED C06, C24; NO_ADDITIONAL_GATE C25. This plan defines no new classification; matrix status is not satisfaction. These EQO ids are not inventory contract rows C01-C10. How the criteria show in this package:

- EQO-C11: every result records the exact source SHA.
- EQO-C12: every exclusion or unrun item is listed with reason; only the Operator authorizes an exclusion.
- EQO-C13: a failure or missing item is recorded as such, never treated as accepted.
- EQO-C14: failing nodes are recorded with a disposition and owner.
- EQO-C18: each residual finding names a proposed owner.
- EQO-C19: fresh-session `independent-quality-auditor` reproduction.
- EQO-C22: MP wins on conflict; conflicts are escalated.
- Criteria not listed above keep their section 6.0.2 class. A REQUIRED criterion with no subject in this write set is reported as `no subject in this package` in the result; it is not reclassified.

## Sources

Inventory (unaccepted candidate) `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`, cited by row id. DEC-xx are defined in `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC-04 :315, DEC-05 :316, DEC-06 :317, DEC-13 :324, DEC-15 :326, DEC-18 :329, DEC-22 :333, DEC-27 :338, DEC-29 :340).

## Provider calls

Plan rule: zero live-provider calls, both before approval and during execution. No live infrastructure. Any need for a live call is an escalation.

## Flags and Operator decisions

- FLAG AC attribution (DEC-27, master plan section 8 row `MP:3238`): the package block names final II-AC-01, but the II-AC-01 row lists only II-W0-01, II-W0-03, II-W0-04, II-W1-04 and II-W9-05. This package supplies inputs only and claims no II-AC-01 evidence.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (force push;
merge or integration; gate opening; recording plan approval; push or PR other than once for the complete W1 package); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A finding that requires editing a protected architecture or owner document; a claim decidable only at a different SHA (re-pin).

## Risk and rollback

Preserve historical findings and issue scoped corrections only (MP:548); revert the document delta.
