# PLAN T-IGX-140-B - II-W1-02 documentation and code reconciliation

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-02` (`_wt/intergrax/ii-w1-02`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:516). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Reconcile historical II-AUD-01..07 (MP:3252-3258) and current documents against actual source and owner evidence at the accepted Foundation SHA. Distinguish code presence, wiring and behavior. Final acceptance per the package block: II-AC-01 (see flags).

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-01 accepted (MP:528).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-02_RECONCILIATION.md`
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
- Prior proposal `.tmp/proof/II-ORCH-20261204/T7/II-W1-02_RECONCILIATION_PROPOSAL.md` (26 rows, old SHA, no tests run, unverified): input only. Replay every row; do not copy a verdict.

## Reproduction commands

Run from the execution worktree, one `uv` process at a time. Search hit counts and exit codes are recorded.

```bash
git grep -n "II-AUD-0" -- docs governance
git grep -nE "WorkerGoalEvaluationService|WorkerExecutionDispatchService|WorkerBudgetAdmissionService|WorkerRecoveryOrchestrationService|UnavailableWorkerRecoveryReplanPort" -- intergrax agents applications tests docs
git grep -nE "InMemoryPolicyLearningApprovalStore|RuntimeIntelligenceService|build_decision_verification_pipeline|SelfHealingDecisionEngine|build_delegated_subtask_service_factory" -- intergrax agents applications docs
git grep -niE "not implemented|NOT_STARTED" -- docs/project/architecture/AUTONOMOUS_WORK.md
uv run pytest tests/unit/autonomous_work/test_principal_binding.py -q -rfE
uv run python scripts/docs/check_docs_domain_pairs.py
```

## Test contract

One pytest process (command above); the result is recorded as observed. A failure is not fixed.
Ticket validators: `plan_digest.py`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py --plan`,
`check_docs_domain_pairs.py`, `uv run python -m scripts.governance.igx_gov ticket`.

## Acceptance

- II-AUD-01..07 each has a finding with historical claim, current source evidence, verdict and proposed owner-specific correction (MP:536-540).
- Autonomous Work dispatch and recovery ports, authority and consumer dependencies have explicit supported dispositions (MP:540).
- Negative: no stale maturity promotion and no false claim of absent runtime (MP:542).
- Code presence, wiring and behavior are separate columns (MP:532); independently reproduced (MP:544).
- Corrections are proposals only; applying them needs a separate authorized ticket.
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Provider calls

DEC-29: zero live-provider calls, both before approval and during execution. No live infrastructure. Any need for a live call is an escalation.

## Flags and Operator decisions

- FLAG AC attribution (DEC-27, master plan section 8 row `MP:3238`): the package block names final II-AC-01, but the II-AC-01 row lists only II-W0-01, II-W0-03, II-W0-04, II-W1-04 and II-W9-05. This package supplies inputs only and claims no II-AC-01 evidence.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (push,
merge, gate opening, recording plan approval); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A finding that requires editing a protected architecture or owner document; a claim decidable only at a different SHA (re-pin).

## Risk and rollback

Preserve historical findings and issue scoped corrections only (MP:548); revert the document delta.
