# PLAN T-IGX-140-D - II-W1-04 duplicate responsibility audit

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-04` (`_wt/intergrax/ii-w1-04`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:600). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Compare contracts, state, schedulers, cognition, decision and recovery mechanisms by concern and authority and bind one owner per concern. Traceability II-OPR-07, II-AC-01, II-INV-12.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-01 accepted (MP:612). Input: W0-04 deferrals (register row 9, F-W0A-10).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-04_OVERLAP_MATRIX.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-04_CONCERN_OWNERS.csv`
- `governance/tickets/T-IGX-140-D.md`
- `governance/tickets/plans/PLAN_T-IGX-140-D.md`

Read-only: `intergrax/`, `agents/`, `applications/`, `tests/`. Proof files only under `.tmp/proof/T-IGX-140-D/<run>/`.
Out of scope: product code, tests, dependencies, environment, gate records, register rows, master plan edits.

## Facts to check

Source: II-W1-01 candidate inventory section 1 and test list at 3f24b7bd (unaccepted; hypotheses to replay against the
accepted II-W1-01 output, not evidence). Reachability there is static and over-approximated.

- Same-named types: `PlanStep` (`intergrax/runtime/nexus/planning/task_planner.py`, `intergrax/supervisor/supervisor.py`); `ToolRegistry` (`intergrax/tools/registry/runtime.py`, `intergrax/tools/tools_base.py`); `ProofReceipt` (`intergrax/contracts/execution_evidence/receipt.py`, `intergrax/proofs/receipts/contracts.py`).
- `VerificationResult` three times: `intergrax/contracts/decision_verification.py`, `intergrax/contracts/execution_evidence/verification.py`, `intergrax/runtime/adaptive/verification_models.py`.
- Recovery: `SelfHealingDecisionEngine`, `GovernedSelfHealingOrchestrator`, `SelfHealingWorkflowOrchestrator`, `WorkerRecoveryOrchestrationService`, bounded replan consumption, `request_replan` (`intergrax/agents/authoring/decisions.py`).
- Learning and verification: `AdaptationEngine`, `AdaptationExecutor`, `PolicyLearningEngine`, `VerificationLoop`, decision verification pipeline, `StrategyKnowledgeEvolutionService`, `ProcessPatternMiner`.
- Selection, capacity, delegation: `StaticAgentDiscoveryStrategy`, `HierarchicalToolSelectionStrategy`, `LocalExecutionCapacityAdmission`, `BackgroundActiveWorkController`, run budget ledger (in-memory and durable), `WorkerBudgetAdmissionService`, `DelegatedSubtaskService`.
- Partial contracts: `GoalProgressProjection` (C05), `SelfHealingStrategyPerformanceExperience` (C08); NOT_FOUND: collaboration envelope (C04), II-OPR-01 consumption contract (C10).
- DEC-04: canonical Budget and ExecutionAuthorityPolicy owner paths (MP:826, MP:868) are derived here for binding in W1-07.
- Failing static scan relevant to authority: `tests/unit/autonomous_work/test_principal_binding.py::test_worker_contracts_contain_no_permission_grant_fields` (`intergrax/contracts/autonomous_work/capability_acquisition.py`).

## Reproduction commands

Run from the execution worktree, one `uv` process at a time. Search hit counts and exit codes are recorded.

```bash
git grep -nE "^class (PlanStep|ToolRegistry|ProofReceipt|VerificationResult)\b" -- intergrax agents applications
git grep -nE "^class \w*(Orchestrator|Scheduler|Ledger|Registry|PolicyEngine|DecisionEngine)\b" -- intergrax
git grep -nE "ExecutionAuthorityPolicy|RunBudget" -- intergrax
uv run pytest tests/unit/autonomous_work/test_principal_binding.py -q -rfE
```

## Test contract

One pytest process (command above), recorded as observed. EVOL-X owner rules referenced at MP:630 are applied as a review checklist in the matrix; no EVOL-X command is bound by this plan.
Ticket validators: `plan_digest.py`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py --plan`,
`check_docs_domain_pairs.py`, `uv run python -m scripts.governance.igx_gov ticket`.

## Acceptance

- Overlap/conflict matrix with source evidence and one owner per concern; no second owner or runtime planned (MP:620-622).
- Every proposed extension is assigned to an existing owner or a justified new capability without competing authority (MP:624).
- Negative: reject a second lifecycle, policy store, goal identity or control plane (MP:626).
- Each same-named type above has a verdict: same concern or name collision only. Independently reproduced (MP:628).
- II-AC-01 evidence: the section 8 row sub-obligation for II-W1-04 (MP:3238).
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Provider calls

DEC-29: zero live-provider calls, both before approval and during execution. No live infrastructure. Any need for a live call is an escalation.

## Flags and Operator decisions

- AC attribution (DEC-27, MP:3238): II-W1-04 is a listed II-AC-01 contributor; the criterion is not completed by this package.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (push,
merge, gate opening, recording plan approval); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A concern with two competing owners that the matrix cannot resolve (owner decision); a proposed new capability duplicating an existing mechanism.

## Risk and rollback

Reject duplicate design and reassign scope (MP:632).
