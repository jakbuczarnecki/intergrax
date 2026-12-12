# PLAN T-IGX-140-D - II-W1-04 duplicate responsibility audit

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-04` (`_wt/intergrax/ii-w1-04`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:600). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Compare contracts, state, schedulers, cognition, decision and recovery mechanisms by concern and authority and bind one owner per concern. Traceability II-OPR-07, II-AC-01, II-INV-12.

## Capability moved forward

- Pillar: II-09 and II-08.
- Product behaviour: one owner of the verification verdict and of the proof receipt, and one owner of the recovery proposal, so a user-visible outcome cannot get two conflicting verdicts or two competing recoveries.
- Inventory rows (unaccepted candidate, `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`): C07, M27 (verification and ProofReceipt); C06, M23, M25, M39 (recovery).
- How this package moves it: Assigns one owner per concern and rejects duplicate design before any W2 or W3 write-set is bound.
- Downstream: II-W1-07 bindings for the W2 minimum verification and recovery work and W3 replanning.
- W1 changes no product behaviour.
- Runnable deliverable: none runnable. Output is one owner table that W2 tickets use as write-set and no-duplicate constraints.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-01 accepted (MP:612). Input: W0-04 deferrals (register row 9, F-W0A-10).
- Execution order in the W1 package (orchestrator decision 2026-12-05; master plan dependencies bind): E (II-W1-05) -> C (II-W1-03) -> B and D (II-W1-02, II-W1-04, minimal) -> F (II-W1-06) -> G (II-W1-07).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-04_OVERLAP_MATRIX.md`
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
git grep -nP "^class (PlanStep|ToolRegistry|ProofReceipt|VerificationResult)\b" -- intergrax agents applications
git grep -nP "^class \w*(Orchestrator|Scheduler|Ledger|Registry|PolicyEngine|DecisionEngine)\b" -- intergrax
git grep -nE "ExecutionAuthorityPolicy|RunBudget" -- intergrax
uv run pytest tests/unit/autonomous_work/test_principal_binding.py tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py -q -rfE
```

## Required owner rows and negative checks

Each row appears in the matrix with one owner, source evidence and the negative check result (MP:616, MP:626).

| Concern | Inventory rows | Search | Negative check: reject |
|---|---|---|---|
| State stores | M25, M29, M37 | `git grep -nP "^class \w*(Store\|Repository)\b" -- intergrax` | a proposed second durable store for a state concern that already has an owner |
| Scheduler / queue | M37 | `git grep -nP "^class \w*(Scheduler\|Queue)\w*" -- intergrax` | a proposed second scheduler or work queue |
| Cognition carriers | M08, W3-2 | `git grep -nP "^class \w*(Cognition\|Cognitive\|Reasoning)\w*" -- intergrax` | a proposed second carrier for the same cognition state (also check the symbols in the M08 `code` column) |
| Policy store | M29 | `git grep -nP "^class \w*(PolicyStore\|ApprovalStore\|PolicyRegistry)\w*" -- intergrax` | a second policy store |
| Goal identity | M01, C01 | `git grep -nP "^class \w*Goal(Id\|Identity\|Revision)?\b" -- intergrax` | a second goal identity |
| Lifecycle / control plane | M37, M39 | `git grep -nP "^class \w*(Lifecycle\|ControlPlane)\w*" -- intergrax` | a second lifecycle or control plane |

(The `\|` in the table cells is Markdown escaping for `|`.)

## Required W0 deferral outputs

Recorded at `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-A_CLOSURE_MATRIX.md:31`; the matrix contains one section per item:

- II-W0-04 row 9, inter-agent coordination ownership, forbidding a second collaboration bus (`II-W0-04_SEMANTIC_OWNERSHIP.md:21`): W1 verification result.
- II-W0-04 row 23, which is F-W0A-10, cross-domain capability acceptance, record-only (`II-W0-04_SEMANTIC_OWNERSHIP.md:35`): current status; acceptance stays pending W0-05/06 adoption and is not granted here.
- `II-INV-05` message-extension ownership: W1 verification result.

## Test contract

One pytest process (command above), recorded as observed. EVOL-X owner rules referenced at MP:630 are applied as a review checklist in the matrix; no EVOL-X command is bound by this plan.
Ticket validators: see "Validator commands".

## Acceptance

- `II-W1-04_OVERLAP_MATRIX.md` holds the owner table; each row states the write-set paths and no-duplicate constraint a W2 ticket takes over directly.
- Overlap/conflict matrix with source evidence and one owner per concern; no second owner or runtime planned (MP:620-622).
- Every proposed extension is assigned to an existing owner or a justified new capability without competing authority (MP:624).
- Negative: reject a second lifecycle, policy store, goal identity or control plane (MP:626).
- Each same-named type above has a verdict: same concern or name collision only. Independently reproduced (MP:628).
- AC evidence contribution (MP:636, MP:3238): II-W1-04 contributes evidence to II-AC-01; it does not complete or accept the criterion.
- The three W0 deferrals (II-W0-04 row 9; II-W0-04 row 23 / F-W0A-10; II-INV-05 message-extension ownership) each have a recorded result.
- Every required owner row has its negative check recorded.
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Validator commands

One command per step, from the execution worktree.

1. `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-140-D.md` (output equals the ticket `Plan digest`).
2. `uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-140-D.md --plan governance/tickets/plans/PLAN_T-IGX-140-D.md` (run at execution start; it cannot pass before an Operator approval is recorded).
3. `uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-140-D.md --plan governance/tickets/plans/PLAN_T-IGX-140-D.md`
4. `uv run python scripts/docs/check_docs_domain_pairs.py`
5. `uv run python -m scripts.governance.igx_gov ticket`

## Regression scope

MP:630 scope, selected under EVOL-X / ENT-AUDIT-X:

- Selected: tier gate `tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py` in the pytest command and the owner-row negative checks; `uv run python scripts/docs/check_docs_domain_pairs.py`; `git diff --name-only <FOUNDATION_SHA>...HEAD -- intergrax agents applications` (expected empty).
- N/A: EVOL-X change workflow (`scripts/qualification/evol_x_*.py`): no product change-set. ENT-AUDIT-X control matrix (`docs/project/maintainers/qualification/ent_audit_x/ANNEX_C_CONTROL_MATRIX.md`): no runtime, security or tenant behaviour changes.

## EQO C01-C25 applicability

Bound to the classification accepted by the EQO owner in `governance/tickets/T-IGX-079-F.md` R6, proposal `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` section 6.0.2: REQUIRED C08, C10, C11, C12, C13, C15, C16, C17, C19, C22; SCOPED (finite obligations of section 6.4) C01, C02, C03, C04, C05, C07, C09, C14, C18, C20, C21, C23; INHERITED C06, C24; NO_ADDITIONAL_GATE C25. This plan defines no new classification; matrix status is not satisfaction. These EQO ids are not inventory contract rows C01-C10. How the criteria show in this package:

- EQO-C08: second owner, runtime or control plane is rejected.
- EQO-C11: every result records the exact source SHA.
- EQO-C12: every exclusion or unrun item is listed with reason; only the Operator authorizes an exclusion.
- EQO-C13: a failure or missing item is recorded as such, never treated as accepted.
- EQO-C16: authority owner row and negative check.
- EQO-C18: each residual finding names a proposed owner.
- EQO-C19: fresh-session `independent-quality-auditor` reproduction.
- EQO-C22: MP wins on conflict; conflicts are escalated.
- EQO-C23: matrix cites existing qualification instead of repeating it.
- Criteria not listed above keep their section 6.0.2 class. A REQUIRED criterion with no subject in this write set is reported as `no subject in this package` in the result; it is not reclassified.

## Sources

Inventory (unaccepted candidate) `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`, cited by row id. DEC-xx are defined in `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC-04 :315, DEC-05 :316, DEC-06 :317, DEC-13 :324, DEC-15 :326, DEC-18 :329, DEC-22 :333, DEC-27 :338, DEC-29 :340).

## Provider calls

Plan rule: zero live-provider calls, both before approval and during execution. No live infrastructure. Any need for a live call is an escalation.

## Flags and Operator decisions

- AC attribution (DEC-27, MP:3238): II-W1-04 is a listed II-AC-01 contributor; the criterion is not completed by this package.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (force push;
merge or integration; gate opening; recording plan approval; push or PR other than once for the complete W1 package); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A concern with two competing owners that the matrix cannot resolve (owner decision); a proposed new capability duplicating an existing mechanism.

## Risk and rollback

Reject duplicate design and reassign scope (MP:632).
