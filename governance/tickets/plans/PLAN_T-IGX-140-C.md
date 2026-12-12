# PLAN T-IGX-140-C - II-W1-03 runtime connectivity audit

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-03` (`_wt/intergrax/ii-w1-03`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:558). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Trace a representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification, from admission to outcome. Requirements II-03, II-OPR-01.

## Capability moved forward

- Pillar: II-02, II-06 and II-09.
- Product behaviour: goal -> validated NexusPlan -> authorized tool call -> canonical evidence -> verification verdict on one product host.
- Inventory rows (unaccepted candidate, `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`): C01, M02, M03, M04, M05, M15, M16, W2-1, W2-2, W2-3, W2-4, W2-5, W2-6; the missing link is M26 (decision verification pipeline, NO_CONSUMER_FOUND).
- How this package moves it: Shows by run-time probes which links of the chain are connected and names each missing link with a reproducible probe.
- Downstream: II-W2-06 (reference-case end to end) and the W2 wiring packages bound by II-W1-07.
- W1 changes no product behaviour.
- Runnable deliverable: runnable goal-to-verdict connectivity probe `tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py` with real output.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-01 accepted (MP:570). Authorized viable environment for admitted runtime probes (MP:156).
- II-W1-05 (T-IGX-140-E) accepted: it lands `testing_support` first (package sequencing, stricter than MP:570).
- Execution order in the W1 package (orchestrator decision 2026-12-05; master plan dependencies bind): E (II-W1-05) -> C (II-W1-03) -> B and D (II-W1-02, II-W1-04, minimal) -> F (II-W1-06) -> G (II-W1-07).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_CONNECTIVITY_MAP.md`
- `tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py`
- `governance/tickets/T-IGX-140-C.md`
- `governance/tickets/plans/PLAN_T-IGX-140-C.md`

Read-only: `intergrax/`, `agents/`, `applications/`, every existing test and `testing_support` module (new code only at the paths above; `intergrax/` never imports it). Proof files only under `.tmp/proof/T-IGX-140-C/<run>/`.
Out of scope: product code, existing tests, dependencies, environment, gate records, register rows, master plan edits.

## Facts to check

Source: II-W1-01 candidate inventory section 1 and test list at 3f24b7bd (unaccepted; hypotheses to replay against the
accepted II-W1-01 output, not evidence). Reachability there is static and over-approximated.

- Statically reachable, to be confirmed at run time: `TaskPlanner`, `NexusPlanningRunner`, `ExecutionRuntime`, `ToolRuntime`, `ToolRegistry`, `HandoffCoordinator`, graph executor, orchestration topology submission and its default port builder. Several of these read "exists, not verified working".
- Unbound or consumer-less: the four Worker services in `intergrax/autonomous_work/`, `UnavailableWorkerRecoveryReplanPort`, `build_decision_verification_pipeline`, `SelfHealingDecisionEngine`, `GovernedSelfHealingOrchestrator`, `SelfHealingWorkflowOrchestrator`, `execute_external_effect_compensation`, `DefaultUclReferenceReader`, `execute_council_deliberation`, `LocalExecutionCapacityAdmission`, `BackgroundActiveWorkController`, `build_delegated_subtask_service_factory`, `request_replan`.
- M21 context compaction is wired only through the no-op strategy; external effect reconciliation reaches `governed_contractor_application` only.
- Failing wiring tests to diagnose: strict composition rejects vector store `inmemory` (legal queue worker, 3 items); strict RAG posture without embedding binding (`test_package_wiring.py`); long-running notification needs an injected adapter (`intergrax/runtime/long_running/coordinator.py:63-65`, state_x R3 and debug g6); contractor profile enables OTEL with an empty OTLP endpoint (gr10 r13 r3, 7 items include the topology host e2e); frozen R2 Final suite inside a nested uv run (npsc5e r3, cause unknown).
- Approval store `InMemoryPolicyLearningApprovalStore` (`intergrax/applications/_shared/adaptive_wiring.py:82`): does not survive restart.

## Reproduction commands

Run from the execution worktree, one `uv` process at a time. Search hit counts and exit codes are recorded.

Reference host: `applications/governed_contractor_application` (host chain of inventory row W2-2 reaches its `host/factory.py`). Reference goal: request with capability `external_contractor.adapt`, message `hello`. Entrypoint: the host HTTP `/run` route.

Finding F-C-1 (required, open): P0 is the only positive admission-to-outcome command bound here. It asserts HTTP 200 and state `completed`; it asserts neither a validated NexusPlan nor a verification verdict, and the same host's canonical-execution tests state that `adapt` does not root-call Nexus `handle_task`. No existing positive command for goal -> validated plan -> tool -> evidence -> verdict has been identified. The package must confirm or refute this and report the missing link (M26).

Disposition (orchestrator decision 2026-12-05): if no positive path exists, the probe proves the absence (strict `xfail` naming the missing link), this package reports it as a measured finding and hands it to a W2 ticket input. No product wiring is built here, and acceptance does not require a positive path.

```bash
git grep -nE "ExecutionRuntime|NexusPlanningRunner|ToolRuntime|build_decision_verification_pipeline" -- intergrax agents applications
git grep -nE "TaskPlanner|ToolRegistry|HandoffCoordinator" -- intergrax agents applications
git grep -nE "WorkerGoalEvaluationService|WorkerExecutionDispatchService|WorkerBudgetAdmissionService|WorkerRecoveryOrchestrationService|UnavailableWorkerRecoveryReplanPort" -- intergrax agents applications
git grep -nE "SelfHealing[A-Za-z]*|build_delegated_subtask_service_factory" -- intergrax agents applications
git grep -nE "execute_council_deliberation|LocalExecutionCapacityAdmission|BackgroundActiveWorkController|execute_external_effect_compensation|DefaultUclReferenceReader|request_replan" -- intergrax agents applications
```

New probe to build first: `tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py`. It drives the reference host `/run` offline with the fixtures of the host smoke module, asserts admission and completion, and asserts a validated plan and a verification verdict from canonical evidence; a link that is absent is a strict `xfail` naming the missing link, never a mocked pass. Command: `uv run pytest tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py -q -rxfE --tb=short`.

Existing probes, one command per probe (node ids not executed by this plan):

- P0 positive admission to outcome: `uv run pytest applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py::test_governed_contractor_backend_run -q -rfE --tb=short`
- W2-1 host/Execution entry: `uv run pytest applications/governed_contractor_application/tests/host/test_governed_contractor_canonical_execution.py::test_governed_contractor_http_root_uses_canonical_execution_facade -q -rfE --tb=short`
- W2-2 planner/validator: `uv run pytest tests/unit/runtime/nexus/planning/test_plan_validator.py tests/unit/runtime/planning/test_task_planner_ordering.py -q -rfE --tb=short`
- W2-3 authorized tool path: `uv run pytest tests/unit/agents/authoring/test_step_loop.py tests/unit/runtime/governance/test_gr13_governance_evidence_gep_emission.py tests/unit/runtime/kernel/test_step_kernel.py -q -rfE --tb=short`
- W2-4 canonical evidence: `uv run pytest tests/unit/agents/test_uaep_executor.py tests/unit/proofs/receipts/test_proof_receipt_recording.py tests/unit/runtime/security/test_sec_ent.py -q -rfE --tb=short`
- W2-5 minimum verification: `uv run pytest tests/unit/runtime/test_decision_verification_composition.py tests/qualification/control_planes/ctrl_x/test_ctrl_x_r2_evaluation_plane.py -q -rfE --tb=short`
- W2-6 durable recovery: `uv run pytest tests/unit/applications/test_reliability_profile.py tests/unit/debug/test_g6_api.py tests/unit/runtime/long_running/test_partial_results.py -q -rfE --tb=short`
- Tool-path adjacent failing modules: `uv run pytest tests/unit/runtime/hooks/test_tool_and_selection_hooks.py tests/unit/runtime/nexus/tools/test_parallel_batch_pattern.py tests/unit/tools/test_external_tool_plugin.py -q -rfE --tb=short`
- Wiring diagnosis (the g6 and partial-results modules run in W2-6; gr13 in W2-3): `uv run pytest applications/legal_application/tests/host/test_legal_queue_worker_wiring.py tests/unit/applications/test_package_wiring.py tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py tests/unit/runtime/architecture/test_npsc5e_r3_child_fanout_partial_recovery.py --deselect tests/unit/runtime/architecture/test_npsc5e_r3_child_fanout_partial_recovery.py::test_mandatory_frozen_suite_passes -q -rfE --tb=short`

The nested-`uv` node `tests/unit/runtime/architecture/test_npsc5e_r3_child_fanout_partial_recovery.py::test_mandatory_frozen_suite_passes` is deselected by default. It runs only if the ticket environment admits a nested process; any `.venv` it creates in the worktree is removed.

## Test contract

One pytest process per probe command above, never concurrently. Goal-trace probes are existing admitted tests or entrypoints; exact node ids and raw output go to `.tmp/proof/T-IGX-140-C/<run>/` with digests in the index. The only new code is `tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py`.
Ticket validators: see "Validator commands".

## Acceptance

- `II-W1-03_CONNECTIVITY_MAP.md` holds the probe index (node id, command, result, digest) and, per missing link, the W2 input (paths, verifying command, owner).
- Trace from admission to outcome with unbound ports and bypass candidates identified (MP:580).
- The trace shows the actual authoritative entrypoint and effects, or a reproducible missing link (MP:582).
- Negative: reject mock-only wiring proof, direct adapter invocation and unverifiable identity (MP:584).
- Identity and receipt references per probe (MP:578); independently reproduced, auditor re-runs a sample (MP:586).
- W2-1 (host/Execution entry): the connectivity map records probe, result, connected or missing link, and source/test evidence (MP:80, MP:84).
- W2-2 (planner/validator): the connectivity map records probe, result, connected or missing link, and source/test evidence (MP:80, MP:84).
- W2-3 (authorized tool path): the connectivity map records probe, result, connected or missing link, and source/test evidence (MP:80, MP:84).
- W2-4 (canonical evidence): the connectivity map records probe, result, connected or missing link, and source/test evidence (MP:80, MP:84).
- W2-5 (minimum verification): the connectivity map records probe, result, connected or missing link, and source/test evidence (MP:80, MP:84).
- W2-6 (durable recovery): the connectivity map records probe, result, connected or missing link, and source/test evidence (MP:80, MP:84).
- F-C-1 is confirmed or refuted with a reproducible command.
- The new probe runs and its real output shows every link as connected or strict `xfail` with the missing link.
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Validator commands

One command per step, from the execution worktree.

1. `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-140-C.md` (output equals the ticket `Plan digest`).
2. `uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-140-C.md --plan governance/tickets/plans/PLAN_T-IGX-140-C.md` (run at execution start; it cannot pass before an Operator approval is recorded).
3. `uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-140-C.md --plan governance/tickets/plans/PLAN_T-IGX-140-C.md`
4. `uv run python scripts/docs/check_docs_domain_pairs.py`
5. `uv run python -m scripts.governance.igx_gov ticket`

## Regression scope

MP:588 scope, selected under EVOL-X / ENT-AUDIT-X:

- Selected: the probe commands, the wiring diagnosis and the tier gate `uv run pytest tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py -q -rfE`; `uv run python scripts/docs/check_docs_domain_pairs.py`; `git diff --name-only <FOUNDATION_SHA>...HEAD -- intergrax agents applications` (expected empty).
- N/A: EVOL-X change workflow (`scripts/qualification/evol_x_*.py`): no product change-set. ENT-AUDIT-X control matrix (`docs/project/maintainers/qualification/ent_audit_x/ANNEX_C_CONTROL_MATRIX.md`): no runtime, security or tenant behaviour changes.

## EQO C01-C25 applicability

Bound to the classification accepted by the EQO owner in `governance/tickets/T-IGX-079-F.md` R6, proposal `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` section 6.0.2: REQUIRED C08, C10, C11, C12, C13, C15, C16, C17, C19, C22; SCOPED (finite obligations of section 6.4) C01, C02, C03, C04, C05, C07, C09, C14, C18, C20, C21, C23; INHERITED C06, C24; NO_ADDITIONAL_GATE C25. This plan defines no new classification; matrix status is not satisfaction. These EQO ids are not inventory contract rows C01-C10. How the criteria show in this package:

- EQO-C08: probes record any identity or authority bypass as a critical finding.
- EQO-C11: every result records the exact source SHA.
- EQO-C12: every exclusion or unrun item is listed with reason; only the Operator authorizes an exclusion.
- EQO-C13: a failure or missing item is recorded as such, never treated as accepted.
- EQO-C14: failing wiring modules are diagnosed.
- EQO-C15: probes record any fallback taken; no fallback counts as wiring proof.
- EQO-C16: trace checks that Execution is the entry authority.
- EQO-C17: probes record tenant identity; unverifiable identity is rejected.
- EQO-C18: each residual finding names a proposed owner.
- EQO-C19: fresh-session `independent-quality-auditor` reproduction.
- EQO-C22: MP wins on conflict; conflicts are escalated.
- Criteria not listed above keep their section 6.0.2 class. A REQUIRED criterion with no subject in this write set is reported as `no subject in this package` in the result; it is not reclassified.

## Sources

Inventory (unaccepted candidate) `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`, cited by row id. DEC-xx are defined in `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC-04 :315, DEC-05 :316, DEC-06 :317, DEC-13 :324, DEC-15 :326, DEC-18 :329, DEC-22 :333, DEC-27 :338, DEC-29 :340).

## Provider calls

DEC-29: zero live-provider calls before approval. After approval only already configured providers, no new vendor. Proposed hard cap, Operator decision: at most 20 live calls, 100000 total tokens and USD 5 for the package, retries and failures counted; stop at the first limit reached.

## Flags and Operator decisions

- FLAG AC attribution (DEC-27, master plan section 8 row `MP:3238`): the package block names final II-AC-01, but the II-AC-01 row lists only II-W0-01, II-W0-03, II-W0-04, II-W1-04 and II-W9-05. This package supplies inputs only and claims no II-AC-01 evidence.
- Operator decision (DEC-29): provider-call cap below.

## Code authorization

- Orchestrator decision 2026-12-05: code inside the write set of an Operator-approved plan is approved code; "No unapproved code changes" (MP:576) forbids code outside it. All code of this package stays under `tests/` and `testing_support/`; zero product code. Binding only through the Operator digest approval of this plan.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (force push;
merge or integration; gate opening; recording plan approval; push or PR other than once for the complete W1 package); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A probe needs a product code change, a production side effect or production configuration; a mandatory W2 prerequisite is found absent (input to W1-07 sequence amendment); the provider cap would be exceeded.

## Risk and rollback

Hold affected packages until wired or re-planned (MP:590).
