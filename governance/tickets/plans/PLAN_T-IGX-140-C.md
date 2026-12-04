# PLAN T-IGX-140-C - II-W1-03 runtime connectivity audit

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-03` (`_wt/intergrax/ii-w1-03`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:558). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Trace a representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification, from admission to outcome. Requirements II-03, II-OPR-01.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-01 accepted (MP:570). Authorized viable environment for admitted runtime probes (MP:156).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_CONNECTIVITY_MAP.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_PROBE_INDEX.csv`
- `governance/tickets/T-IGX-140-C.md`
- `governance/tickets/plans/PLAN_T-IGX-140-C.md`

Read-only: `intergrax/`, `agents/`, `applications/`, `tests/`. Proof files only under `.tmp/proof/T-IGX-140-C/<run>/`.
Out of scope: product code, tests, dependencies, environment, gate records, register rows, master plan edits.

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

```bash
git grep -nE "ExecutionRuntime|NexusPlanningRunner|ToolRuntime|build_decision_verification_pipeline" -- intergrax agents applications
git grep -nE "execute_council_deliberation|LocalExecutionCapacityAdmission|BackgroundActiveWorkController|execute_external_effect_compensation|DefaultUclReferenceReader|request_replan" -- intergrax agents applications
uv run pytest applications/legal_application/tests/host/test_legal_queue_worker_wiring.py tests/unit/applications/test_package_wiring.py tests/qualification/state_x/test_state_x_r3_auxiliary_durable_state.py tests/unit/debug/test_g6_api.py tests/unit/runtime/architecture/test_gr10_r13_r3_production_host_reliability_adoption.py tests/unit/runtime/architecture/test_npsc5e_r3_child_fanout_partial_recovery.py -q -rfE --tb=short
```

## Test contract

The pytest command above, one process. The npsc5e module starts a nested `uv run pytest`; run it only if the nested process is admitted by the ticket environment, and remove any `.venv` it creates in the worktree. Goal-trace probes are existing admitted tests or entrypoints; exact node ids and raw output go to `.tmp/proof/T-IGX-140-C/<run>/` with digests in the index. A probe that needs new code is not written.
Ticket validators: `plan_digest.py`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py --plan`,
`check_docs_domain_pairs.py`, `uv run python -m scripts.governance.igx_gov ticket`.

## Acceptance

- Trace from admission to outcome with unbound ports and bypass candidates identified (MP:580).
- The trace shows the actual authoritative entrypoint and effects, or a reproducible missing link (MP:582).
- Negative: reject mock-only wiring proof, direct adapter invocation and unverifiable identity (MP:584).
- Identity and receipt references per probe (MP:578); independently reproduced, auditor re-runs a sample (MP:586).
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Provider calls

DEC-29: zero live-provider calls before approval. After approval only already configured providers, no new vendor. Proposed hard cap, Operator decision: at most 20 live calls, 100000 total tokens and USD 5 for the package, retries and failures counted; stop at the first limit reached.

## Flags and Operator decisions

- FLAG AC attribution (DEC-27, master plan section 8 row `MP:3238`): the package block names final II-AC-01, but the II-AC-01 row lists only II-W0-01, II-W0-03, II-W0-04, II-W1-04 and II-W9-05. This package supplies inputs only and claims no II-AC-01 evidence.
- Operator decision (DEC-29): provider-call cap below.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (push,
merge, gate opening, recording plan approval); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A probe needs a code change, a production side effect or production configuration; a mandatory W2 prerequisite is found absent (input to W1-07 sequence amendment); the provider cap would be exceeded.

## Risk and rollback

Hold affected packages until wired or re-planned (MP:590).
