# IIS-W2-03 - Goal authorization and budget (phase A candidate)

State: candidate prepared in phase A. No test was executed; nothing here is accepted or qualified.
Base: `379e8404b3` (W2-02 `478a071e1d` plus `ii-bundle-03` and `ii-w5-07-budget`). Prefix `rx/` = `intergrax/runtime/execution/`.

## Changed

| Gap | Change | Where |
| --- | --- | --- |
| Internal root entry skipped the goal check | `execute_root_task` applies the goal check, binds `goal_ref`, records admission evidence; optional `accepted_goal_source` | `rx/orchestration.py`, `rx/authority/goal_admission.py` |
| Child policy could widen | every resolution is checked against the immediate parent and its own delegation evidence, before mint and grant | `rx/authority/narrowing.py`, `rx/child.py` |
| Ports dropped the configured policy | `authority_policy` accepted by the three work ports and their factories | `rx/execution_work_port.py`, `rx/catalog_tool_child_work_port.py` |
| Goal root without a workspace | refused (`workspace_unavailable`); goal-less roots unchanged | `rx/authority/goal_admission.py`, `rx/nexus_host_execution.py`, `rx/orchestration.py` |
| Reservation could leak after grant | everything after the grant is guarded; a failed release is attached as a note to the original error | `rx/child.py` |
| No way to compose the goal source | optional `accepted_goal_source` on the harness host; STRICT refuses it without the strict serving tenant binding | `intergrax/applications/_shared/harness_host_runtime.py`, `rx/authority/goal_source_composition.py` |

Elevated path `rx/authority/policy.py`: not changed. The bound lives in the new `rx/authority/narrowing.py`.
No ADR or contract found that permits widening; `ADR-AW-001.md:145` states authority may never self-expand.

## Behaviour notes

- A child that requests no budget shares the parent pool (`DefaultSharedPoolBudgetPolicy`, mode SHARED); it gets no reservation of its own.
- Adapted test: `test_child_runner_uses_injected_custom_policy` relied on widening (`plugin-scope` under `read, write, delete`); the custom policy now returns `read`.
- No goal store exists (W2-05): without a source every goal-bound task stays refused.

## Closed by the extended write scope

| Item | Change |
| --- | --- |
| Restore bypassed root authority admission | the separate restore branch is deleted; fresh and restored roots share one path: identity admission, `RootExecutionAuthorityAdmissionPort`, canonical intake, with the recorded run/attempt/execution ids |
| Held capacity leaked on refusal | a held root permit is wrapped release-once and released by `HostTaskExecution` on every exit (both paths) |
| Duplicate goal check in the host | `rx/host_task.py` uses `rx/authority/goal_admission.py`; the three copies are deleted |
| Admission request had no goal field | optional `goal_ref` on the request, set by the launcher from a constructor argument; evidence only, no admission rule reads it |
| Work port wiring dropped a policy | optional `authority_policy` on both production builders |

**Elevated path:** `intergrax/runtime/governance/default_root_execution_launcher.py` changed (`goal_ref` pass-through; plus the formatter and a `UP046` noqa that the commit hook requires). Publication needs its independent review record.

## Root authority bound (correction after `14674816bf`)

Defect fixed: a restricted-and-empty recorded authority (disjoint scopes, unknown current) was replaced by the host default scopes. `rx/host_root_launch_evidence.py` now computes the recorded ceiling, admission is asked for the recorded scopes, and `rx/host_root_execution_intake.py` caps admission's result with `narrow_resume_execution_authority`. Refusals are failed results with `root_authority_refusal` metadata, before the runtime starts; a held permit is released once.

| Recorded authority | Result |
| --- | --- |
| restricted-and-empty (current, checkpoint, or their intersection), fresh or restored | refused `recorded_authority_empty` |
| scoped | admission result intersected with it; nothing left: refused `admitted_authority_outside_record` |
| unrestricted | admission is asked for the host default scopes and its result applies. It is not a widening: the record allows everything, so any admitted authority is within it, and admission still decides |
| None, `restore_existing_execution` | admission must allow, the root runs with unknown (empty) authority, as before `14674816bf` |
| None, checkpoint resume without restore | admission's result for the default scopes, as the fresh path gave before `14674816bf` |
| None, fresh | unchanged |

- Fresh roots with explicit restricted-and-empty authority are now refused too. It is distinct from None; no production caller sets it on a new task (the only writer is resume narrowing, `intergrax/runtime/long_running/coordinator.py:213`).
- A restored root can be refused now although it ran before. A port is always composed (`_root_authority_admission` is required), so no default was added.
- Adapted gate `test_host_q4_host_task_uses_execution_runtime`: the host no longer calls the facade itself; the gate now requires that and checks the facade call in the intake.

## Left as is

| Item | State |
| --- | --- |
| Port callers | `mcp_server_engine.py` and `production_agent_capability_runtime.py` hold no configured policy, so they are unchanged and use the strict default, not a configured stricter policy |
| LKW STRICT host composes no strict tenant binding | unchanged, stays fail-closed; product decision (no `ServingRuntimeHandoff`, caller principal for background work) |

## Proposals only (side-effect rules for user principals; no LKW file changed)

- No allow rule was added to `product.yaml` or `indexing_governance.py`: any such rule grants what is refused today.
- Tightening candidates, each able to refuse work that runs today: guarded execution for the background worker (`background_worker_factory.py`); Execution admission for managed-workspace purge (`knowledge_materialization_purge.py`); moving ask model calls and live connector reads inside Execution (`ask_service.py`, `hybrid_ask_service.py`, `hybrid_ask_execution.py`).

## Phase B

- Run `tests/qualification/host_01/`, `tests/unit/runtime/execution/test_host_task_revision_reentry.py`, `tests/unit/runtime/execution/authority/`, `tests/unit/runtime/execution/test_goal_execution_binding.py`, the EE-B3 child authority gates, the UE-8P2 composition tests and the host governance admission gates.
- Type check; architecture gates for the new modules.

## Boundary tests (local, diagnostic only)

`authority/test_iis_w2_03_admission_boundary.py` (tool scope policy checked before each effect), `budget/test_iis_w2_03_goal_reservation.py` (reservation before admission, settlement) and `budget/test_iis_w5_07_single_ledger_gate.py`. The tool invoker reads the scope policy and side-effect authorization, not the child's `ParentExecutionAuthority` scopes.

## Open: shared child of an exhausted run

A child that declares no reservation is still admitted when the run's budget is spent; the delegate starts and
only its spending is refused. Refusing it at the grant contradicts existing tests that expect that admission
(`authority/test_iis_w2_03_child_budget.py`, `budget/test_ecs_s5_42_p24_ledger_holds.py`).

## Hosted run (local tests, not a qualification)

`tests/unit/applications/test_iis_w3_05_hosted_goal_run.py` (`test_an_exhausted_run_budget_denies_the_goal_work`): nothing is granted past the budget.

Repaired: a consumption past the grant inside a graph run ends it with a failed `TaskResult`, stop reason `budget_exhausted` (also as the goal end reason); no accepted outcome. `test_a_goal_run_that_spends_its_budget_ends_with_a_typed_outcome`. Open: a denial during planning, before any graph runs, and a refused child budget reservation still raise.
