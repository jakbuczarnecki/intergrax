Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# IIS-W2-06 Goal to verified outcome on the shared host path (phase A candidate)

Base `8623c90d31`. Tests have since been run locally as diagnostics on the integration branch, which is not acceptance. Nothing here is verified or accepted.

## Path

All parts are composed by `build_harness_host_runtime`; no second store, planner, verifier or controller was added.

| Step | Code | Condition |
| --- | --- | --- |
| Goal enters the run | `nexus_loop.py` resolves it after intake and passes `accepted_goal` to planning | `accepted_goal_source` and a task with `accepted_goal_ref` |
| Goal checkpoint | recorded after the first checkpoint, progress after verification, restored on resume | checkpoint store |
| Revised plan | `graph_runner.py` `on_plan_revised` writes a checkpoint; verification reads the accepted revision | GraphExecutor revision |
| Verification | `graph_runner.py` `_verify_goal`: node results go to the criteria their step covers, last outcome of a node | `goal_criterion_recipes`; without one a criterion stays unverified |
| Outcome | `nexus_loop.py` `_commit_goal_outcome`, one record per tenant, run and goal; codec so it survives restart | terminal task state |
| Council | `decision_wiring.deliberate_through_decision_gate`; `HarnessHostRuntime.decision_wiring` | host passes `council`; the graph-final phase calls it for a conflicting `alternative_group` (II-W4-05 section 7) |
| Consumer contract | `contracts/goal_consumption.py`, `consume_goal(execution, request)`; unknown cost is `None` | any host |
| LKW | `app.state.submit_goal(request, payload)` through the shared goal consumer adapter (authenticated human only) | refuses today, see gaps |

A host that supplies no goal behaves as before. A recipe without a source, or a backend that cannot use the source, raises at composition.

## Wiring of other items carried on this branch

| Item | Wired (live caller) | Without a live caller |
| --- | --- | --- |
| IIS-W4-07 follow-up | plan revision checkpoint, non-progress stop without run retry | verified criteria for the non-progress check |
| IIS-W6-02 | recovery settings and admission through host execution, typed failure classification | `policy_blocked`, `has_unknown_side_effect`, `identical_failure`, `progress` are not passed: the runner does not reliably know them |
| IIS-W8-01 | root execution admission with explicit queue settings | `on_backpressure` |
| IIS-W8-03 | unusable resume checkpoint refused in coordinator, task control and the route; the run returns a FAILED result with `resume_refusal` | expired ledger actions (unchanged, see the W8-03 note) |
| IIS-W6-08 | run retry through `select_run_recovery`, `controlled_stop_reason` when it stops, bounded graph wait | `reserved_escalation_request`: the graph runner holds no `PolicyDecision`, so nothing is escalated; `intake_runner.py` `handle_human_escalation` gets no `reservation` or `recovery`, no existing record holds them |

The worker path (`nexus_worker_execution.py`, not changed) reports the resume refusal as a failed tool result with the error type, and marks the run failed.

## Gaps and open decisions

- `runtime/nexus/execution/graph_executor.py`, `_observe_progress`: `goal_completion=None` is the line to feed verified criteria to non-progress. Verification runs after `execute`, so they are not available there today.
- Council: no `DecisionProfile` flag asks for it; a run calls it only for a conflicting `alternative_group` and only when the host passes `council`.
- Failed and early results (graph failure, human pause) carry no goal completion, so no goal outcome is committed for them.
- Verification results are not persisted; a resumed run verifies again.
- `consume_goal` takes `total_tokens` from `TaskResult.summary.metrics`; it stays `None` when the sum is zero or
  any execution was unmeasured. The direct agent path fills no metrics, so it reports `None`.
- Council participant tokens are not in that metric; a run with a council reports less than it used. Not changed.
- LKW composes no `accepted_goal_source`: passing one needs `host/host_runtime_composition.py`, outside the write scope. A goal request is refused with `accepted_goal_unavailable`.
- LKW STRICT tenant binding for background work: open product decision, behaviour unchanged.
- DEC-10 (evaluator independence) open. No host implements `CitedReceiptProvider` or `ReceiptDigestResolver` (IIS-W6-07).
- The restore path skips launcher admission; events and lineage carry no goal (IIS-W2-02).

## Goal task enrichment (update 2027-01-01)

- `app.state.submit_goal` enriches the goal task once with the host's task enricher. LKW already did (`LocalWorkspaceTaskExecutor`); the governed contractor now does (`HostTaskExecutionExecutor` over the same guarded execution). Test: `tests/unit/applications/governed_contractor/test_iis_w3_05_gca_goal_replan.py`.
- The benchmark harness runs its goal task on `runtime.execution` without an enricher, as its baseline task does.
- Open, unchanged here: a host with post-run governance (strict governed contractor) ends every goal run `FAILED` with `post-run governance: blank agent_id`, because a goal task names no agent.
- Open: `GoalConsumptionResult.plan_revision` was `None` on the governed contractor goal run, also after an applied revision.

## Protected paths

Read against `governance/merge_policy/protected_paths.yaml`: no changed file is Operator-tier or elevated.

## Tests

`tests/integration/runtime/execution/test_iis_w2_06_goal_to_verified_outcome.py`, `tests/unit/applications/shared/test_iis_w2_06_consume_goal.py`, `tests/unit/applications/shared/test_iis_w2_06_resume_refusal.py`. The task control re-read refusal and the retry stop reason have no case of their own.

The denied effect is simulated by an agent that raises `PermissionError`; the restart case reopens the finalization store, not a process.

## Phase B with real providers

- A real model planner and agent on a goal with several criteria, including one revision of the plan.
- An independent semantic evaluator on a different provider and model than the producer.
- A denial from the real authorization port around a real side effect.
- A process killed between execution and outcome commit, then resumed.
- One goal through the LKW host once it composes a source.
