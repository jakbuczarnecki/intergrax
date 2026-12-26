Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# IIS-W6-04 Global strategy revision

State: candidate prepared in phase A. Tests written, not run. Base `eb0a12fad4`.

## What was built

| Part | Where |
| --- | --- |
| Typed claim `FailedAssumption`, field `PlanRevisionRecord.failed_assumption`, dependents of a disproved assumption added to the affected set | `runtime/nexus/planning/plan_revision.py` |
| Caller: `NexusPlanningRunner.run` on a restored plan, `_revise_for_failed_assumption`, `_proven_assumption`, `_delta_to`, `_revised_checkpoint` | `runtime/nexus/orchestration/planning_runner.py` |
| Tests | `tests/unit/runtime/nexus/orchestration/test_iis_w6_04_global_revision.py` |

`execution_graph.py` needed no change.

## Contract

| Item | Rule |
| --- | --- |
| Declaration | Accepted `NexusPlan.plan_metadata["design_assumptions.v1"]`: JSON `{id: {statement, step_ids, check_step_id}}` |
| Claim | Resume request metadata `failed_assumption.v1`: `assumption_id`, `parent_plan_id`, `parent_revision`, `goal_revision`, `evidence_execution_id` |
| Proof | The newest execution tree entry of `check_step_id` is `FAILED` and its id equals `evidence_execution_id`. Statement and dependent steps come from the accepted plan, not from the claim |
| Authority | `replan_policy.v1` on the task, planning pre-LLM policy, `consume_replan()` |
| Change | Planner repair call with the accepted goal; the difference becomes a `PlanDelta` applied by `apply_plan_revision` (stale parent, goal revision, widening, validation, active node, unsettled effect) |
| Invalidation | Changed, removed, declared `step_ids` and the check step, with all dependents; written to `RuntimeCheckpoint.invalidated_nodes`. Other results are preserved |
| Unproven or stale claim | Recorded; nothing changes, the accepted plan continues |
| Proven but not revisable | Run stops with `failed_assumption_not_revised:<code>`; accepted context and checkpoint are unchanged |
| Record | `assumption_revision.v1` (task metadata; on success also accepted plan metadata): assumption, evidence, parent and new revision, invalidated, preserved |

The business objective cannot change: the planner receives `context.goal`, validation uses the same goal, and the plan `validation_criteria` are not taken from the new planner output.

## Limits

| Limit | Effect |
| --- | --- |
| No planner writes `design_assumptions.v1` and no host sends `failed_assumption.v1` today | Code is wired into the runtime, but no production input reaches it yet |
| Only a recorded failed execution counts as proof | A check that completes with a negative answer does not disprove an assumption |
| Only the resume path | A running graph revises only through the agent `MODIFY_PLAN` path (W3-04), which carries no assumption |
| Handler `allow_dynamic_replan` is not reachable from the planning runner | Authority is the three checks above |
| Planner repair that renames all step ids | All work is redone; nothing is preserved |
| No `PLAN_UPDATED` event on this path | The record is in metadata and in the `PLAN_CREATED` payload |
| Graph runner still builds its graph from the accepted `NexusPlan` | Same restart needs as W3-04 (W2-05) |

## Lines for files outside the write scope

`runtime/nexus/execution/graph_executor.py`, `_restore_graph_from_snapshot`: superseded history is restored only when the snapshot revision is ahead of the rebuilt graph (line 685). A plan revised in planning has the same revision, so the next checkpoint loses that history. Insert after line 688:

```python
        graph.superseded_results = stored.superseded_results
```

`runtime/interrupts/handler.py`: if this path must honour `allow_dynamic_replan`, expose it as a read-only property and pass it to `NexusPlanningRunner` from `runtime/nexus/nexus_loop.py:621`.

## Phase B

- Run the new test file and `test_iis_w3_06_non_progress.py`, `test_planning_runner_plan_repair.py`, `test_iis_w3_05_cognition_feedback.py`.
- Confirm a real resume through `nexus_loop`: invalidated nodes run again, preserved nodes do not, checkpoint resume validation accepts the revised checkpoint.
- Provide a planner that declares assumptions and a resume request that carries the claim.
- Specification oracles (positive and negative) on the target host.
