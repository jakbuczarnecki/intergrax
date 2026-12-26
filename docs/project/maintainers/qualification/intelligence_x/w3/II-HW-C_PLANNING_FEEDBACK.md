Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-HW-C - Planning, replanning and goal correlation (phase A candidate)

State: candidate prepared in phase A on `f830e2a9b5`. No test was run.

NX = `intergrax/runtime/nexus`.

| Gap | Verified | Done |
|---|---|---|
| 1 assumptions | no planner declared any; nothing produced a claim | planner may declare `design_assumptions.v1`; the runtime claims a failure itself |
| 2 `replan_feedback` | written at `NX/execution/graph_executor.py:927,1765-1767`, no reader | the repair plan reads it |
| 3 goal reference | partly wrong: `PLAN_CREATED` already carries `goal_id` and `goal_revision` | no change; exact change below |
| 4 plan revision | only `plan_id` was compared | `verify_goal_criteria` compares the revision |

## 1. Assumptions

- The planner adds `assumptions` to its JSON (`NX/planning/nexus_llm_plan_builder.py:184`). Only declarations that
  name steps of that plan are kept, at most five (`NX/planning/nexus_plan_bridge.py:62`).
- A declaration is model text and proves nothing. The refuting source is the execution tree of the runtime
  checkpoint: the declared `check_step_id` is recorded as failed (`NX/orchestration/planning_runner.py:196`).
- The runtime claim is made only on resume, only without a claim on the input, and only when the task carries
  `replan_policy.v1`. It passes the same proof, policy, budget and admission checks as before.
- Behaviour change: such a resume now revises the plan instead of running the failed step again, and stops the
  run when no other strategy is admitted.
- Limit: the execution tree does not say why a step failed. A transient failure of a testing step counts.
- Limit: the deterministic `TaskPlanner` declares no assumptions.

## 2. Replan feedback

- One reader, `NX/orchestration/planning_runner.py:125`: node verdicts from the checkpoint graph, at most five of
  300 characters, sent with a repair request and put into the prompt as untrusted data
  (`NX/planning/nexus_llm_plan_builder.py:90`).
- It reaches the planner only when a repair is requested. The agent request
  (`graph_executor.py:1767` writes it) still has no reader: its builders are outside this write scope.

## 3. Goal reference on events and lineage

`PLAN_CREATED` carries the accepted `goal_id` and `goal_revision` through its plan metadata
(`planning_runner.py:627`, `plan_lifecycle.v1` `auxiliary`). Other events and lineage carry none. Not changed,
because each needs a versioned contract:

| Record | Exact change |
|---|---|
| `intergrax/contracts/execution_lineage.py:99` | `goal_id: str \| None = None`, `goal_revision: int \| None = None` on `ExecutionLineageAdmissionRecord` |
| `intergrax/runtime/execution/lineage/codecs.py:233-290` | encode both; decode with `.get`; older readers reject unknown keys, so a schema version decision is needed |
| `governance/qualification/typ_ratchet_baseline.v1.json` | the file hash of the lineage contract |
| `intergrax/runtime/events/payloads/canonical.py` | `TaskLifecyclePayloadV1` and `GraphNodePayloadV1` forbid extra fields: new payload versions, payload policy and the COMPAT-X event inventory |

## 4. Plan revision of evidence

- `GoalCriterionArtifact.plan_revision` and `verify_goal_criteria(current_plan_revision=...)`; a mismatch is
  `stale_plan`. Both default to 0.
- `NX/orchestration/graph_runner.py:262` (outside the write scope) passes neither. It offers only results held by
  graph nodes, and a revision clears the result of every affected node (`NX/planning/plan_revision.py:279`), so a
  superseded result is not offered there. Owner change: pass `plan_revision=plan.revision` and
  `current_plan_revision=graph.plan_revision`, so that a stale accepted plan is refused as well.

## Phase B

| Run or confirm | |
|---|---|
| `tests/unit/runtime/nexus/orchestration/test_iis_w6_04_global_revision.py` | new cases written, not run |
| `tests/unit/runtime/nexus/planning/test_nexus_plan_bridge.py` | new case written, not run |
| `tests/unit/runtime/decision_verification_stages/test_iis_w6_06_goal_completeness.py` | new case written, not run |
| Adjacent | planning, plan revision, non-progress, long-running resume and goal completion tests |
| End to end | a live planner declares an assumption, the testing step fails, the resumed run revises |

Rollback: revert the commit; no stored schema changes (`design_assumptions.v1` is an existing plan metadata key).
