Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# IIS-W3-05 Three-plane cognition integration

State: candidate prepared in phase A on branch `ii-w3-05-cognition-feedback`, on top of `ii-integration` `5b067b60d1` with IIS-W2-05 merged. Unit tests are written and were not run. Nothing here is qualified or accepted.

## 1. Source review (W1 did not audit this area)

| Hop | Carrier found | Where feedback was dropped |
|---|---|---|
| Tool to agent step | `ToolResponse`; `ToolResultVerificationDiagV1` on `RuntimeState.trace_events` (W5-03) | `rejected` reached the step only as an error string; `verified` and `not_verified` did not reach it at all |
| Agent step to strategy | `AgentDecision` / `PlanDelta`, `governance`, `admitted_plan_revision`, `apply_plan_revision` (W3-04) | Wired on the UAEP path. No evidence references; the agent's free text became the revision reason and reached events and the plan revision record; `requested_by` was agent-supplied |
| Agent step trace | `StepOutcome.diagnostics` (`uaep_step_bridge`) | The whole delta, free text included, was copied into diagnostics |
| ACP cognitive step | `StepOutcome.next_action = REPLAN` | `agent_decision_from_outcome` (`agents/authoring/cognitive_step_runtime.py`, `nexus/agents/acp_uaep_shim.py`) built `MODIFY_PLAN` without a `PlanDelta` (closed, section 2) |

The W1 finding that `PlanDelta` only reaches diagnostics is out of date since W3-04.

## 2. What exists now

No new owner, event type or planner.

- `reasoning_tool_planning_composition.py`: `step_tool_evidence(exec_ctx.metadata)` returns the verdicts of the current step only, with a token reason code; `bind_strategy_feedback` turns a revision request into `cognition_feedback.v1` (proposal id, step, proposer, reason code, evidence refs) in `AgentDecision.payload`.
- `uaep_executor.py`: marks the step's trace position, binds the feedback before governance, adds it to `DECISION_EMITTED`; a step-pause checkpoint keeps `goal_state`, `plan_revision` and `invalidated_nodes`.
- `uaep_step_bridge.py` (needed for the private reasoning oracle): diagnostics of a revision request carry no description or step definitions.
- `accepted_plan_ref(exec_ctx.request.metadata)` (same composition module): read-only `AcceptedPlanRef(plan_id, revision)` from the recorded `PlanRevisionContext`; `None` when no context was recorded, so no parent and no delta. An ACP step reaches `exec_ctx` as `step_ctx.metadata["uaep_exec_ctx"]`. It needs no new line elsewhere: the context travels with task metadata into the request.
- ACP path: `StepOutcome.plan_delta` (default `None`, also `replan(plan_delta=...)` and the `to_step_outcome` bridge) lands in `AgentDecision.suggested_plan_delta` through both `agent_decision_from_outcome` functions. No validation there; an outcome that also carries a handoff gets no delta, as the native path refuses a handoff as a revision. `StepOutcome` is in no arch-freeze manifest (contract roots are `intergrax/contracts`, application and integration contracts) and not on the TYP surface.

Trace: `DECISION_EMITTED` holds the proposal; `PLAN_UPDATED` holds the decision and accepted revision, and its `reason` carries the same proposal id. Only `apply_plan_revision` changes topology; delegation changes are refused there; a delta has no budget or tool-call field.

## 3. Calls needed outside the write scope

- `graph_executor.py`, `_emit_plan_revision_event`, payload: `"cognition_feedback": execution.agent_decision.payload.get("cognition_feedback.v1") if execution.agent_decision else None`.

## 4. Limits

- A plan context is recorded only for a task with a replan policy (`replan_policy.v1`); without it `accepted_plan_ref` is `None`.
- A serialised `StepOutcome` now holds a `plan_delta` key, and a set delta keeps the agent's text in that record until the proposal is bound.
- `check_arch_freeze_manifest_drift.py check` reports drift in the layer and contract manifests on this branch; no file of this task is in the manifest roots.
- The proposal is bound only on the `UAEPExecutor` path; decisions of the Decision Flow critic are not proposals.
- The reason code is derived from tool verdicts; with no tool evidence it is `local_observation`.
- Step definitions in `add_nodes` / `replace_nodes` are plan content and still carry their descriptions; plan validators admit them.
- Plan revision `reason` no longer holds the agent's wording for a UAEP proposal.

## Feedback delivery

IMPLEMENTED: `scope_agent_context` puts `replan_feedback` of an affected node into that agent's mandatory context block; other nodes do not receive it.

Update 2027-01-01: IMPLEMENTED. `NexusLoop` now passes its interrupt handler to `UAEPExecutor`, so hosted decisions follow `allow_dynamic_replan` and reach the loop's governance evidence recorder (production hosts only). Live tests: `tests/unit/applications/test_iis_w3_05_hosted_replan.py` (admitted revision runs the revised plan; off case and runtime policy refusal). Limits: `replan_policy.v1` is set by the host task enricher, which intake and goal submission (LKW, governed contractor) apply; a direct `runtime.execution` call, as in the benchmark target runs, still refuses a revision; a revision of a goal plan is refused as `plan_invalid` when no step covers a mandatory criterion; the direct single-agent path has no plan graph; the host offers no declared policy rule that refuses a revision.

## Hosted run (local tests, not a qualification)

`tests/unit/applications/test_iis_w3_05_hosted_goal_run.py` (`test_plan_graph_and_outcome_are_recorded_for_the_one_admitted_execution`): plan, graph, admission and goal completion of one run. `goal_completion.v1` carries no execution id.
