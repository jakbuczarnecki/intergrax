Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# IIS-W3-05 Three-plane cognition integration

State: candidate prepared in phase A on branch `ii-w3-05-cognition-feedback`, on top of `ii-integration` `5b067b60d1` with IIS-W2-05 merged. Unit tests are written and were not run. Nothing here is qualified or accepted.

## 1. Source review (W1 did not audit this area)

| Hop | Carrier found | Where feedback was dropped |
|---|---|---|
| Tool to agent step | `ToolResponse`; `ToolResultVerificationDiagV1` on `RuntimeState.trace_events` (W5-03) | `rejected` reached the step only as an error string; `verified` and `not_verified` did not reach it at all |
| Agent step to strategy | `AgentDecision` / `PlanDelta`, `governance`, `admitted_plan_revision`, `apply_plan_revision` (W3-04) | Wired on the UAEP path. No evidence references; the agent's free text became the revision reason and reached events and the plan revision record; `requested_by` was agent-supplied |
| Agent step trace | `StepOutcome.diagnostics` (`uaep_step_bridge`) | The whole delta, free text included, was copied into diagnostics |
| ACP cognitive step | `StepOutcome.next_action = REPLAN` | `agent_decision_from_outcome` (`agents/authoring/cognitive_step_runtime.py`, `nexus/agents/acp_uaep_shim.py`) builds `MODIFY_PLAN` without a `PlanDelta` |

The W1 finding that `PlanDelta` only reaches diagnostics is out of date since W3-04.

## 2. What exists now

No new owner, event type or planner.

- `reasoning_tool_planning_composition.py`: `step_tool_evidence(exec_ctx.metadata)` returns the verdicts of the current step only, with a token reason code; `bind_strategy_feedback` turns a revision request into `cognition_feedback.v1` (proposal id, step, proposer, reason code, evidence refs) in `AgentDecision.payload`.
- `uaep_executor.py`: marks the step's trace position, binds the feedback before governance, adds it to `DECISION_EMITTED`; a step-pause checkpoint keeps `goal_state`, `plan_revision` and `invalidated_nodes`.
- `uaep_step_bridge.py` (needed for the private reasoning oracle): diagnostics of a revision request carry no description or step definitions.

Trace: `DECISION_EMITTED` holds the proposal; `PLAN_UPDATED` holds the decision and accepted revision, and its `reason` carries the same proposal id. Only `apply_plan_revision` changes topology; delegation changes are refused there; a delta has no budget or tool-call field.

## 3. Calls needed outside the write scope

- `graph_executor.py`, `_emit_plan_revision_event`, payload: `"cognition_feedback": execution.agent_decision.payload.get("cognition_feedback.v1") if execution.agent_decision else None`.
- ACP path: the two `agent_decision_from_outcome` functions need a typed delta on `StepOutcome`; reading it from the diagnostics dictionary is not proposed.

## 4. Limits

- No typed accessor gives a step the accepted plan id and revision it must name in a `PlanDelta`.
- The proposal is bound only on the `UAEPExecutor` path; decisions of the Decision Flow critic are not proposals.
- The reason code is derived from tool verdicts; with no tool evidence it is `local_observation`.
- Step definitions in `add_nodes` / `replace_nodes` are plan content and still carry their descriptions; plan validators admit them.
- Plan revision `reason` no longer holds the agent's wording for a UAEP proposal.
