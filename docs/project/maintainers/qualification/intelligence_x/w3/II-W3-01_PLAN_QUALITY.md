# II-W3-01 - Nexus plan generation quality

**State:** candidate prepared in phase A (IIS-W3-01). Tests were written, not run. No plan-quality trial was executed and no improvement is claimed.

- Source base: `9fdfd14949` (branch `ii-integration`). Symbols refer to this change on that base.
- Owner: the existing planning path (overlap matrix sections 3 and 4). No new planner, store, module or public type.

## 1. What the planner now receives

The registry prompt `nexus_task_planner` (version 1) is unchanged: it carries the task message, capability, classification and agent ids. `nexus_llm_plan_builder._planning_context` appends the rest, as the W3-02 repair suffix already does, so the approved prompt version stays as it is.

| Input | Source | Note |
|---|---|---|
| Intent | `Task.context.intent` | when set |
| Constraints | `Task.metadata["constraints"]` | JSON, clipped at 1000 characters |
| Agent capabilities, description, risk, step limit | `AgentRegistryRead.get_contract` for routable ids only | description clipped at 200 characters |
| Run budget remaining | bound execution budget ledger, `snapshot_root_available` | only limited dimensions |
| Expected evidence | `nexus_plan_bridge.plan_validation_criteria` | the existing rule strings |
| Step id rule | the bridge assigns `llm_step_N` | the template did not say which ids `depends_on` may name |

## 2. Validator

| Defect | Before | Now |
|---|---|---|
| Unknown `depends_on`, unknown agent | rejected | unchanged |
| Capability no routable agent has, step without `agent_id` | rejected in production mode | unchanged; LAB not extended (below) |
| Blank or duplicate `step_id` | accepted; a duplicate silently drops a step | rejected, `missing_step_id` / `duplicate_step` |
| Repeated `depends_on` entry | accepted; `ExecutionGraph.batches` then reports a cycle | rejected, `duplicate_dependency` |
| Cycle, including self-dependency and steps blocked behind it | failed at execution | rejected, `dependency_cycle` |

- The codes end the new messages. Existing messages are unchanged and carry no code; a typed error object would need a new public type.
- LAB capability check: `AgentRouter` may still route such a step by `can_handle` or the LAB first-routable opt-in, so rejecting it would refuse plans that execute today. A step naming an `agent_id` is routed by that id and its `capability` is context only.
- Fields execution needs: `step_id` is the only one; agent and capability fall back to the task.

## 3. Plan records

`plan_metadata` (also in `PLAN_CREATED` payload and `Task.metadata` for admitted plans):

| Key | Meaning |
|---|---|
| `planner_source`, `used_fallback`, `failure_kind` | existing |
| `proposed_steps` | LLM path: the model's agent ids and dependencies, kept when the bridge replaces them with the fallback |
| `proposed_step_count`, `accepted_step_count` | first planner result and admitted plan (`0` on a stop) |
| `planning_latency_ms` | planning including repairs and fallback |
| `plan_repair_history` | W3-02 attempts |

`proposed_step_count` and `planning_latency_ms` are also in the `nexus_planning` decision record.

Provider faults (IMPLEMENTED, not verified): a typed `LLMProviderError` the adapter marks `retriable`
(quota and unknown excluded) consumes a `planner_parse_retries` attempt; on the last one the fallback plan
carries `failure_kind=planner_provider_unavailable`. Other errors propagate. Not run on a live model.

## 4. Missing today

| Missing | Would come from |
|---|---|
| Accepted criteria with ids | IIS-W2-01 contract; joins in `plan_validation_criteria`, the one source for both plan and prompt |
| Per-step expected evidence and resource estimates | no `PlanStep` field; a plan contract extension |
| Permission scopes of the run in the prompt | `Task.execution_authority`; admission enforces them today, the planner is not told |
| Sealed baseline task types and quality thresholds | W1 refinement / phase B measurement plan |
| Persisted proposal for a stopped plan | only the result's plan and `Task.metadata` history; no separate store by design |

## 5. Phase B

- Run `test_plan_validator`, `test_nexus_llm_plan_builder`, `test_nexus_plan_bridge`, `test_planning_runner_plan_repair`, `test_ecs_x_prodv_r2_posture_corrections`, `test_execution_graph_cycle`, the application graph-spec planning tests and `scripts/maintenance/check_reasoning_gates.py`.
- Matched trials on sealed task types, before and after: admitted-first-time rate, repair and fallback counts, latency, prompt tokens (the prompt is longer).
