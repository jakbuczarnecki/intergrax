# II-W4-06 Dynamic team replacement

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`, item IIS-W4-06. Phase A: implementation only. No pytest run, no qualification.

## 1. Behaviour in code

| Subject | Where | Behaviour |
|---|---|---|
| Trigger | `GraphExecutor._execute_node` | The node failed after its child ended, or routing refused the registered agent the node was given (unavailable). A refused context, handoff or admission, a pause and a cancellation do not trigger it |
| Order | same | The failed child has ended and `ChildExecutionRunner` released its reservation before the substitute gets its own child; never two at once |
| Candidate | `AgentRouter.route_substitute` | W4-01 candidate decisions for the node capability; matched, admitted, not yet tried, inside the bounds; best score, then lowest id |
| Bounds | `agent_assembly_resolver.substitute_bound_errors` | Declares the capability; tools and adapters are a subset; risk, `max_steps`, `max_duration_seconds`, `max_cost` not higher; same memory scope |
| Authority and budget | unchanged node | Same `permission_scopes`, `requested_budget` and `DelegationSpec`; each substitute charges one replan (`consume_replan`) |
| Requested agent | `_agent_named_by_request` | An agent named by `task.agent_id` or a delegation is exchanged only for one in `resilience_policy.v1.alternate_agent_ids` |
| Policy | `_substitute_role` | With `resilience_policy.v1`, only while the quality-error action is `retry_alternate`; a named alternate list restricts candidates |
| Tried once | `task.metadata["role_replacement.v1"]` | Per node and plan revision: `replaced`, `current`. A resume routes to `current`; a restored result of a replaced agent is dropped (`stale_result_refused`) |
| Substitute run | `_execute_node_in_child` | One execution, no in-child agent exchange |
| Refusal | `ExecutionNode.metadata["role_replacement_refusal"]` | `no_required_capability`, `explicit_agent_not_replaceable`, `policy_<action>`, `external_effect_uncertain`, `no_qualified_substitute`, `replan_budget_exhausted`; the node stays `failed` and W4-07 blocks only its dependents |
| Trace | event bus | `agent_selected` (`role_replacement`), `decision_emitted` `agent_replaced` (old, new, cause, attempt, capability, scope unchanged) or `agent_replacement_refused` |
| Artifacts | unchanged | Only a completed node shares artifacts; those already shared are not withdrawn |

## 2. Uncertain external effect

Replacement is refused when an attempt reported a tool that its contract's `extra_tools` does not declare with `side_effects=False`, or when the compensation queue holds an uncertain job of the run for a tried agent. `InvocationUncertaintyError` still leaves the run as an error.

## 3. Limits

- A tool the agent does not report in `used_tools` is not seen. There is no port that lists unsettled invocations by node, so reconciliation of a reported tool cannot lift the refusal.
- Tools resolved from skills are not in `extra_tools` and count as side-effecting.
- `RetryEngine` still exchanges agents inside the first child when its policy allows: it ignores a requested agent, the bounds and uncertain effects. Its attempts count as tried here. Owner of that file: outside this task.
- A registered contract is required for bounds; an unregistered planned agent keeps the routing error.
- `on_node_complete` is called once per child, so a replaced node reports failed, then the substitute's outcome.

## 4. Checks run

`ruff check`, `ruff format`, `py_compile` on the changed files. A script called the test functions of `test_iis_w4_06_team_replacement.py`, `test_iis_w4_07_blocker_isolation.py` and `test_graph_executor_delegation.py` directly; pytest was not run.

Update 2027-01-01: `tests/unit/runtime/nexus/execution/test_iis_w4_06_live_replacement.py` covers takeover order, stale assignment and retained work. No path replaces a still-running predecessor.
