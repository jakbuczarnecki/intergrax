# II-W4-01 - Capability-based agent selection (phase A candidate)

Base: `c8bf02a520`. State: candidate prepared in phase A. No test was run; nothing here is PASS, VERIFIED or ACCEPTED.

## 1. What changed

| Module | Change |
|---|---|
| `intergrax/runtime/registry/capability_routing.py` | `CapabilityRouteResult.candidate_decisions`: per candidate (eligibility as `CapabilityMatchResult`, routing-policy admission as `AgentRoutingDecision` or `None`) |
| same | A candidate that declines the task is no longer selected (`no_qualified_candidate`); old behaviour only with `allow_unmatched_first=True` |
| same | Equal scores resolve to the lowest agent id, not registration order |
| same | `task.agent_id` and `task.context.capability` holding an agent class import path are refused |
| `intergrax/runtime/nexus/agent_router.py` | Unregistered `task.agent_id` is refused, no longer replaced by another agent |
| same | A named capability with no admitted, declaring, accepting agent raises `AgentRoutingError`; no `find_best_match` over non-declaring agents |
| same | `AgentRoutingError.reason_code`, `.capability`, `.candidate_decisions` |
| same | `route_with_selection` (decision record, no event) and `route_roles` (one agent per capability, all or nothing) |
| same | Both fallbacks stay available only under `lab_first_routable_fallback=True`, with `fallback_used=True` |

No new public type, registry, router or service. Two methods were added on `AgentRouter`.

Reason codes: `no_capability_match`, `no_qualified_candidate`, `no_admitted_candidate`, `no_matching_agent`, `no_routable_agents`, `requested_agent_not_registered`, `requested_agent_not_routable`, `no_capability_requested`.

## 2. Wired and not wired

| Item | State |
|---|---|
| `AgentRouter.route` via `runtime/execution/host_task.py` (direct agent path, when `task.agent_id` is empty) | wired in code, behaviour not proven |
| `AgentRouter.route` via `nexus/execution/graph_executor.py` (every graph node) | wired in code, behaviour not proven |
| Fail-closed handoff by capability (`nexus/handoff/coordinator.py`) | wired through the shared routing function, not proven |
| `route_with_selection`, `route_roles`, `candidate_decisions` | **not wired**: no host or planner calls them |
| Rejected candidates in the `AGENT_SELECTED` event | **not recorded**, see section 4 |
| NexusPlan path | reached by configured trigger capabilities, the `.pipeline` suffix (`contracts/orchestration_capability_tokens.py`) and human-pause resume; LKW configures `local.workspace.pipeline` and `.synthesize` (`host/environment_profile.py:76`). Other capabilities take the direct agent path |

## 3. Selection dimensions

| Dimension | Evaluated | From |
|---|---|---|
| capability | yes | `AgentContract.capabilities` and `can_handle` |
| role | yes, as the requested capability slot in `route_roles`; never a principal | no role field on `AgentContract` |
| availability | registration and lifecycle only | registry `is_routable`; runtime capacity is not consulted |
| trust | lifecycle state; owner and runbook for production-eligible agents | `agent_routing_policy.evaluate_agent_routing` |
| permissions | **no** | `AgentContract` declares no required scopes; delegation scopes are checked later by `graph_executor` and the child runner |
| profile | **no** | `ToolProfile`/`SkillProfile` clamp at registration; `required_llm_features` at adapter binding |

"Admission" in the decision record is the routing-policy gate only. It is not an Execution admission.

## 4. Durable record and what is still missing

| Item | State |
|---|---|
| Selection | `AgentSelectionPayloadV1.candidate_decisions` (at most 16 entries, texts cut at 256, selected agent first) and `candidate_count` (total before the cut); filled by `AgentRouter._emit_agent_selected`; schema id stays `agent_selection.v1`, old payloads decode. A reader older than this change rejects the new fields (`extra="forbid"`) |
| Refusal | `DECISION_EMITTED` with `DecisionPayloadV1` (`decision_type="agent_selection_refused"`, `reason`=reason code) and promoted `capability`, `candidate_decisions`, `candidate_count`; emitted by `AgentRouter.route` only |
| Not recorded | `route_roles` emits nothing, as before; import-path refusals (`TaskRoutingViolationError`) emit nothing; no existing payload types the refusal's candidate list, so it is promoted and unvalidated |
| `AgentContract` / Governance owner | Required permission scopes and profile per agent are still needed before selection can filter on them |
| UE-11E/11F stubs | Fixed to match on `routing_capability_from_envelope` (not run) |
| Contract census | Stale baseline pair `AgentSelectionPayloadV1` / `AgentRouteSelection` removed (field sets differ since W4-01); census function reports no new and no stale group |

Decided: when a plan step or graph node names its own capability (other than the task's), the assigned agent must declare it, else `AgentRoutingError` `requested_agent_not_qualified` before the node runs (role substitution still applies). An inherited task capability and a caller's `task.agent_id` outside a graph are checked for registration and routability only. `can_handle` is not consulted for assignments.

## 5. Existing callers (found by grep)

| Caller | Effect |
|---|---|
| `runtime/execution/host_task.py:280` | Routes only without `agent_id`. A capability no admitted agent declares and accepts now raises |
| `runtime/nexus/execution/graph_executor.py:886` | Node with `agent_id`: unchanged when registered; unregistered now raises. Node without: fail closed as above |
| `runtime/execution/nexus_host_execution.py`, `nexus_loop.agent_router` | Same router instance; no signature change |
| `runtime/nexus/handoff/coordinator.py:101` | Declining candidates now yield `HandoffValidationError("no routable agent for capability: ...")`; tie order changed |
| `runtime/registry/agent_registry.py` (`find_best_match`) | Unchanged |
| `runtime/nexus/planning/task_planner.py` | Calls none of the changed functions |

A read-only import script found 22 agent classes under `agents/` accepting every capability they declare. Not checked (constructor needs arguments): the model-routing, tool-selection and web-search qualifiers and the lab mock base.

## 6. Phase B must run

| What |
|---|
| `tests/unit/runtime/registry/test_capability_selection_iis_w4_01.py` (new, not run) and `test_capability_routing_acp_con6.py` |
| `tests/unit/runtime/nexus/test_fc1_agent_router_posture_and_fallback.py`, `tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py`, `tests/unit/runtime/nexus/handoff/` |
| `tests/unit/architecture/test_ebh_2d_c_r4_*`, `r5_*`, `r6_*`, `test_fc1_router_and_loop_construction_gate.py`; `tests/unit/runtime/events/test_observability_emission_coverage.py` |
| The two UE-11E/F files of section 4; compat_x event inventory and event payload drift suites |
| Integration and acceptance suites that route by capability: an unknown number may rely on `registry_best_match` or an unregistered `agent_id` |
| Independent review of the selection fixture with correlation to goal and plan (no goal or plan id is in the decision record today) |

## Boundary tests (local, diagnostic only)

`tests/unit/runtime/nexus/execution/test_iis_w4_02_delegated_child_record.py` (a delegated node's agent role does not become the governance principal).
