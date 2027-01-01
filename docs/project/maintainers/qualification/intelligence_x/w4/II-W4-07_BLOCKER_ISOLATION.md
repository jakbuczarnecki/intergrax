# II-W4-07 Local blocker isolation and safe parallelism

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`, item IIS-W4-07. Phase A: implementation only. No pytest run, no qualification.

## 1. Behaviour in code

| Subject | Where | Behaviour |
|---|---|---|
| Ready rule | `GraphExecutor._execute_graph_batches`, `ExecutionGraph.mark_blocked` | A node starts only when every dependency has a current result (`completed`, or restored from a checkpoint) |
| Blocked record | `ExecutionNode.metadata["blocked"]` | `{reason: dependency_failed \| dependency_paused \| dependency_unfinished, blocking_node_id}`; the node stays `pending`; a transitive dependent names the node that failed or paused; derived again every round |
| Independent branches | same loop | A failed or paused node no longer ends the graph pass |
| Cancellation | same loop | Unchanged: the whole task stops; pending and running nodes become `skipped` with `cancelled` |
| Fan-out | `_execute_parallel_batch`, `_execute_admitted_node` | `max_parallel_nodes` and `max_inflight_nodes` (now also when the level fits the parallel limit); the rest wait and start in batch order |
| Admission | `ChildExecutionRunner` (unchanged) | Budget grant before the child, release in `finally`; a refused reservation now fails that node only |
| Sibling error | `_execute_parallel_batch` | Every sibling settles before the first error, in batch order, leaves the batch |
| Swarm | loop | The planned level size is validated, not the ready subset; a refusal marks the level's ready nodes `failed` and keeps earlier results. `swarm_policy.py` unchanged |
| Plan revision | loop | After an applied revision the levels are recomputed and only `pending` nodes run; paused nodes are not re-run; a replaced failed or blocked node makes its dependents runnable |
| Result list | loop | One entry per node run; only a current result enters `prior_outputs`; a paused result is moved last |
| Shared artifacts | `_share_node_artifacts` | A completed node's `durable_artifact_ref.v1` payloads are written with `put_artifact`, label `<node_id>:<artifact_id>`; a refusal is recorded on the node |
| Accepted revision | both context assembly sites | `accepted_revision=task.accepted_goal_ref` (`None` when the task has none) |
| Accepted goal and plan step | `_context_plan_inputs`, both sites | From the accepted plan in `task.metadata` (`PlanRevisionContext`); the goal only when its `revision_ref` is `task.accepted_goal_ref` |
| Context refusal | `_context_refused`, both sites | `ContextDistributionRefused` fails the node; reason in `errors` and `metadata["context_distribution_refusal"]`; only dependents stop |
| Revision withdraws context | `_apply_plan_revisions` | `withdraw_node_outputs(node_ids=invalidated + removed, reason="plan_revision")` |
| Repeated `execute` on one graph | `ExecutionGraph.hold`, `holds`; batch loop | A node that ran here to a result is not run again; its result feeds `prior_outputs` and is returned once; no second write of artifacts, shared context or handoff; its revision request is not replayed |
| Paused node: retry or resume | same | The distinguishing fact is `ExecutionGraph._held_node_ids`: instance-local, never serialized. A run retry reuses the instance, so the paused node is not run and its pause is returned again; a resume builds a new graph, which holds nothing, so it runs |
| Paused handoff node | `_maybe_execute_handoff` | Its execution is returned, so the needs-input path is taken; no `handoff_failed`, no `HANDOFF_COMPLETED` |
| Topology path | `_execute_orchestration_work_graph` | A slot starts only when every dependency succeeded; otherwise `skipped` with failure code `dependency_failed` (inherited down the chain). No documented contract required the earlier behaviour |
| Resume topology | `_restore_checkpoint_topology` | For the same plan id: a later `plan_revision` rebuilds the nodes from the accepted plan with `superseded_results`, else fails closed; handoff nodes of a current snapshot come back; invalidated nodes are marked to run again |
| Revision durability seam | `execute(on_plan_revised=...)` | Awaited right after an applied revision, before further nodes start; no production caller yet (section 4) |

## 2. End state of a run with a blocked branch

| Case | What the run returns |
|---|---|
| A failed node | `GraphExecutor.execute` returns `cancelled=False`; the node is `failed`, dependents `pending` with `blocked`. `GraphRunner` reads `failed` nodes and ends the task `failed` with `graph node failed: [...]`; the summary is composed from the returned executions, independent ones included |
| A paused node | The paused execution is last, so `GraphRunner._handle_graph_pass_outcome` takes the needs-input path |
| Both | Needs-input is checked first; the failed node is still on the graph |

## 3. Not wired

| Item | Reason |
|---|---|
| `HandoffCoordinator.route_message` | No `AgentMessage` exists in `graph_executor.py`: no decision or result produces one. Nothing is constructed. A producer is needed (W4-04 open item) |
| Legacy artifact payloads | No digest or class; they stay on the result |

## Calls added for other accepted tasks (`graph_executor.py`)

| Task | Call | Behaviour |
|---|---|---|
| IIS-W3-05 | `_emit_plan_revision_event` | The payload carries `cognition_feedback` from the decision, `None` without one |
| IIS-W4-02 | `_execute_node`, `_validate_delegation_constraints` | The child reservation is `DelegationSpec.requested_budget()` (cost included); `delegation_topology_error` fails the node before it starts |
| IIS-W3-06 | `_observe_progress` after each settled batch and applied revision | `observe_graph_progress` once per batch with `goal_completion=None` and empty tool attempts and running operations (the executor holds none of them). A batch where nothing ran or everything only paused is skipped |

IIS-W3-06 reaction:

- `alternative`: `consume_replan()`, `record_alternative`, `replan_feedback` in the request metadata of pending nodes (no consumer reads it yet). A budget error becomes `stop`.
- `stop`: the nodes that could start next are failed with the reason; completed, paused and blocked nodes are never touched; a run-level retry observes and runs nothing. With nothing left to start no node changes and no result is added: the verdict stays recorded and the graph ends finished, failed or waiting for a human.
- A stored `stop` does not block a resume (new graph instance): the observation window restarts there, so the same repetition stops the run again. The planning runner's own assessment on resume is not changed here.
- The plan loop policy is the `PlanLoopPolicy` default; the executor receives no configured one.

## 4. Needed outside the write scope

| Owner | Item |
|---|---|
| `nexus/orchestration/graph_runner.py` (W2-06) | Pass the seam in the `self.graph_executor.execute(` call of the run loop (line 422 at this commit): `on_plan_revised=` an async function of the revised graph that awaits `self.maybe_checkpoint(task, progress_message="plan revised", plan=plan, graph=revised)`. Without it a crash before the next checkpoint loses the invalidation. The checkpoint store is not reachable from the executor |
| `nexus/orchestration/planning_runner.py` (W3-06) | Resume must reuse the accepted plan: `_restore_checkpoint_topology` leaves a graph of another plan id unchanged |
| `runtime/long_running/**` | `blocked` is not checkpointed; it is derived again on the next pass |
| `nexus/agents/shared_context_bridge.py` | Still as recorded in II-W4-03 |

## 5. Limits

| Item | State |
|---|---|
| Accepted goal and plan step | Available only when the planning runner stored the accepted plan (`replan_policy.v1`); otherwise neither is passed. Handoff nodes have no plan step |
| Context refusal at host level | Handled in the executor only; other callers of the context manager are unchanged |
| Topology continuation | `continue_orchestration_topology_slot` runs one slot; dependents skipped as blocked are not started by it |
| Refused reservation | No later-round retry when siblings held the allowance |
| Node that raises | The error still ends the run; sibling results stay on the graph and shared context, not in a returned list |
| Superseded or re-run artifacts | A label of a node removed by a revision is not retracted |

## 6. Checks

| Check | State |
|---|---|
| `ruff check`, `ruff format`, `py_compile` on changed files | run |
| Scenarios of `test_iis_w4_07_blocker_isolation.py`, `test_graph_executor_delegation.py` and `test_iis_w3_04_plan_revision.py` (without the parametrized one), called from a throwaway script | ran without error |
| pytest | not run |

Update 2027-01-01: `tests/unit/runtime/nexus/execution/test_iis_w4_07_shared_limit_and_criteria_merge.py` covers the shared run limit across branches and merge by goal criteria.

## Boundary tests (local, diagnostic only)

`tests/unit/runtime/nexus/execution/test_iis_w4_07_branch_reservations.py` (parallel branches: reservation before running, unfunded sibling refused, pool conserved).
