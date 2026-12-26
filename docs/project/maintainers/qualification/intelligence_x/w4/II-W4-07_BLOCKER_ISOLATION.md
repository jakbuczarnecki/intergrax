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

## 4. Needed outside the write scope

| Owner | Item |
|---|---|
| `nexus/orchestration/graph_runner.py` | A run-level retry resets `failed` nodes and runs the whole graph again, completed and paused nodes included (existing). More independent nodes now complete before such a retry, so more effects can repeat |
| `runtime/long_running/**` | `blocked` is not checkpointed; it is derived again on the next pass |
| `nexus/agents/shared_context_bridge.py` | Still as recorded in II-W4-03 |

## 5. Limits

| Item | State |
|---|---|
| Orchestration topology path (`_execute_orchestration_work_graph`) | Unchanged: it still runs a slot whose dependency failed |
| Handoff node that pauses | Existing: its execution is not returned, so the run does not see the pause |
| Refused reservation | No later-round retry when siblings held the allowance |
| Node that raises | The error still ends the run; sibling results stay on the graph and shared context, not in a returned list |
| Superseded or re-run artifacts | A label of a node removed by a revision is not retracted |

## 6. Checks

| Check | State |
|---|---|
| `ruff check`, `ruff format`, `py_compile` on changed files | run |
| Scenarios of `test_iis_w4_07_blocker_isolation.py` and the W3-04 live-run scenario, called from a throwaway script | ran without error |
| pytest | not run |
