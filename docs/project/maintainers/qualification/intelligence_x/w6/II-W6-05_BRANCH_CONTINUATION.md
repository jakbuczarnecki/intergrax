# II-W6-05 Independent branch continuation (phase A)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (block `IIS-W6-05`).

Status: implementation candidate. Tests have since been run locally as diagnostics on the integration branch, which is not acceptance. No qualification, no acceptance claim.

## Paths read (`runtime/nexus/execution/graph_executor.py`)

| Obstruction | State before this item | Where |
|---|---|---|
| Node fails on validation, hook refusal, context refusal, refused reservation or delegation | Already right: that node fails, dependents stay `pending` with `blocked` | `_execute_graph_batches`, `ExecutionGraph.mark_blocked`, `_execute_node` |
| Node waits for a human (also a handoff node) | Already right: paused, dependents `dependency_paused`, the request and its `timeout_seconds` stay on the node result | `_execute_node_in_child`, `_execute_graph_batches` |
| Unsettled effect reported as a failed result | Already right: not retried, not exchanged, node fails, others run | `_effect_unsettled` |
| Swarm minimum batch with an obstructed branch | Already right: the planned level size is validated; `swarm_policy.py` unchanged | `validate_swarm_parallel_batch` call |
| Node raises instead of returning | Gap: the pass ended and independent work never started | changed, below |
| Cancellation, non-progress stop | Stop everything, unchanged | batch loop, `_stop_for_non_progress` |

## Change

An error of one node's own work (`AgentRoutingError`, `InvocationUncertaintyError`, `OrchestrationConsequentialEffectUncertaintyError`, `TimeoutError`) marks that node `failed`, so its dependents are blocked, and is raised unchanged after the independent work has run. With several such errors the first one is raised. A node already `completed` (its handoff raised) is never turned into `failed`; that error stops the pass as before. Every other error stops the pass at once: governance, budget, tenant, admission and unclassified errors. A retry of the run reuses the graph, does not repeat completed nodes and runs the failed node again.

## Limits

- An unclassified exception from an agent still ends the pass (accepted IIS-W4-07 behaviour for sibling errors).
- A run-wide error raised after a held node error replaces it.
- The topology path (`_execute_orchestration_work_graph`) is unchanged.
- The deadline of a human request is registered by `GraphRunner` when it handles the outcome of the pass (`graph_runner.py`, `HumanTimeoutCoordinator.attach_to_task`), so its clock starts after the independent work, and only one paused request is registered. `graph_runner.py` is outside this write scope.
- `execution_graph.py` needs no change.

## Checks run

`ruff check`, `ruff format` and `py_compile` on the changed Python files. No tests.
