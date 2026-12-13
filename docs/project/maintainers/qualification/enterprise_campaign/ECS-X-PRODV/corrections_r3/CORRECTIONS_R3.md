# ECS-X-PRODV-R3 corrections (V2-5, V2-6, V2-9)

Source: `INDEPENDENT_VERDICT_2.md` of ECS-S5-27 (PR 1760). Previous round: `corrections_r2/CORRECTIONS_R2.md`.
Tests: `tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py` (9 tests).

## Product paths changed (for ECS-S2-01-RP4)

- `intergrax/runtime/nexus/execution/graph_executor.py`: read-only `GraphExecutor.production_mode` property (+7 lines).
- `intergrax/runtime/nexus/nexus_loop.py`: one tuple entry `("graph executor", graph_executor)` in the existing
  `require_production_collaborator` loop (+1 line).
- `intergrax/runtime/nexus/posture_contract.py`: helper `effective_posture(router, *followers)` (+7 lines).

## V2-5: explicit `graph_executor` in a production `NexusLoop`

- Change: `GraphExecutor.production_mode` returns the router's posture and is `True` only when the retry engine and the
  handoff coordinator also declare `True` (`effective_posture`). The production `NexusLoop` passes an explicit executor
  through the existing `require_production_collaborator("NexusLoop", "graph executor", ...)`. No new mechanism.
- Reason: same defect class as POS-3; the executor already read `self._router.production_mode` internally.
- Callers of `graph_executor=` checked: `NexusLoop(...)` in product code is built without `graph_executor` (only
  `orchestration_topology_submission.py:374` reads `nexus_loop.graph_executor`). Tests passing it: all use
  `production_mode=False` (`test_graph_cancellation.py:193`, `test_decision_orchestration_recovery.py:708`,
  `test_ue_11e_resume_recovery.py:695`) or a graph runner, not a `NexusLoop`; the check sits inside `if production_mode`.
- Tests: non-production router refused (message pinned), executor without posture refused, production executor accepted
  and returned unchanged, non-production loop accepts a lab, a production and a mock executor, the property is read-only and
  drops to `False` when a follower disagrees.
- Red (product reverted for `graph_executor.py` and `nexus_loop.py`): 4 failed, 5 passed (the three V2-5 tests and the
  resume test, which reads the property). Green: 9 passed.

## V2-6: run id of a delegated child

- Decision: **sharing the active run id is correct; no change to the product.**
- Contracts cited: `UNIFIED_EXECUTION_ARCHITECTURE.md` line 221 (child Executions live "under the same Run and
  Attempt"), line 684 and `UNIFIED_EXECUTION_RUNTIME.md` line 325 (`Task -> Run -> Attempt -> Execution Tree`), line 656 (the
  Run-scoped checkpoint holds the Execution Tree). A child is an Execution in the parent's tree, identified by its
  `ExecutionId` (`mint_child_execution_id`, `parent_execution_id`) and its graph node id; `RunId` is `run_` + 32 hex
  (`validate_run_id`), so the former `<task_id>:<node_id>` was not a valid run id. `delegation.parent_run_id` and
  `PARENT_NODE_ID` carry declared lineage and stay in the metadata; no run id format was added.
- Consumers keyed on `metadata["run_id"]`:
  - `uaep_assemble.py:33`: `run_id` and `trace_id` are the canonical run for every child; the execution scope key
    `run:task` is shared by siblings of one task by design and is not a deduplication key across requests.
  - `acp_run.py:82` (`_resolve_acp_session_identity`): siblings get the same `RunId` and distinct `ExecutionId` and
    `AttemptId` (minted per call), so no identity is overwritten.
  - `applications/_shared/runtime_config_bridge.py:218` (adaptive routing key): feeds `should_route_canary_traffic`, a pure
    hash of tenant and key; siblings land in one cohort, no state is shared (checked at function level, not through the
    application bridge).
  - Other readers of `metadata["run_id"]`: only `token_optimization/signals.py:540` (unrelated benchmark signal).
- Tests: a production loop with a parent and two sibling children (context engine call is the replaced edge, builder
  real) asserts each child carries the canonical run id, distinct `graph_node_id`, `PARENT_NODE_ID` and `PARENT_RUN_ID`;
  assembly requests carry the canonical run id as `run_id` and `trace_id`; ACP minting and routing-key tests as above.
- Red: with `graph_executor.py:1071` set back to `f"{task.task_id}:{node.node_id}"`, the sibling test fails (1 failed, 8
  passed). Green: 9 passed.
- Limits: the assembly request does not itself carry the node id, so siblings are told apart upstream (metadata
  `graph_node_id`, `PARENT_NODE_ID`). Checkpoint and idempotency stores keyed by run id (`graph_executor.py` about lines
  1000 to 1010) already used the active run id before R2 and were not changed. Observed outside this scope: two
  sibling children run in parallel against the real context engine fail with `ValueError: Token ... was created in a
  different Context` in `intergrax/runtime/llm/model_call_attribution.py:95` (stack of pending context-assembly bindings
  never consumed because the stub agents make no model call). Not caused by the run id; reported, not repaired.

## V2-9: resume and replay under production posture

- Resume: one test through the real entry point (`UnifiedTaskRunner.run_task(..., resume_checkpoint=...)` ->
  harness port -> `NexusLoop.handle_task`), a production loop with a durable SQLite checkpoint store and a durable
  continuation state store, a HITL agent paused and then resumed. Doubles only at the edges (agent, LLM adapter). It
  asserts the run completes, that no `RetryEngine`, `AgentRouter`, `HandoffCoordinator`, `GraphExecutor` or `TaskPlanner`
  is constructed during resume, that the loop's executor is the same production executor, and that every kernel session
  built during resume is requested and built with `production_mode=True`.
- Replay: no distinct path. `git grep` finds no replay entry in `runtime/nexus`, `runtime/task` or `runtime/execution` that
  builds collaborators (`replay` matches only an idempotency conformance helper and a trace payload). Collaborators are
  constructed only in `NexusLoop.__init__`, `GraphExecutor.__init__` and `GraphExecutor.set_retry_policy` (which keeps the
  posture, R2).
- Red: the test fails without the product change (property absent). Limit: the "no collaborator is constructed" assertion
  is not seeded separately; its guard value is the revert of V2-5 and the construction spies themselves.

## Runs

- New file: 9 passed. With the five named existing files and `test_ue_11e_resume_recovery.py`: 55 passed, exit 0.
