# II-W3-04 Dependency and ordering revision

Item IIS-W3-04. Base commit `16c5f2f657` (W3-03 plus bundle 03). Implementation only: the tests were written and not run.

## 1. State at the base

MODIFY_PLAN could be authorized (`runtime/interrupts/handler.py`, `allow_dynamic_replan` with a replan boundary) and charged (`runtime/nexus/uaep/uaep_executor.py`, `consume_replan`), but no code applied `PlanDelta`.

## 2. The revision

- One lineage: the plan keeps `plan_id`; `NexusPlan.revision` and `ExecutionGraph.plan_revision` count revisions. No second plan, store or controller.
- Request: `PlanDelta` with `parent_plan_id` and `parent_revision`; `description` is the reason; `add_nodes`, `replace_nodes` (full step definitions, dependencies included), `remove_node_ids`; `requested_by`, `goal_revision`. A delta without a parent stays a suggestion and changes nothing.
- Accepted plan of a live run: `PlanRevisionContext` under `task.metadata["plan_revision_context"]`, written by the planning runner only when the task carries `replan_policy.v1` (dynamic replan enabled). Runs without it get no new metadata. An agent reads the parent id and revision from it.
- Record: `PlanRevisionRecord` (parent, new revision, requester, reason, goal revision, added, removed, changed, dependency changes, invalidated, preserved, topology before and after, refusals). The requester is the executing agent.

## 3. Admission and charge

1. Governance: the handler allows a revision only with `allow_dynamic_replan` and a replan boundary, and runtime policy may still refuse it. `admitted_plan_revision` accepts only a completed execution whose recorded resolution is allow. Handoffs (also MODIFY_PLAN) are excluded and unchanged.
2. Budget: charged once, at decision admission in the UAEP executor. `apply_plan_revision` charges nothing. A refused revision keeps the charge: the request was made.
3. Parent check against the accepted plan and the graph, then goal revision: otherwise `stale_revision` or `stale_goal`.
4. Any added, dropped or edited delegation, or a new agent on a delegated step: `permission_widening`.
5. `validate_nexus_plan` with the same goal, requested capability, production mode and remaining budget, as a model-proposed plan (cycle, unknown agent or capability, unproduced input, criteria, estimates). Estimates of completed, unaffected steps are not counted again.
6. Active and unsettled nodes (section 4).

The check and the change have no await between them, so two requests against one parent cannot both apply. A refusal changes nothing and is emitted.

## 4. Effect on the live run

- Applied after a batch has settled: no node of the run is active. Waiting is the only per-node settlement available; `CancellationCoordinator` cancels the whole task, not one node. A pending cancellation stops application.
- `apply_plan_revision` still refuses an affected node that is running or paused (`active_node`), and one that failed or ended partial after using tools (`unsettled_effect`). The graph holds no typed unknown-effect fact (`ExternalEffectOutcome.UNKNOWN` is not projected onto nodes), so the second rule is a conservative substitute. The whole revision is refused, not the unaffected part.
- Affected = changed and removed steps plus everything depending on them in the old or new topology. Affected results move to `ExecutionGraph.superseded_results` with their evidence; affected nodes run again, linked to the earlier execution through the Decision-revision rerun marker. Other completed nodes keep results and are not run again. Handoff nodes stay only when nothing they depend on changed.
- Event: `PLAN_UPDATED` with the record, `replans_charged` and where it was charged.

## 5. Restart recovery needs (IIS-W2-05)

Not built. A restart after a revision needs:

- the accepted context used instead of replanning (the planning runner drops and rewrites it at revision 0 on every planning pass);
- the graph rebuilt from that plan with `plan_revision` set, and `superseded_results` persisted;
- invalidated, not yet rerun nodes marked in the checkpoint: the execution tree still says completed with the old output, so `apply_runtime_checkpoint_to_graph` would restore it.

## 6. Changes needed outside the write scope

- `runtime/nexus/orchestration/graph_runner.py`: after `graph_executor.execute` it still uses the revision 0 `plan` (validation criteria, finished result). It should read `PlanRevisionContext.from_metadata`.
- `runtime/nexus/context/context_manager.py`: `record_node_output` has no retraction, so shared-context entries of superseded nodes remain until the node runs again, and permanently for removed nodes.
- `accepted_goal` stays `None` until admission passes it (IIS-W2-02); goal criteria are then not checked.

## 7. Evidence

- Exists and wired: the paths above.
- Proven: not by tests. A local smoke script exercised one applied revision, one cyclic refusal, handler admission, and a live graph run with a stubbed node execution. Not exercised: a real UAEP agent emitting a revision, budget exhaustion, restart.
- Tests (not run): `tests/unit/runtime/nexus/execution/test_iis_w3_04_plan_revision.py`.

Update 2027-01-01: `tests/unit/runtime/nexus/execution/test_iis_w3_04_live_revision.py` covers changed-node re-admission, remaining budget and removed shared-context evidence on the real GraphExecutor.
