Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# IIS-W2-05 Goal checkpoint

State: candidate prepared in phase A on branch `ii-w2-05-goal-checkpoint`, on top of `46c8cad433`. Unit tests are written and were not run. Nothing here is qualified or accepted.

## 1. What exists

All on the existing task checkpoint owner (`intergrax/runtime/long_running`), no second store.

- `goal_checkpoint.py`: the record `goal_checkpoint.v1` (accepted goal with revision and digest, execution binding, plan id and plan revision, criterion results with `verification_ref`), typed refusals, `record_accepted_goal`, `revise_checkpointed_goal` (only through `revise_accepted_goal`, compare-and-set), `record_goal_progress`, `resume_goal_from_checkpoint`, and `CheckpointAcceptedGoalSource` for `load_current_accepted_goal`.
- Resume eligibility and materialization reject a snapshot whose goal reference does not match the record (`REJECT_GOAL`).
- `Task.to_envelope` / `from_envelope` carry the goal reference (`accepted_goal_ref.v1`).
- Plan revision (input of W3-04, `2936dad211`): optional `RuntimeCheckpoint.plan_revision` and `invalidated_nodes`, derived from the graph dump. A node invalidated and not completed again is restored as pending without the old output, even though the execution tree still holds its completed entry. The restore also returns `task.metadata["plan_revision_context"]` from the snapshot.

## 2. Schema evolution (B-5)

Candidate classification: `ADDITIVE_BACKWARD_COMPATIBLE` for `runtime.runtime_checkpoint` and `runtime.task_checkpoint`. Not approved.

- `runtime_checkpoint.v2` is unchanged; `goal_state`, `plan_revision` and `invalidated_nodes` are optional. No DDL.
- A new reader reads an old record as no goal and no invalidation.
- The previous reader ignores the new fields. If it rewrites a checkpoint it drops them: the new reader then refuses the goal as missing (the snapshot still declares it), but an invalidation is lost silently.

## 3. Calls needed outside the write scope

- `planning_runner.py`: on resume use `PlanRevisionContext.from_metadata(task.metadata.get(...))` instead of planning again; do not pop it or rewrite it at revision 0.
- `graph_executor.py`: rebuild the graph from the accepted plan with `plan_revision` and `superseded_results` (from `graph_snapshot`) before `apply_runtime_checkpoint_to_graph`; write a graph-bearing checkpoint right after `apply_plan_revision`, otherwise a crash before the next one loses the invalidation.
- A host must call `record_accepted_goal` after the first checkpoint, `record_goal_progress` after verification, `resume_goal_from_checkpoint` on resume, and compose `CheckpointAcceptedGoalSource` as `accepted_goal_source`.

## 4. Limits

- No production writer of the goal record yet: a goal-bound paused task resumes only after the host recorded the goal (fail closed).
- The first checkpoint exists only from the first pause or save; recording needs it.
- The source is bound to one tenant task, because the store has no lookup by goal id.
- `uaep_executor` builds a `RuntimeCheckpoint` without these fields; only `persist_checkpoint` carries `goal_state` forward.
- The coordinator restore does not copy `accepted_goal_ref` from the snapshot; the resume target must hold it.
- A goal revision appends a checkpoint, so the next save of a running execution fails the compare-and-set.
- Verified criterion ids are not yet consumed by the W2-04 projection.
- The execution-tree resume plan and its historical results were not adapted to invalidation.
- Persisted variants are SQLite and PostgreSQL; there is no in-memory task checkpoint store. No database server was used. COMPAT-X inventory tests were not run.
