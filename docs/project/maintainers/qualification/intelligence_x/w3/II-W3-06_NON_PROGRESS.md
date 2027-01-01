Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# IIS-W3-06 Non-progress detection

State: candidate prepared in phase A on branch `ii-w3-06-non-progress`, on top of `ii-integration` `5b067b60d1` with `ii-w2-05-goal-checkpoint` merged. Unit tests are written and were not run. Nothing here is qualified or accepted.

## 1. What exists

| Item | Where |
|---|---|
| Facts and typed verdict `continue` / `alternative` / `stop` | `intergrax/contracts/progress_verdict.py` |
| Plan signature, detection, history, graph entry point | `intergrax/runtime/nexus/orchestration/non_progress.py` |
| Admission observation, restore of the accepted plan, bounded reaction | `orchestration/planning_runner.py` |
| Thresholds | `PlanLoopPolicy` (`planning/plan_loop_models.py`): `max_same_plan_repeats=1` (was unused), `max_identical_tool_retries=1`, `max_revisions_without_progress=2`; `max_replans` also bounds alternatives |

No store and no counter of its own. The history is a list of observations in `plan_metadata["progress_history.v1"]` of the accepted plan inside `plan_revision_context`, which `apply_plan_revision` keeps and the checkpoint coordinator restores. The verdict is in `task.metadata["progress_verdict.v1"]`. No clock is read for detection.

## 2. Rules

| Case | Rule |
|---|---|
| Progress | New evidence (node evidence or artifacts, tool result not rejected by W5-03), a newly satisfied criterion, or a running operation that `is_stalled_running_external_operation` does not call stalled |
| Repeated plan | Same signature (step ids, plan id and estimates ignored) admitted more than `max_same_plan_repeats` times since the last progress |
| Identical tool retry | Same operation and argument digest, no new result, more than `max_identical_tool_retries` retries |
| Revisions without progress | `max_revisions_without_progress` revisions or new plans since the last progress |
| Reaction | One alternative per repeated element, at most `max_replans` in the run, charged by `consume_replan`; otherwise stop with kind, repeated element and unmet criteria |
| Planning overhead | Attempts, revisions, latency; tokens and cost are `None` (not recorded per planner call) |

## 3. Restart

On a task with a `checkpoint_id` the planning runner takes the accepted plan from `PlanRevisionContext.from_metadata`, does not call the planner, keeps the revision and revalidates without the remaining budget. A goal of another revision plans anew and carries the history. The context is now written for long-running tasks too, not only with `replan_policy.v1`.

A restored plan with completed nodes is never replaced: node results are restored by node id (`apply_runtime_checkpoint_to_graph`), so a different plan could inherit them. A non-progress verdict there stops with `alternative_requires_plan_revision`.

## 4. Follow-up in `graph_executor.py` (in place, not qualified)

`GraphExecutor._observe_progress` runs in the batch loop with the recorded tool attempts (`_record_tool_attempts`); `running_operations` stays empty, the executor holds no operation states.

In the batch loop, directly after `if await self._apply_plan_revisions(...)` (the block that rebuilds `batches`):

```python
verdict = observe_graph_progress(
    task.metadata, graph, goal_completion=None, tool_attempts=(), running_operations=()
)
```

- `CONTINUE` or `None`: no change.
- `ALTERNATIVE`: `consume_replan()`; on success `record_alternative(task.metadata, verdict)` and hand `verdict.reason` to the pending nodes as replan feedback; on a budget error treat as `STOP`.
- `STOP`: end the run as failed with `verdict.reason`.

`tool_attempts_from_records` and `running_operation_ids` build the two inputs where the executor has the records. The graph must also be rebuilt from the restored revision (W2-05 note, section 3).

## 5. Limits

- `ToolCallRecord` has no result digest, so the adapter reports only failed or denied calls. W5-03 verdicts are only in traces; no producer passes them in.
- A step with new agent or capability that completes counts as new node evidence once, even without evidence entries.
- Evidence entries that carry per-run ids or timestamps would count as new.
- The history exists only where the context is written (dynamic replan or long-running).
- A non-progress stop sets no `reasoning_failure_kind`: the enum has no member for it (outside the write scope).

## 6. Phase B

- Run `tests/unit/runtime/nexus/orchestration/test_iis_w3_06_non_progress.py`, `test_planning_runner_plan_repair.py`, the W3-04 and W2-05 tests.
- Wire section 4 and prove stagnation, slow success and restart from a host.
- Rollback: raise the thresholds, or revert the call; checkpoints stay readable.

Update 2027-01-01: `tests/unit/runtime/nexus/execution/test_iis_w3_06_live_non_progress.py` covers bounded endless replanning and productive work on the live run.
