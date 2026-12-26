# II-HW-D - delegation, non-progress and controlled stop

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`
(IIS-W3-06, IIS-W4-02, IIS-W4-06, IIS-W5-03, IIS-W6-01, IIS-W6-08). State: candidate prepared in phase A.
Tests are written and not run.

## Done

- W4-02: `SubtaskContract.max_cost_micros` is carried into `DelegationSpec`. A child limit can only
  narrow the parent: the budget ledger reserves it against the parent.
- W3-06 / W5-03: `graph_executor` records, per node, digests of each declarative tool call (tool id,
  arguments, successful output; never content). Only the calls of a node that failed reach non-progress
  detection, counted within that node: completed and paused nodes are not charged.
- A raw output digest ends the repeat streak of its own call but is not progress, so a timestamp or id
  cannot hide a repeated plan or revisions without progress. This needed a change in `non_progress.py`
  (`_progress_flags`): one field drives both, so the executor could not separate them. Only a result with
  a verdict counts as progress.
- A digest failure records nothing and never changes the call's result.
- W3-06: `ReasoningFailureKind.PLANNER_NON_PROGRESS`, set by `graph_runner` on a non-progress stop.
- W6-01, II-OPR-06.03: `ReasoningFailureKind.PLANNER_STALE_REVISION`, carried in the plan revision event
  when the existing stale-revision check refuses a change.
- W6-08: a graph HITL pause names `plan:<plan_id>@<revision>`. A resume whose answer names an earlier
  revision of that plan fails closed before any step runs (stop reason `denied`).

## Not done, with the reason

- W4-02, configured delegation policy on the two child ports: their only callers
  (`mcp_server_engine.py`, `production_agent_capability_runtime.py`) hold no `RuntimeConfig`, and both
  callers are outside this package. Needed there: pass
  `authority_policy=resolve_execution_authority_policy_from_runtime_config(config)`, which needs a config
  field on `McpServerCompositionDeps` and a parameter on `build_production_agent_capability_runtime`.
- W4-06, unsettled effects by node: the idempotency store is keyed by tenant and key, the side-effect
  ledger by run and step index; neither answers per node. Unknown stays blocked.
- W6-08, `reconstruct_stop`: it needs an `ExecutionReconstructionReader`; the orchestration runtime
  composes none, and its composer (`nexus_loop.py`) is outside this package. It still has no caller.
- W6-01, II-OPR-06.16 (poisoned experience): no existing check detects it. Missing.
- W6-01: the obstacle table (`default_failure_classifier.py`) still lists no signal for 06.03.

## Limits

- Only calls through the host declarative tool invoker are recorded. An agent host that supplies its own
  invoker, and catalog calls outside that port, are not.
- A W5-03 rejection appears as a failed call (no evidence); the typed verdict is not carried.
- A looping node that completes, or that fails only after outputs that differ each time, is not detected
  as an identical retry. The same call repeated once per node across different nodes is not either.
- No producer sets a verdict yet, so tool results do not count as progress.
- The plan binding covers the graph HITL pause. A different `plan_id` (new planning) is not judged, and a
  request rebuilt from the continuation record alone carries no binding.

## Phase B

- Run the five `test_iis_hw_d_*` files, then the existing tests of `graph_executor`, `graph_runner`,
  HITL resume, non-progress, reasoning-failure wiring and obstacle classes.
- Confirm on a restored checkpoint that the plan binding survives to the resume.
