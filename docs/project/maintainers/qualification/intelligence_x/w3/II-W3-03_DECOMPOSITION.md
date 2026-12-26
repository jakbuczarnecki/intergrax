# II-W3-03 - Dynamic decomposition

**State:** candidate prepared in phase A (IIS-W3-03). Tests were written, not run. No unseen-objective trial was executed; no decomposition quality is claimed.

- Source base: branch `ii-bundle-02` (`9b5d206de5`). Symbols refer to this change on that base.
- Owner: the existing planning path (overlap matrix sections 3 and 4). No second plan type, planner or store.

## 1. Plan shape

`PlanStep` gains optional `inputs`, `outputs`, `expected_evidence`, `covers_criteria` (lists of strings) and `estimate`. `estimate` is the one new value type, `PlanStepEstimate` (`llm_calls`, `tool_calls`, `total_tokens`, `wall_time_seconds`). Plans without these fields are unchanged.

A model step may name a `capability` without an `agent_id`; the router then selects the agent. When the task already has an `agent_id`, the existing executor routes an agentless step to that agent.

`ExecutionGraph` and `GraphExecutor` are unchanged: a node already receives prior outputs through the context manager. Declared inputs and outputs are checked at admission only; nothing checks at execution that a step delivered them.

## 2. Accepted goal

| Point | Behaviour |
|---|---|
| Entry | `NexusPlanningRunner.run(..., accepted_goal=None)` |
| To the planner | reserved `task.metadata["plan_accepted_goal"]`, set only during the planner call, so `plan(task, registry)` keeps its signature |
| Prompt | objective, constraints, criteria with mandatory flag and evidence expectation |
| Plan | `plan_validation_criteria(task, goal)` adds `goal:<criterion_id>`; the execution rule engine ignores these strings |
| Records | `plan_metadata` `goal_id`, `goal_revision` |

**Seam, not wired:** `NexusLoop` does not pass `accepted_goal` yet; IIS-W2-02 supplies the goal reference and resolves it, including the tenant match. Until then no goal check runs in a host.

## 3. Refusals

All go through `NexusPlanningRunner._validate` and the W3-02 repair loop. A "model plan" has `proposed_steps` and `used_fallback` not `true`.

| Code | Refused when | Applies to | LAB / production |
|---|---|---|---|
| `dependency_cycle` (W3-01) | cycle | all plans | both |
| `unproduced_input` | input is no output of a step it depends on, directly or transitively | all plans | both |
| `unknown_criterion`, `uncovered_criterion` | unknown id, or a mandatory criterion no step covers | all plans, only with a goal | both |
| `unknown_capability` | no routable agent declares it and it is not the task's own capability | model plans | both; in production an agentless step keeps the existing production message |
| `missing_capability` | neither agent nor capability | model plans | both |
| `unjustified_step` | multi-step, the step covers nothing and no step depends on it | model plans, only with a goal | both |
| `estimate_over_budget` | counts summed, or wall time of the longest dependency chain, above the remaining run budget | all plans with estimates | both, only when a budget is bound |

Why the scope differs:

- Deterministic, graph-seeded and fallback plans carry capabilities that no agent need declare (the research pipeline, trigger capabilities) and execute today.
- One non-model step without `covers_criteria` is treated as carrying the whole goal. Any other non-model multi-step plan declares no coverage and is refused once a goal is passed: the deterministic multi-agent and pipeline plans cannot decompose a goal.
- Coverage is the planner's assignment, not proof. Completion stays with Decision Verification.

## 4. Unjustified decomposition

`unjustified_step` is the only deterministic rule. Over-splitting, duplicated work, a step that claims a criterion it cannot serve and unreasonable estimates can only be judged by the phase B rubric.

## 5. Limits

- Estimates and evidence are optional: a model that omits them is not refused. Estimates are claims, not reservations; wall time assumes unlimited parallelism, so it is a lower bound.
- An empty plan is still not checked against the goal (existing behaviour).
- Coverage and capability rules rely on the planner recording `proposed_steps`; another model planner must do the same.

## 6. Seam for IIS-W3-04

A revised plan enters through `validate_nexus_plan` with the same goal, requested capability and remaining budget. Parent revision, invalidation map and preservation of completed work are not built.

## 7. Phase B

Run `test_plan_decomposition`, the W3-01 test list and the planning runner tests; then held-out objectives, independent of this author, with a rubric for coverage, order, granularity and estimate accuracy.
