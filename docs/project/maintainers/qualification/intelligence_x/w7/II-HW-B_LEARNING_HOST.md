# HW-B - host switch for the learning loop

Base: merge of `fa1985a4ca`, IIS-W7-03, W7-04, W7-06. Phase A: code and tests written; tests not run.

## Switch

`intergrax/applications/_shared/learning_loop_wiring.py`, `HostLearningLoop`; `build_harness_host_runtime(..., learning=...)`. Without `learning` the host path is unchanged.

| Piece | Opt-in | Host call |
|---|---|---|
| Experience reuse (W7-03) | `experience=` factory building `ExperienceAwarePlanner` | none; the runtime wraps its planner |
| Verified outcome feed (W7-01) | `adaptive=` with signal collection, `goals=`, `is_held_out=` | run goals through `loop.execution(runtime.execution, traces=runtime.observability.trace_store)` |
| Pattern publisher (W7-02) | `publication=` (all limits required) | follows a fed outcome only |
| Recommender (W7-04) | same `adaptive=` | `loop.recommender(qualification=..., proposal_builder=...)`, then `recommend`; proposes only |
| Controlled promotion (W7-06) | none | not called, see below |

The planner is wrapped in `harness_host_runtime.py` on the loop init spec; `host_orchestration_planner_classifier_wiring.py` is unchanged, since runtime may not import application wiring.

## What feeds

| Condition | Source |
|---|---|
| Task carries `accepted_goal_ref`, state `COMPLETED` | task, result |
| Runtime committed `accepted` (`goal_outcome.v1`) | `runtime/nexus/nexus_loop.py`, `_commit_goal_outcome` |
| Not held out | caller's `is_held_out` |
| Evidence re-projects to verified with a mandatory criterion | `VerifiedOutcomeFeed` |

Evidence is observed through `VerificationPipeline.observer` of the composed goal verifiers, held in memory per execution (at most 256 pending) and taken once.

## Limits

- Only runs through `loop.execution` learn; HTTP, queue and worker entry points that use `runtime.execution` directly do not.
- `loop.goals` must be the source the runtime admits goals from.
- A run resumed in another process, or verified with more than one record per criterion across retries, may be refused.
- Run metrics come from the persisted trace; if it is not readable when the run returns, the outcome is refused as unmeasured. Cost needs a traced cost or `run_budget.max_total_tokens`.
- Feed and publication run synchronously after the run; publication scans up to `scan_limit`.
- `experience_applied` runs are linked to an experiment by the host (`ExperienceAwarePlanner.link_run`); this loop does not.

## Missing for promotion (W7-06)

| Missing | Owner |
|---|---|
| A host experiment run that produces `StageMeasurement` through an `ExperimentSession` | host / experiments |
| Operator quality bounds and approval | Operator |

## Owner changes (not made)

| Owner | Change |
|---|---|
| Orchestration `runtime/nexus` | expose the goal verification results or a finished-goal hook on the run, so learning needs no observer capture and covers every entry point |
| Host transports | route goal-bound tasks through the learning execution |
| Memory | publisher grants and a durable experience port for the host scope |

## Phase B runs

| Run | Proves |
|---|---|
| `tests/unit/applications/test_iis_hw_b_learning_host.py` | opt-out identity, feed gates, failure isolation |
| Existing harness host runtime tests | unchanged path without `learning` |
| Goal-bound host run end to end with `learning` | evidence capture and trace metrics on the real runtime; unknown today |
