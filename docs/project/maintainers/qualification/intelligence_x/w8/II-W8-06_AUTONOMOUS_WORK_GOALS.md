Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W8-06 - Autonomous Work persistent goals (phase A candidate)

State: candidate prepared in phase A; outcome recording added on `ii-gap-aw` on `dc02a7c36d` (`ii-integration` plus `ii-w6-02-recovery-selection`).
Only the targeted files of section 5 were run. **No host calls the composition**, so persistent goals stay off. Not qualified.

`AS/` = `intergrax/applications/_shared/`, `AW/` = `intergrax/autonomous_work/`.

## 1. What the candidate changes

| Deliverable | Mechanism | Evidence |
| --- | --- | --- |
| Host composition | `compose_autonomous_work_goals` over the existing wake-up, evaluation, budget, accounting, dispatch and recovery services; no new public type, scheduler or store | `AS/autonomous_work_goal_wiring.py:312` |
| Explicit inputs | tenant, workspace, repositories, authority, budget profiles, launcher, cadence, progress projection, evaluator; a missing one raises `IntegrationConfigurationError` | same |
| One goal store | all repository backends must be the same; `production_mode` (default) needs durable, non-reference ones | `AS/...wiring.py:86` |
| Tenant and workspace pinned | wake-up and recovery check the principal binding; dispatch refuses another principal scope and releases the reservation | `AS/...wiring.py:230`, `AW/worker_execution_dispatch.py:210` |
| Duplicate dispatch | source ref derived from wake-up and goal (or episode and attempt); in-process in-flight set; a reservation already bound to an execution is refused | `AS/...wiring.py:152`, `AW/worker_execution_dispatch.py:184` |
| Approved work only | goal dispatch needs an accepted wake-up and an `ACTION_REQUIRED` decision for the same worker, goal and revision | `AS/...wiring.py:258` |
| Recovery dispatch port | thin adapter over the dispatch service: same goal and responsibility, same revision, scopes not wider than the episode's | `AS/...wiring.py:165` |
| W6-02 selection | a strategy that Execution refused is not run | `AS/...wiring.py:296` |

The new dispatch arguments default to off, so current callers keep their behaviour.

## 2. Recovery ports

| Port | State | Why |
| --- | --- | --- |
| dispatch | bound (adapter above) | existing dispatch service |
| replan | **unbound**; episode is escalated as `replan_unavailable` | replan exists only inside a Nexus run; no port prepares an alternative target |
| human decision | **unbound** | `HumanDecisionPersistence` (`runtime/human/store.py`) records answers; nothing accepts a request for a worker |
| escalation | **unbound** | `EscalationRouter` (`runtime/human/escalation.py`) is bound to a `Task`; `NotificationAdapter` is async and needs a task id and channel, the port is synchronous and episode scoped; owner Autonomous Work |
| execution outcome | bound by the shared host (section 3) | `HostTaskExecution` records each root ending in `ExecutionTerminalOutcomeByExecutionIdStore` |
| usage provider | **unbound**; usage stays unknown | budget snapshots are keyed by tenant and run, not by execution id, and the shared host wires no run budget persistence; owner Execution |
| live progress projection | **not bound** | the W2-04 goal completion is execution scoped and has no reader keyed by `WorkerGoal`; owner Autonomous Work |
| capability acquisition and fulfilment | **not composed** | out of this item |

A host may pass the first four ports. `unbound_recovery_ports` on the composed object lists what is missing.

## 3. Host wiring (opt-in in the shared host)

`build_harness_host_runtime(autonomous_work=HostAutonomousWorkSettings(...))` composes the goals over the host's
own execution and tenant; the result is `runtime.autonomous_work` and `runtime.close()` closes the repositories.
Without settings nothing changes. The host does not start when a required port or the tenant is missing, or when
a strict host asks for `production_mode=False`. The composition starts nothing by itself: wake-up signals come
from the application. No shipped application passes the settings (open product choice).

| Port | Implementation that exists | Supplied by |
| --- | --- | --- |
| repositories | `resolve_autonomous_work_repositories(profile)` | application |
| authority resolver | `CollaborativeWorkAuthorityResolver` over collaborative repositories | application |
| budget profile resolver | mapping and static resolvers, host-declared policies | application |
| root execution launcher | `HostTaskRootExecutionLaunchPort` | composed here |
| cadence resolver | `MappingGoalEvaluationCadenceResolver` | application |
| progress projection resolver | `MappingGoalProgressProjectionResolver`, declared values only; no projection from execution | application; a live one: Autonomous Work |
| goal evaluator | `DeterministicThresholdGoalEvaluator` | application |
| `task_for_execution` | none; it is the application's own mapping | application |
| execution outcome (optional read port) | the host document store if durable; in memory only outside production; else unbound | composed here, or application |
| replan, human decision request, escalation (optional) | none | Autonomous Work |
| usage provider (optional) | none (no per-execution final usage) | Execution |
| capability acquisition and fulfilment (optional) | none | Autonomous Work |

## 4. Limits and findings

1. The composed object refuses a replayed reservation (`II-HW-E_AW_HOST.md` section 4). The in-flight set
   is process-local; two processes were not run.
2. Without an escalation port an episode is marked `ESCALATED` and nobody is told.
3. Without an outcome reader an `IN_PROGRESS` episode reconciles to `UNAVAILABLE` and needs an operator.
   With one, an execution with no recorded ending reads as `IN_PROGRESS`: still waiting, failed before the
   delegate started, killed or asyncio-cancelled, or the store write failed (logged). `CANCELLED` and `EXPIRED`
   are recorded as `FAILED`; the published terminal event and the shared state mapping are unchanged. A resume
   under a new execution id does not settle the earlier id.
4. `WorkerGoal` has no reference to the accepted goal revision of W2-01/W2-02. The W2-04 completion projection
   and W2-05 goal checkpoint are execution scoped and do not feed AW evaluation; the host supplies the progress
   projection resolver. The identity kept here is the AW goal id, revision, responsibility and worker.
5. Direct users of the recovery or dispatch services bypass these checks; they apply to the composed object.
6. The generic recovery service without `require_recorded_success` still takes `DISPATCHED` as success when
   no reader is bound or the read is `UNAVAILABLE`. The composition sets the flag. A `DISPATCHED` result
   without an execution id cannot exist: `WorkerExecutionDispatchResult` rejects it.
7. A claimed attempt without an execution id (crash or unexpected error during dispatch) answers
   `RECONCILIATION_REQUIRED` on every later call and dispatches nothing. Only a deadline closes it
   (`ESCALATED`); there is no operator surface or listing. Reservations are per worker, so other workers
   are not held up.
8. Found while checking the same pattern, not changed:
   - `intergrax/runtime/nexus/orchestration/application_run_summary_builder.py:17,68`: `PARTIAL`, and any last
     result other than failed or waiting, summarises as `SUCCEEDED`. Without an accepted goal,
     `task_finisher.py` can report that beside a task state that is not completed. Owner Runtime.
     Closed since (not verified): see `II-W2-04_COMPLETION_PROJECTION.md` section 8.
   - `intergrax/runtime/execution/host_task.py:231`: on the direct agent path `NEEDS_INPUT` ends the task as
     `FAILED`, so recovery would count a waiting run as a failed attempt. Not a false success. Owner Execution.
     Re-checked, not changed: the direct path writes no task checkpoint or pause record, so the run cannot be
     resumed (`resume_admission.py` needs a checkpoint in a waiting state) and a waiting task state would never
     end. Run status stays `PAUSED` (asserted by `test_host_task_run_summary.py`). A fix needs direct-run
     pause and resume in `runtime/execution`.

## 4a. How a recovery attempt is judged (retry and replan)

| Recorded ending after `DISPATCHED` | Result |
| --- | --- |
| `SUCCEEDED` | original work resumed, episode `SUCCEEDED` |
| `FAILED` | failed attempt: episode `PENDING` for the next one, `FAILED` at the limit; nothing is resumed |
| none yet (for example waiting for a person) | `ATTEMPT_DISPATCHED`, episode `IN_PROGRESS`; a later call reconciles it |
| `UNAVAILABLE` or no reader, composed object | `UNAVAILABLE`, episode `IN_PROGRESS`, nothing resumed or dispatched again |
| `UNAVAILABLE` or no reader, generic service without the flag | `DISPATCHED` counts as success |

In the same composition the run summary of a task with an unverified accepted goal no longer reads
`succeeded`; it agrees with the task state (`task_finisher.py`): `paused` for a waiting state, `cancelled`
for a cancelled task, otherwise `failed`.

Reconciliation applies the same rule: a failed run is one failed attempt, so while attempts remain the episode
returns to `PENDING`; before, the first failure observed by reconciliation failed the whole episode. Other
strategies (capability fulfilment) still fail on it; their dispatch path already leaves the episode
`IN_PROGRESS`. A new attempt claim now clears `last_execution_id` in both repositories, so reconciliation
cannot judge an unbound attempt by the previous run; such a claim reads as `RECONCILIATION_REQUIRED`.

## 5. Phase B

| Run or confirm | Note |
| --- | --- |
| `tests/unit/autonomous_work` goal integration, dispatch, budget, recovery and gate files; host composition and outcome tests | run on `ii-gap-aw`, passed |
| PostgreSQL repositories, two processes | replay limit 1; the claim change was not run on PostgreSQL |
| Type check; a real host wiring with the launcher of section 3 | not done |

Rollback: do not call the composition, or revert the commit; no stored data or schema changes.
