Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W8-06 - Autonomous Work persistent goals (phase A candidate)

State: candidate prepared in phase A on `dc02a7c36d` (`ii-integration` plus `ii-w6-02-recovery-selection`).
No test was run. **No host calls the composition**, so persistent goals stay off. Not qualified.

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
| replan | **unbound**; episode is escalated as `replan_unavailable` | replan exists only inside a Nexus run |
| human decision | **unbound** | `HumanDecisionPersistence` (`runtime/human/store.py`) records answers; nothing accepts a request for a worker |
| escalation | **unbound** | `EscalationRouter` (`runtime/human/escalation.py`) is bound to a `Task` |
| execution outcome | **unbound** | `ExecutionTerminalService` is keyed by tenant and task, not by execution id |
| capability acquisition and fulfilment | **not composed** | out of this item |

A host may pass the first four ports. `unbound_recovery_ports` on the composed object lists what is missing.

## 3. Host wiring (not applied)

No file held by another task has to change: `harness_host_runtime.py` needs no edit. An application that
wants goals adds this in its own host factory, after `build_harness_host_runtime(...)`:

```python
repositories = resolve_autonomous_work_repositories(runtime.environment.integration_profile)
goals = compose_autonomous_work_goals(
    tenant_id=runtime.tenant_id,
    workspace_id=workspace_id,
    repositories=repositories,
    authority_resolver=CollaborativeWorkAuthorityResolver(...),  # host's collaborative repositories
    budget_profile_resolver=budget_profile_resolver,
    root_execution_launcher=root_execution_launcher,
    cadence_resolver=cadence_resolver,
    progress_projection_resolver=progress_projection_resolver,
    goal_evaluator=goal_evaluator,
)
```

and calls `repositories.close()` when the host closes. Wake-up signals come from the application's existing
trigger; the composition starts nothing by itself.

`HostTaskExecution` exposes no public launcher port (`runtime/execution/host_task.py:607` is private), so the
host has to build `root_execution_launcher` itself (`build_default_root_execution_launcher` with a
`HostFacadeRootExecutionIntake`). That step is not proven here.

## 4. Limits and findings

1. Replay protection is partial. A reservation still `RESERVED` (crash between reserve and bind, or a second
   process) is accepted again, so a repeated effect is possible across processes. The in-flight set is
   process-local.
2. Without an escalation port an episode is marked `ESCALATED` and nobody is told.
3. Without an outcome reader an `IN_PROGRESS` episode reconciles to `UNAVAILABLE` and needs an operator.
4. `WorkerGoal` has no reference to the accepted goal revision of W2-01/W2-02. The W2-04 completion projection
   and W2-05 goal checkpoint are execution scoped and do not feed AW evaluation; the host supplies the progress
   projection resolver. The identity kept here is the AW goal id, revision, responsibility and worker.
5. Direct users of the recovery or dispatch services bypass these checks; they apply to the composed object.

## 5. Phase B

| Run or confirm | Note |
| --- | --- |
| `tests/unit/autonomous_work/test_iis_w8_06_goal_integration.py` | written, never run |
| `tests/unit/autonomous_work` dispatch, budget, recovery and architecture gate files | dispatch service changed |
| PostgreSQL repositories, two processes | replay limit 1 |
| Type check; a real host wiring with the launcher of section 3 | not done |

Rollback: do not call the composition, or revert the commit; no stored data or schema changes.
