# II-HW-E - a host for the Autonomous Work goal path

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`
(IIS-W8-06, IIS-W8-03, IIS-W2-01, IIS-W2-04; sections 1.8a, 1.8b)

Phase A candidate. Code and tests are written. Tests have since been run locally as diagnostics on the integration branch, which is not acceptance. Nothing here is a PASS claim.

## 1. Host

No existing host composes Autonomous Work: outside `intergrax/autonomous_work/` only
`applications/_shared/autonomous_work_goal_wiring.py` and the PostgreSQL bundle name its services or
repositories. `applications/_shared/autonomous_work_host_composition.py` adds
`compose_host_autonomous_work(execution=, tenant_id=, settings=)`. `settings=None` composes nothing.

Who has to call it: the application that builds `HarnessHostRuntime`, with `runtime.execution` and
`runtime.tenant_id`; it supplies `HostAutonomousWorkSettings`, resolves the repositories
(`resolve_autonomous_work_repositories`) and closes them. No application calls it today, so the path is
wired up to this function and not proven in a running host.

`task_for_execution` is required: it names the host `Task` for each dispatched
`ExecutionRequest[TaskExecutionInput, TaskResult]`.

## 2. Launch path

`HostTaskExecution.launch_root_execution(task, launch)` is the only new accessor. It uses the launcher
and runtime `execute` builds, keeps the worker's admitted identity, operation and authority decision,
and applies goal admission, revision admission, execution capacity, the active task registry, child
work ingress and the root authority ceiling. It denies a task of another tenant. It starts new roots
only. A delegate failure carries the execution id, so the reservation is bound to it.

Not the same as `execute`: no checkpoint resume, no recovery handoff. A `TaskResult` in a failed state
still counts as a dispatched execution.

## 3. Recovery ports

| Port | State | Reason |
| --- | --- | --- |
| dispatch | bound | existing adapter |
| execution outcome | bound by the shared host | its durable document store, in memory only outside production, or the supplied port |
| replan | unbound | replan exists only inside a Nexus run |
| human decision | unbound | `HumanDecisionPersistence` records answers; nothing accepts a request for a worker |
| escalation | unbound | `EscalationRouter.route` names a target for a `Task` and notifies nobody |
| capability acquisition, fulfilment | not composed | unchanged |

`HostTaskExecution` records each root ending under its execution id when it holds a store; see
II-W8-06 section 4 for the endings that stay unrecorded. A manual composition over an execution without a
store and without a read port leaves the port unbound.

## 4. Unresolved reservation

`WorkerBudgetAdmissionResult.replayed` marks a reservation that existed before the admission. With
`reject_replayed_dispatch` (set by the composition) a replayed `RESERVED` reservation is rejected as
`RESERVATION_UNRESOLVED`: it has no execution id, so no durable outcome can prove or disprove the
effect. An operator releases it (`WorkerAccountingRepository.release_reservation` for that logical
dispatch); it holds its concurrency slot until then. After release the same logical dispatch stays
refused; new work needs a new one. There is no operator surface for this yet. Direct users of the
dispatch service without the flag keep the previous behaviour.

Recovery in the composed object resumes original work only on a recorded successful ending (II-W8-06
section 4a). A host without an outcome reader therefore gets `UNAVAILABLE` and needs an operator.

## 5. Accepted goal revision

`WorkerGoal.accepted_goal_ref` is optional. The codec writes it only when set and reads it with a
default, so stored rows decode unchanged and no migration is needed (PostgreSQL stores the JSON
record). It is recorded only: dispatch does not copy it onto the host task, and admission uses
`Task.accepted_goal_ref`, which `task_for_execution` sets.

## 6. `HostRecoveryComposition`

The Autonomous Work host does not need it and it is not connected. It governs retry and resume of one
execution; worker dispatch creates new roots, and `HostTaskExecution` already holds its
`recovery_admission` for checkpoint resume. Autonomous Work receives Execution's refusals through
`ExecutionRecoverySelection`.

## Tests

`tests/unit/autonomous_work/test_iis_hw_e_aw_host.py`,
`tests/unit/applications/test_iis_hw_e_aw_host_composition.py`.
