# IIS-W6-08 Controlled stop and escalation

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`, block IIS-W6-08.
Base commit: `00ed5e5103`. Line numbers of changed files are those of the task commit; others are at the base.
Tests are written and were not run. Nothing here is verified or accepted.

## Stop reason mapping

`ControlledStopReason`, `intergrax/runtime/task/task_state.py:53`. It is a reading of `TaskState`; no state, wire value or terminal value changes.

| Reason | `TaskState` | Terminal value (from the state) | Obstacle input (`stop_reason_for_obstacle`, `task_state.py:108`) |
| --- | --- | --- | --- |
| completed | completed, partially_completed | completed | none |
| impossible | failed | failed | any other disposition |
| denied | failed, expired | failed | tenant_isolation_attempt; governance, authority, trust or terminal deny safe stop |
| budget_exhausted | failed, expired | failed | exhausted_budget |
| non_progress | failed | failed | stalled_workflow |
| cancelled | cancelled | cancelled | cancelled safe stop |
| waiting_for_human | waiting_for_human, needs_more_information | none | none |
| awaiting_reconciliation | waiting_for_human, failed, cancelled | by state | uncertain_external_effect, reconcile-first or uncertain disposition |

## What the code does

| Rule | Code | Wired to a host | Proven |
| --- | --- | --- | --- |
| Handler-created and decision-supplied waits get a deadline and `fail` on expiry (default 86400 s, constructor setting) | `runtime/interrupts/handler.py:53`, `:302`, `:339` | yes, every `ExecutionInterruptHandler` caller | no |
| Typed reason on a governance resolution | `handler.py:98` | no reader yet | no |
| Wait needs trigger and deadline or expiry rule; expiry never approves or completes | `runtime/human/escalation.py:71`, `:96` | no | no |
| Reserved escalation: reserving policy action, recovery answer `fail`, tried, options, consequence, deadline | `escalation.py:128` | no | no |
| Answer: authorized tenant and user, exact run, goal and plan revision, offered option, before expiry, not already resolved | `escalation.py:190` | no | no |
| Read-only trace: parent chain, cause, disposition, unsupported replay and gaps declared | `escalation.py:243` | no | no |
| Cancel request expires the pending human wait and keeps the request | `runtime/cancellation/coordinator.py:46`; late approval refused by `runtime/human/pause.py:396` | yes, through `CancellationCoordinator.request` | no |
| A node cancelled while running is marked `cancelled_in_flight` | `coordinator.py:82` | yes, `runtime/nexus/execution/graph_executor.py:534`, `:725`, `:816` | no |

## Existing behaviour relied on, unchanged

| Subject | Code | Proven here |
| --- | --- | --- |
| Completed nodes are kept on cancel | `coordinator.py` `mark_pending_graph_nodes_cancelled` | no |
| Reservations are released once; a second release raises | `runtime/execution/budget/ledger.py:376`, `:599` | no |
| Uncertain tool effect stays `UNCERTAIN` in the idempotency store; cancellation does not write it | `runtime/tools/idempotency_pre_effect_coordinator.py:229` | no |
| Escalation levels only rise and end in `fail_task` | `escalation.py:279`; `runtime/nexus/orchestration/hitl_runner.py:199` | no |

## Connecting line to IIS-W6-02

The recovery owner's `ExecutionRetryEligibilityResult` (`intergrax/contracts/execution_retry.py`) is passed as `ReservedEscalation.recovery`.
`fail` admits the escalation; `retry` and `cancel` refuse it. This item selects no alternative. No call site builds this input yet.

## Open gaps

| Gap | Where the change belongs |
| --- | --- |
| Continuation and declarative-policy requests are built without a deadline when none is configured | `runtime/human/governed_continuation_bridge.py:105`, `runtime/nexus/tools/declarative_policy_hitl_bridge.py:62` |
| Requests returned by an agent result are attached as given | `runtime/human/pause.py`, `HumanTimeoutCoordinator.attach_from_execution` callers |
| No caller raises `ReservedEscalation` or records its accepted answer | human pause path, `hitl_runner.py` |
| No host calls `reconstruct_stop`; the stop reason is not persisted | a read-only diagnostics surface |
| Approver `principal_type` and `auth_mode` are not checked against a required level | the authority owner |
| Cancel propagation to child runs was not changed or re-checked | `graph_executor.py`, owned by IIS-W4-06 |

## Phase B

- Run `tests/unit/runtime/human/test_iis_w6_08_controlled_stop.py`, the existing human, cancellation and interrupt handler tests.
- Confirm the new 24 h default against the long-running scheduler: waits that never expired before now fail at the deadline.
- Confirm `close_wait` on the MCP and task-control cancel paths.
