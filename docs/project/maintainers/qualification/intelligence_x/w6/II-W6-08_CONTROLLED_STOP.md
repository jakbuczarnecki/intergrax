# IIS-W6-08 Controlled stop and escalation

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`, block IIS-W6-08.
Base commit: `00ed5e5103`; `ii-w6-02-recovery-selection` (`8f8a7d01f5`) merged by `50070dc2bf`. Line numbers of changed files are those of the rework commit; others are at the merge.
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

## Rules as functions over existing types

The only new public types are `ControlledStopReason` and the error `EscalationRefused` (no existing error class means "escalation not admitted").

| Rule | Existing record and function |
| --- | --- |
| Only a reserved decision, after alternatives ran out | `PolicyDecision` (`require_human` or `escalate`) and `ExecutionRecoverySelection` (`chosen` is `STOP` or `ESCALATE`; a denied kind is refused): `runtime/human/escalation.py:67` |
| Tried, why reserved, options, consequence, deadline, `fail` on expiry | a `HumanRequest`: `escalation.py:77` |
| Exact run, goal revision and authorized principal | `HumanRequest.context_artifacts` entries `run:`, `goal:`, `principal:`, checked against `HumanApproverEvidence`, the pending run and `Task.accepted_goal_ref`: `escalation.py:112` |
| Answered once | unchanged: `HumanPauseCoordinator.claim_human_answer` (one compare-and-set), `pause.py:719` |
| Read-only trace | `ExecutionReconstruction` to (recorded reason, parent chain cause first, limitations): `escalation.py:132` |

## Not expressible on existing types

| Rule | Why |
| --- | --- |
| Answer bound to the exact plan revision | no field of `Task`, `HumanRequest` or `GovernedContinuationCorrelation` names the current plan revision; not checked |
| Goal revision in `GovernedContinuationCorrelation` | it has none; the goal revision travels as a `context_artifacts` string |
| A wait triggered by something other than a human answer | `HumanRequest` is the only bounded-wait record used here; a reconciliation wait has no deadline record |

## Wiring

| Behaviour | Code | Has a live caller | Proven |
| --- | --- | --- | --- |
| Handler waits get a deadline (86400 s default) and `fail` on expiry | `runtime/interrupts/handler.py:53` | yes | no |
| Every canonical wait (`WAITING_FOR_HUMAN`, `ESCALATED`) gets one; a repeated projection keeps it. Covers continuation bridge, declarative-policy bridge and agent-result requests that pause through `establish_canonical_hitl_pause` | `runtime/human/pause.py:224`, `:250` | yes | no |
| Answer binding check on claim and apply | `pause.py:652` | yes, `runtime/nexus/orchestration/intake_runner.py:133`, `:227`, `:267`, `:308`; it restricts only requests that carry the entries | no |
| Stop reason in `task.metadata["controlled_stop_reason"]` (waiting, denied, cancelled; removed on resume) | `pause.py:111`, `:224` | yes | no |
| `stop_reason` in the rejection and escalation events; escalation also records `tried`, `options`, `on_no_answer`, `expires_at` | `runtime/nexus/orchestration/hitl_runner.py:175`, `:209` | yes | no |
| Reserved escalation admission | `hitl_runner.py:228`, `:242` | **no**: the only caller, `intake_runner.py:290` (a human `escalate` answer), passes neither input | no |
| `reserved_escalation_request` | `escalation.py:77` | **no** | no |
| `reconstruct_stop` | `escalation.py:132` | yes, `applications/_shared/async_task_dispatch.py` run inspection | no |
| Cancel expires the pending wait; running node marked `cancelled_in_flight` | `runtime/cancellation/coordinator.py:46`, `:82` | yes | no |

## Changes still needed outside the write scope

| Where | Change |
| --- | --- |
| `runtime/nexus/orchestration/graph_runner.py:435` | `should_retry_run` returns a bool; take `select_run_recovery` instead and, when `chosen` is `ESCALATE` and policy reserves the next step, build `reserved_escalation_request` and pause on it |
| `graph_runner.py:859` | pass `bounded_human_wait(human_request, ...)` to `attach_to_task`; today the deadline is added by the projection that follows |
| `runtime/nexus/orchestration/intake_runner.py:290` | pass `reservation` and `recovery` once an agent-raised escalation stores them |
| `nexus_loop.py`, `graph_executor.py`, `harness_host_runtime.py`, `long_running/**` | none identified by this item |

## Reserved escalation from the automatic stop: not closable here

The stop on non-progress or exhausted strategies asks nobody. `reserved_escalation_request` needs a policy reservation (`PolicyDecision` `require_human` or `escalate`, Governance), an authorized principal, the goal reference and options. No host configures an approver on this path (`escalation_target` of ownership wiring is a descriptor; `EscalationTarget` is a response-parse outcome). Owner: Governance and host configuration.

## Frozen late-approval rule

`tests/unit/runtime/human/test_afs_w7_05_late_approval.py:263` expects a request without a deadline to stay answerable. It pauses through the legacy `HumanPauseCoordinator.apply_pause`, which is not bounded here, and `refuse_answer_after_expiry` (`pause.py:460`) is unchanged.
So the legacy projection can still hold an untimed wait; no production caller of `apply_pause` was found. `HumanTimeoutCoordinator.attach_from_execution` has no caller at all.
A request that configures its own `default_on_timeout` keeps it; this item does not override it.

## Existing behaviour relied on, unchanged

| Subject | Code | Proven here |
| --- | --- | --- |
| Completed nodes are kept on cancel | `runtime/cancellation/coordinator.py` `mark_pending_graph_nodes_cancelled` | no |
| Reservations are released once; a second release raises | `runtime/execution/budget/ledger.py:376`, `:599` | no |
| Uncertain tool effect stays `UNCERTAIN` in the idempotency store; cancellation does not write it | `runtime/tools/idempotency_pre_effect_coordinator.py:229` | no |

## Open gaps

- Approver `principal_type` and `auth_mode` are not checked against a required level (authority owner).
- Cancel propagation to child runs was not changed or re-checked (`graph_executor.py`, IIS-W4-06).

## Phase B

- Run `tests/unit/runtime/human/test_iis_w6_08_controlled_stop.py` and the existing human, cancellation, interrupt handler and HITL orchestration tests.
- Confirm the 24 h default against the long-running scheduler: waits that never expired before now fail at the deadline.
- Confirm `close_wait` on the MCP and task-control cancel paths, and that `task.metadata` keeps the stop reason across persistence.

Update 2027-01-01: `tests/unit/runtime/nexus/execution/test_iis_w6_08_alternative_before_stop.py` covers the alternative attempt before the safe stop.

## Budget across a pause

The default in-memory ledger factory keeps the account of a run attempt that ends waiting for a human or for
resources, and releases it when the attempt ends otherwise. A resume in the same process continues from it
(`tests/unit/runtime/human/test_iis_w6_08_budget_across_resume.py`).

Open:

- A process restart loses the in-memory account; the resumed run starts from zero. Only the durable ledger
  (`INTERGRAX_RUN_BUDGET_LEDGER_DB`) keeps it.
- More than 4096 paused runs drop the oldest account, with the same effect.
