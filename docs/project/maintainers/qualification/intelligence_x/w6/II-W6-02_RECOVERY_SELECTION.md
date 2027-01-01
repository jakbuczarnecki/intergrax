# IIS-W6-02 - Recovery strategy selection (phase A candidate)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

Nothing here was executed as a test. No new controller, store or taxonomy: the decision uses
`RecoveryStrategy`, `ObstacleDisposition` and `ExecutionFailureClassification`.

## Selection

`intergrax/runtime/execution/retry/service.py:157` `select_execution_recovery`, first match wins:

| Condition | Chosen |
| --- | --- |
| governance, authority or trust denial; tenant obstacle | STOP, every alternative refused |
| cancelled or terminal | STOP |
| exhausted budget (existing ledger, read only) | STOP |
| unknown external effect (also with an idempotency guarantee) | WAIT (reconcile first) |
| non-progress verdict ALTERNATIVE / STOP | REPLAN / STOP |
| obstacle needs reconciliation | WAIT |
| obstacle not recoverable, or unrecognised signal | STOP |
| retry policy allows, failure not identical, obstacle not terminal | RETRY |
| attempts exhausted with a known obstacle | ESCALATE |
| identical failure or obstacle that retry cannot clear | REPLAN |
| anything else | STOP |

Result: `ExecutionRecoverySelection` (`intergrax/contracts/execution_retry.py:184`): obstacle,
classification, chosen strategy, refused alternatives with reasons, evidence. Compensation is
never selected; it stays with the execution-reliability authorization.

## Production callers

- `ExecutionAttemptRetryService.transition_for_retry` (`service.py:299`) moves to a new attempt
  only on RETRY. The graph runner already calls it.
- `RetryCoordinator.should_retry_run` (`runtime/nexus/retry/coordinator.py:41`) goes through
  `select_run_recovery` (`:52`). The graph runner already calls it.
- Stall: `NonProgressKind` members map to `STALLED_WORKFLOW`
  (`default_failure_classifier.py:221-223`). This supersedes the 06.13 row of the W6-01 note.

## For IIS-W2-06

`graph_runner.py:292-295`, replace the `classify_execution_failure(...)` argument with:

```python
            classification=classify_retry_failure(reason="graph_retry", failure_class=FailureClass.QUALITY_ERROR),
```

Imports: `classify_retry_failure` from `intergrax.runtime.execution.retry.service`, `FailureClass`
from `intergrax.contracts.resilience_policy`. If the runner knows of a policy block or an
unsettled effect, pass `policy_blocked=` or `has_unknown_side_effect=`. Today it passes neither,
and neither identical-failure nor the progress verdict.

`harness_host_runtime.py`, in `build_harness_host_runtime` after
`assert_reliability_assembly_valid(...)`, with a new builder argument
`recovery_settings: HostRecoverySettings | None = None`:

```python
    host_recovery = compose_host_recovery(recovery_settings, tenant_id=resolved_tenant_id)
```

## Host opt-in

IMPLEMENTED: `create_governed_contractor_backend_app(recovery_settings=)` passes the settings to
`build_harness_host_runtime`, `None` by default. No host supplies values: the policies are a product choice.

## Gaps

- `build_host_task_execution` (`runtime/execution/nexus_host_execution.py:40`) has no
  `recovery_admission` argument, so a composed admission port cannot reach `HostTaskExecution`.
- `HarnessHostRuntime` has no field for the composition; nothing consumes it yet.
- Self-Healing is composed for decisions only; execution gates and action providers stay with
  their owner.
- Budget exhaustion checks total tokens, LLM calls, wall time and cost. A limit configured as
  zero reads as exhausted.
- `RuntimeErrorCode.QUALITY_ERROR` routes to malformed tool result in the obstacle table; the
  coordinator therefore passes only `STALLED` as an obstacle signal.

## Phase B

Run `tests/unit/runtime/execution/test_iis_w6_02_recovery_selection.py`,
`test_iis_w6_01_obstacle_classes.py`, the retry coordinator tests, the NPSC-5E retry tests,
type check and the TYP ratchet.

## Run retry and unsettled effects

IMPLEMENTED: the whole-run retry refuses when a failed node has an effect that may already have happened (`GraphExecutor.has_unsettled_effect`: unknown effect, tool without a side-effect-free declaration, uncertain compensation job) and records `awaiting_reconciliation`.

IMPLEMENTED: a retried root execution gets a new root `ExecutionId` for its new attempt (`open_retry_attempt_root_execution` in `runtime/execution/runtime.py`): identity, a shared participant of the same run budget under the previous root, failure-evidence attempt and the lineage segment of the new attempt.

What the new root carries, each through its owner: the effective profile revision pin (the same revision and fingerprint, `ChildExecutionContextInheritancePort.inherit_child_context` from the previous root, never a fresh resolution); the budget (shared participant of the run ledger); the failure-evidence context; the lineage segment; and the identity a later safe pause is recorded under (`runtime/execution/boundary.py`). Skill pins are taken at first use, not at admission.

IMPLEMENTED: a middleware hook `BLOCK` is recorded on the agent result as a denial, so local retry, role exchange and run retry do not repeat the blocked step.

Open: a goal-bound, child or paused execution is not retried in place and the run ends with its failure. The goal binding, the parent edge and a pending continuation name the ExecutionId; `runtime/execution/authority/goal_binding.py` (`bind_root_goal_binding`, `root_goal_refusal`) offers no rebinding of a goal to a new attempt's root.

Update 2027-01-01: Reconcile then effect for a not-started effect is asserted by `test_w2_crash_after_admission_before_backend` (suspended-operation re-entry). Open: no run path settles an uncertain effect and then performs the new one.
