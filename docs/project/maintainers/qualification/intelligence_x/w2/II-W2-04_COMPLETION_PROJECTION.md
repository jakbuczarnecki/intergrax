Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# IIS-W2-04 Progress and completion projection

State: candidate prepared in phase A on branch `ii-w2-04-completion`, on top of `48a18baaa4`. Unit tests are written and were not run. Nothing here is qualified or accepted.

## 1. What exists

- `intergrax/runtime/nexus/orchestration/goal_completion.py`, `project_goal_completion`. A pure function; it stores nothing and verifies nothing.
- `graph_runner.py`, `NexusGraphRunner.run(goal_request=...)`. Projects before the terminal transition and returns it on `GraphPhaseOutcome.goal_completion`.
- `task_finisher.py`, `build_nexus_task_result(goal_completion=...)`. Writes `TaskResult.metadata["goal_completion.v1"]`; refuses a projection of another task or tenant, and a `COMPLETED` task with an unverified goal.

Without a goal both paths behave as before. II-W1-07_PACKAGES.csv expected a new contract `intergrax/contracts/goal_progress.py`; it was not added, the types live in the orchestration module.

## 2. Binding of evidence to a criterion

The evidence is a `VerificationResult` of Decision Verification. It belongs to a criterion only when its Decision identity scope is `goal_criterion_decision_scope(goal_ref, criterion_id)`: namespace `accepted_goal.criterion`, subject `goal_id/revision/digest/criterion_id`.

| Case | Effect |
|---|---|
| Other tenant, other goal, not a criterion scope | refused, listed as `unattributed` |
| Other revision or digest | refused `stale_revision` |
| Other task, run, attempt or execution | refused `foreign_execution` |
| Lower decision version | refused `superseded` |
| Different results for one decision version | `unknown` |
| Cited reference that cannot be resolved (`UnresolvedGoalEvidence`) | `unknown` |
| Passed without a passed stage of `verification_stage_kind` | refused `stage_not_covered` |
| Current `CHALLENGED` result | `not_satisfied`, finding messages are the blocker |
| No current record | `unknown`, `evidence_expectation` is the remaining work |

The verdict is `verified_complete` only when every mandatory criterion is satisfied and the execution is not waiting, failed, cancelled or expired. Step counts and agent output are not inputs. A graph run that would end `COMPLETED` with an unverified goal ends `PARTIALLY_COMPLETED`, or `FAILED` when the resilience policy forbids partial results.

## 3. Seam and what is not wired

- The accepted goal and reference are explicit arguments (`GoalProjectionRequest`). IIS-W2-02 adds the reference to Task and admission.
- `NexusLoop` (outside this write scope) passes neither `goal_request` to `run` nor `phase.goal_completion` to the finisher, so no host path uses the projection yet. The integrating step passes both.
- Early exits of `run` (failure, cancellation, waiting) carry no projection. None of them is a success state.
- No producer makes criterion-scoped decisions yet, and no `GoalEvidenceReader` implementation exists.

## 4. Durability: the rebuild claim and its gap

The projection is rebuildable from its arguments alone. Not all of them are durable today, as far as this step found:

- accepted goal: no store (IIS-W2-05);
- goal reference: not on Task or admission (IIS-W2-02);
- `VerificationResult` records: no persistence or codec found; finalized decisions are a different record and do not replace them;
- execution identity and terminal state: not examined here for a full rebuild.

Until these exist, a projection cannot be rebuilt after process loss; the stored `goal_completion.v1` metadata is a copy of the outcome, not a source of truth.

## 5. Limits

- `VerificationResult` does not record `verification_ref`, so only the stage kind is checked.
- A passed verification is not authorization or finalization.

## 6. Phase B

- Run `tests/unit/runtime/nexus/orchestration/test_iis_w2_04_goal_progress.py` and the existing `graph_runner` and `task_finisher` tests of that directory.
- Wire `NexusLoop`, the evidence producer and reader, and durable records; prove the path from a host.
- Rollback: stop passing `goal_request`; authoritative records stay.

## 7. Ends before verification

IMPLEMENTED: `NexusLoop` reports every end of a goal-bound run that stops before verification (planning stop, failure, pause, cancellation, goal or resume refusal): `goal_completion.v1` with every criterion unmet and `goal_end_reason.v1`. Refused invocations do not commit a run outcome. Not covered: refusals made by the host before `NexusLoop` (`runtime/execution/host_task.py`).

## 8. Partial work and the run summary

IMPLEMENTED (not verified): a `PARTIAL` agent result ends a graph run `PARTIALLY_COMPLETED` (or `FAILED` when
partial results are forbidden) and reads `failed` in `application_run_summary.v1`; `AgentRunStatus` has no
partial member. With or without a goal the summary no longer reads `succeeded` for a task that is not `COMPLETED`.

## Hosted run (local tests, not a qualification)

`tests/unit/applications/test_iis_w3_05_hosted_goal_run.py` (`test_a_record_the_producer_fabricates_is_not_progress`): a well-formed record returned by the producing agent does not count; only the host verifier does.
