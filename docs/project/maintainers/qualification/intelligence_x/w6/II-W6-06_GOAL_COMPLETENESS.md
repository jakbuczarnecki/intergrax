Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# IIS-W6-06 Goal completeness verification

State: candidate prepared in phase A on branch `ii-w6-06-goal-completeness` (`ii-w2-04-completion` merged with `ii-w2-02-goal-binding`). Tests are written and were not run. No host path uses this yet.

## 1. What exists

`intergrax/runtime/nexus/orchestration/goal_completion.py`, `verify_goal_criteria`. For each mandatory criterion it builds a criterion-scoped `CandidateDecision` per offered artifact and runs the existing `VerificationPipeline` that the criterion's `verification_ref` resolves to. It returns `VerifiedGoalEvidence`, a `GoalEvidenceReader` over that run. No new verifier, store or ledger. `decision_verification.py`, `domain.py`, `validation_engine.py` and `task_finisher.py` needed no change.

## 2. Criterion to evidence matrix

| Situation | Result |
|---|---|
| Pipeline passes, structural and criterion stage both required | satisfied, decision reference |
| Domain oracle or artifact check challenges | not_satisfied, finding message |
| No artifact | unknown, `missing_artifact` |
| Artifact of another execution or run | unknown, `foreign_execution` |
| Artifact of another plan id | unknown, `stale_plan` |
| Goal revised since admission | unknown, `stale_revision` |
| Criterion changed or weakened | `GoalProjectionBindingError` (digest mismatch) |
| `verification_ref` resolves to nothing | unknown, `no_verifier` |
| Artifact validity or criterion stage absent or optional | unknown, `incompatible_verifier` |
| Domain verifier id equals the producing agent id | unknown, `self_verification` |

The agent result is only the candidate; its status and summary are not evidence.

## 3. Gaps

- `VerificationResult` does not record `verification_ref`. It is enforced when the pipeline is resolved, but a stored record cannot prove which verifier ran. Changing `contracts/decision_verification.py` is outside this write scope.
- "Plan revision" is compared as `plan_id`; no plan revision contract was found at this base.
- Self-verification is detected only by equal ids on the domain stage; profile separation stays the domain stage's `independence` setting.
- Results are not durable (IIS-W2-05).
- Receipt-backed criteria: the producer over the artifact store is IMPLEMENTED (II-W6-07, "Receipt producer"), with its open items there. A criterion needing receipts stays unsatisfied in a shipped path until those are closed.

## 4. Host wiring: missing inputs

`nexus_loop.py` is unchanged; wiring would need invented sources.

1. The accepted goal. `Task.accepted_goal_ref` carries only the reference. `AcceptedGoalSource` is held by `HostTaskExecutor` (`runtime/execution/host_task.py`) and is not passed to `NexusLoop`, which also needs it for `current_goal_ref`.
2. A `GoalCriterionVerifierResolver` composed by a host; none exists.
3. The mapping of graph node results to criteria (`GoalCriterionArtifact`); the plan does not name it at this base.
4. A point to run the async verification after graph execution: `GoalEvidenceReader.read` is synchronous and `graph_runner._project_goal` calls it directly. Make `read` async there, or await `verify_goal_criteria` in `graph_runner` before projecting. `graph_runner.py` is outside this write scope.

## 5. Phase B

Run `tests/unit/runtime/decision_verification_stages/test_iis_w6_06_goal_completeness.py` and the W2-04 tests; wire section 4; prove the path from a host. Rollback: stop passing `goal_request`.
