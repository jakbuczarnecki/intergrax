# II-W6-01 Common obstacle classification

State: candidate prepared in phase A. Base: `b4128369bd`. Nothing here is executed, reviewed or accepted.

Change class (candidate, not approved): EXTENSION_REQUIRED, EVOL-X. Additive types in `intergrax/contracts/execution_retry.py`; no existing enum value or wire form changes. Neither contract file is byte-frozen: the TYP ratchet records a sha256 as baseline data and fails on `Any`/`object`/reflection counts; the ARCH-FREEZE contract manifest lists the module symbols at its own G2 tree and marks both modules `PUBLIC_CANDIDATE`. `resilience_policy.py` is unchanged.

## What the mapping is

- Types: `ObstacleClass`, `ObstacleDisposition`, `ObstacleSignalRef`, `ObstacleOwner`, `ObstacleRecoverability`, `ObstacleUncertainty` (`intergrax/contracts/execution_retry.py`).
- Table and lookup: `obstacle_disposition(class)`, `resolve_obstacle(signal)` in `intergrax/runtime/execution/reliability/default_failure_classifier.py`. A signal is named by declaring module, type and member, so the table imports no owner runtime.
- It routes. It retries nothing, stores nothing and starts no recovery. A safe stop can never be a retryable kind (refused at construction).
- Anything unrecognised resolves to `obstacle_class=None`, `uncertain`, `UNKNOWN_UNSAFE`.
- No production caller uses the lookup yet; wiring belongs to IIS-W6-02 or later.

## Crosswalk

Paths are under `intergrax/`; line numbers are at the candidate. "declared only" means the value exists but no raise or return site was found outside its declaring module.

| II-OPR | Class | Signal (file:line) | Owner | Recoverability | Disposition | Evidence | Safe stop | Forbidden |
|---|---|---|---|---|---|---|---|---|
| 06.01 | unavailable model | `LLMProvider{Timeout,ModelNotFound,Overloaded,Server,Connection}Error` (`llm_adapters/contracts/provider_error.py:100,122,130,136,140`; raised through `provider_error_class_for`) | model adapters | owner bounded | transient | category, provider, model, status | UNKNOWN | unpermitted model; unbounded retry |
| 06.02 | invalid plan | `ReasoningFailureKind.PLANNER_PARSE_FAILED`, `PLANNER_VALIDATION_FAILED` (`contracts/reasoning_failure.py:13,15`) | planning | owner bounded | terminal | validation errors, plan identity | CONTRACT_ERROR | running any step of the plan |
| 06.03 | stale plan revision | none typed. Only the string `REFUSAL_STALE_REVISION` (`runtime/nexus/planning/plan_revision.py:34`); goal revision enums are a different subject | planning | owner bounded | terminal | named and accepted revision | CONTRACT_ERROR | overwriting the accepted revision |
| 06.04 | failed agent | `TerminalReason.ERROR` (`contracts/agent_run_enums.py:63`), `AgentRunErrorCode.INTERNAL_ERROR` (`:51`) | agent runtime | owner bounded | terminal | run errors, terminal reason | NON_RETRYABLE_PERMANENT | reporting success |
| 06.05 | lost worker | no liveness detector. `CertifiedOwnerLossReason.WORKER_LOST`, `LEASE_EXPIRED_WITH_LIVENESS_PROOF` (`contracts/certified_owner_loss_evidence.py:25,26`) name loss already certified | execution | reconcile first | uncertain | loss evidence, ownership epoch | UNKNOWN_UNSAFE | takeover without certified evidence |
| 06.06 | process interruption | `ExecutionCheckpointStatus.INTERRUPTED` (`runtime/long_running/execution_tree_checkpoint.py:32`), `SlotRecoveryDisposition.INTERRUPTED` (`contracts/partial_recovery.py:28`) | execution | reconcile first | uncertain | checkpoint, settled effects | UNKNOWN_UNSAFE | replaying an unsettled effect |
| 06.07 | duplicate delivery | `ExecutionContinuationErrorCode.DUPLICATE_CONTINUATION`, `ALREADY_RESUMED` (`contracts/execution_continuation.py:136,133`), `DecisionFinalizeDisposition.IDEMPOTENT_REPLAY` (`contracts/decision_finalization.py:37`). No common message-level duplicate signal | execution | none | terminal | first delivery identity | UNKNOWN_UNSAFE | applying it twice |
| 06.08 | malformed tool result | `RuntimeErrorCode.QUALITY_ERROR` (`contracts/runtime_error_code.py:19`; set at `runtime/nexus/tools/tool_verify_hooks.py`, but broader than malformed output), `ExternalWorkErrorCode.MALFORMED_PROVIDER_RESPONSE` (`contracts/external_work.py:469`, declared only) | tools | owner bounded | terminal | rejection reason, effect certainty | NON_RETRYABLE_PERMANENT | using the output; assuming no effect |
| 06.09 | contradictory evidence | `ChallengeDefectFamily.CONTRADICTORY_EVIDENCE` (`contracts/evidence_claims.py:70`, declared only) | decision verification | owner bounded | uncertain | challenge with both references | NON_RETRYABLE_PERMANENT | picking one side |
| 06.10 | uncertain external effect | `ExternalEffectOutcome.UNKNOWN` (`contracts/enterprise_reliability/outcome.py:19`), `ToolEffectCertainty.UNCERTAIN` (`contracts/tool_execution_outcome.py:22`), `ExecutionContinuationErrorCode.RECONCILIATION_REQUIRED` (`contracts/execution_continuation.py:143`) | ERL | reconcile first | uncertain | operation identity, idempotency key, outcome | UNKNOWN_UNSAFE | blind retry; claiming an outcome |
| 06.11 | unavailable permitted capability | `ToolAbstentionReason.PERMITTED_TOOL_UNAVAILABLE` (`runtime/nexus/tools/tool_selection.py:75`) | tools | owner bounded | transient | abstention reason, permitted set | NON_RETRYABLE_PERMANENT | offering an unpermitted capability |
| 06.12 | exhausted budget | `RetryBudgetExhaustedError` (`contracts/retry_budget.py:22`), `BudgetExceededError` (`runtime/nexus/budget/budget_enforcer.py:13`), `AgentRunErrorCode.BUDGET_EXCEEDED`, `TerminalReason.BUDGET_EXCEEDED` (`contracts/agent_run_enums.py:46,57`) | execution budget | none | terminal | scope, limit, spent | BUDGET_EXHAUSTED | raising a limit; second ledger |
| 06.13 | stalled workflow | `RuntimeErrorCode.STALLED` (`contracts/runtime_error_code.py:23`), `ToolInvocationTerminalDisposition.STALLED` (`runtime/tools/tool_operation_recovery.py:41`), `GoalEvaluationReasonCode.PROGRESS_STALLED` (`contracts/autonomous_work/goal_evaluation.py:52`). No graph-level stall detector | execution | reconcile first | uncertain | last progress, open effects | UNKNOWN_UNSAFE | parallel work for the stalled step |
| 06.14 | provider throttling | `LLMProviderRateLimitError` (`llm_adapters/contracts/provider_error.py:106`), `ProviderRateLimit{Exceeded,WaitTimeout}Error` (`contracts/provider_rate_limit.py:34,38`), `ExternalOperationFailureKind.RATE_LIMITED` (`contracts/external_operations/failure.py:20`) | model adapters | owner bounded | transient | limit identity, retry-after | UNKNOWN | retry before retry-after; bypass |
| 06.15 | workload overload | `ExecutionCapacity{Exceeded,AdmissionTimeout}Error` (`contracts/execution_capacity_admission.py:34,38`), `RootChildWorkIngressRefusal.QUEUE_FULL` (`contracts/root_execution_child_work_ingress.py:16`) | capacity admission | owner bounded | transient | policy, refused request | UNKNOWN | bypassing admission |
| 06.16 | poisoned experience | none | adaptive learning | none | uncertain | record provenance | UNKNOWN_UNSAFE | learning from or promoting it |
| 06.17 | tenant isolation attempt | no common isolation-attempt signal; only boundary refusals: `GoalTenantMismatchError` (`contracts/accepted_goal.py:83`), `GoalAdmissionRefusal.TENANT_MISMATCH` (`runtime/execution/authority/goal_binding.py:29`), `RuntimeInspectionTenantBoundaryError` (`contracts/runtime_inspection/errors.py:48`), `GovernanceAuditReadTenantBoundaryError` (`contracts/governance_audit_read.py:18`), `EvidenceTenantRoutingMismatchError` (`runtime/events/persistence_contract.py:41`) | tenant authority | none | terminal | both tenant identities, boundary | AUTHORITY_DENIED | retry; returning foreign data |

Not mapped on purpose, so a safe stop: `LLMProvider{Authentication,Permission,InvalidRequest,QuotaExhausted,Unknown}Error` and every other unlisted value.

`resolve_obstacle` takes an enum member or an exception. `GoalAdmissionRefusedError` is not in the table; its caller passes `.reason`.

## Classifier defects

1. Confirmed and closed. A failure with `has_unknown_side_effect` and a timeout, `RUNTIME_ERROR`, `QUALITY_ERROR` or dependency signal came out as `RETRYABLE_TRANSIENT`. `classify_execution_failure` (`runtime/execution/retry/classification.py:53`) only records the flag. The eligibility policy (`runtime/execution/retry/policy.py:61`) refused it unless the request declared idempotency guaranteed, in which case it retried. The classifier now yields `UNKNOWN_UNSAFE`, which is not retried either way. Consequence: a caller with a guaranteed-idempotent operation no longer gets a retry from this classifier when it reports the effect as unknown.
2. Found and closed. `FailureClass.POLICY_ERROR` was checked after the resource, dependency and timeout flags, so a denial could come out as transient or dependency failure. It is now checked first, together with `policy_blocked`.

## Callers

- `ExecutionFailureClassifier.classify` / `default_execution_failure_classifier`: no production caller in `intergrax/`, `agents/` or `applications/`; only two tests under `tests/unit/runtime/architecture/`. So no production path passes `has_unknown_side_effect` or `policy_blocked` to it.
- Reported, not edited: `runtime/nexus/orchestration/graph_runner.py:292` bypasses the classifier with a constant `RETRYABLE_TRANSIENT` and passes no unknown-effect flag and no failure class.
- `contracts/enterprise_reliability/reliability_boundary.py:86` builds a classification itself and sets the flag to `not idempotency_guaranteed`.
- `runtime/execution/retry/policy.py` `project_resilience_failure_kind` has no unknown-effect input.

## Phase B

- Run `tests/unit/runtime/resilience/test_iis_w6_01_obstacle_classes.py` and the two EE-B1.1 architecture tests.
- Type check and TYP ratchet on the two changed source files.
- Regression selection for ERL, Self-Healing, tools, diagnostics and Execution.
- Independent review of the crosswalk and of the signals marked declared only or broad.
- Open for W6-02: fault injection per class; typed signals for 06.03, 06.16 and a common one for 06.17 need their owners.
