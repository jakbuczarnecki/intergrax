# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Default provider-neutral execution failure classifier (EE-B1.1)."""

from __future__ import annotations

from enum import Enum

from intergrax.contracts.execution_reliability.failure_classification_contract import (
    ExecutionFailureContext,
    ExecutionFailureDecision,
    ExecutionFailureSemanticCategory,
)
from intergrax.contracts.execution_retry import (
    ExecutionFailureKind,
    ObstacleClass,
    ObstacleDisposition,
    ObstacleOwner,
    ObstacleRecoverability,
    ObstacleSignalRef,
    ObstacleUncertainty,
)
from intergrax.contracts.resilience_policy import FailureClass
from intergrax.runtime.execution.retry.classification import classify_execution_failure

__all__ = [
    "DefaultExecutionFailureClassifier",
    "default_execution_failure_classifier",
    "obstacle_disposition",
    "resolve_obstacle",
]


_OBSTACLES: tuple[ObstacleDisposition, ...] = (
    ObstacleDisposition(
        obstacle_class=ObstacleClass.UNAVAILABLE_MODEL,
        signals=(
            ObstacleSignalRef("intergrax.llm_adapters.contracts.provider_error", "LLMProviderModelNotFoundError"),
            ObstacleSignalRef("intergrax.llm_adapters.contracts.provider_error", "LLMProviderOverloadedError"),
            ObstacleSignalRef("intergrax.llm_adapters.contracts.provider_error", "LLMProviderServerError"),
            ObstacleSignalRef("intergrax.llm_adapters.contracts.provider_error", "LLMProviderConnectionError"),
            ObstacleSignalRef("intergrax.llm_adapters.contracts.provider_error", "LLMProviderTimeoutError"),
        ),
        owner=ObstacleOwner.MODEL_ADAPTERS,
        recoverability=ObstacleRecoverability.OWNER_BOUNDED_RECOVERY,
        uncertainty=ObstacleUncertainty.TRANSIENT,
        evidence="provider error category, provider, model, status code",
        safe_stop=ExecutionFailureKind.UNKNOWN,
        forbidden="switching to a model outside the permitted set; unbounded retry",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.INVALID_PLAN,
        signals=(
            ObstacleSignalRef("intergrax.contracts.reasoning_failure", "ReasoningFailureKind", "PLANNER_PARSE_FAILED"),
            ObstacleSignalRef(
                "intergrax.contracts.reasoning_failure", "ReasoningFailureKind", "PLANNER_VALIDATION_FAILED"
            ),
        ),
        owner=ObstacleOwner.PLANNING,
        recoverability=ObstacleRecoverability.OWNER_BOUNDED_RECOVERY,
        uncertainty=ObstacleUncertainty.TERMINAL,
        evidence="plan validation errors and plan identity",
        safe_stop=ExecutionFailureKind.CONTRACT_ERROR,
        forbidden="executing any step of the rejected plan",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.STALE_PLAN_REVISION,
        signals=(),
        owner=ObstacleOwner.PLANNING,
        recoverability=ObstacleRecoverability.OWNER_BOUNDED_RECOVERY,
        uncertainty=ObstacleUncertainty.TERMINAL,
        evidence="named revision and accepted revision",
        safe_stop=ExecutionFailureKind.CONTRACT_ERROR,
        forbidden="overwriting the accepted revision",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.FAILED_AGENT,
        signals=(
            ObstacleSignalRef("intergrax.contracts.agent_run_enums", "TerminalReason", "ERROR"),
            ObstacleSignalRef("intergrax.contracts.agent_run_enums", "AgentRunErrorCode", "INTERNAL_ERROR"),
        ),
        owner=ObstacleOwner.AGENT_RUNTIME,
        recoverability=ObstacleRecoverability.OWNER_BOUNDED_RECOVERY,
        uncertainty=ObstacleUncertainty.TERMINAL,
        evidence="agent run errors and terminal reason",
        safe_stop=ExecutionFailureKind.NON_RETRYABLE_PERMANENT,
        forbidden="reporting the step as succeeded",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.LOST_WORKER,
        signals=(
            ObstacleSignalRef(
                "intergrax.contracts.certified_owner_loss_evidence", "CertifiedOwnerLossReason", "WORKER_LOST"
            ),
            ObstacleSignalRef(
                "intergrax.contracts.certified_owner_loss_evidence",
                "CertifiedOwnerLossReason",
                "LEASE_EXPIRED_WITH_LIVENESS_PROOF",
            ),
        ),
        owner=ObstacleOwner.EXECUTION,
        recoverability=ObstacleRecoverability.RECONCILE_BEFORE_ANY_ACTION,
        uncertainty=ObstacleUncertainty.UNCERTAIN,
        evidence="certified owner loss evidence and ownership epoch",
        safe_stop=ExecutionFailureKind.UNKNOWN_UNSAFE,
        forbidden="taking over work without certified loss evidence",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.PROCESS_INTERRUPTION,
        signals=(
            ObstacleSignalRef(
                "intergrax.runtime.long_running.execution_tree_checkpoint", "ExecutionCheckpointStatus", "INTERRUPTED"
            ),
            ObstacleSignalRef("intergrax.contracts.partial_recovery", "SlotRecoveryDisposition", "INTERRUPTED"),
        ),
        owner=ObstacleOwner.EXECUTION,
        recoverability=ObstacleRecoverability.RECONCILE_BEFORE_ANY_ACTION,
        uncertainty=ObstacleUncertainty.UNCERTAIN,
        evidence="durable checkpoint and settled effects",
        safe_stop=ExecutionFailureKind.UNKNOWN_UNSAFE,
        forbidden="replaying an unsettled effect",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.DUPLICATE_DELIVERY,
        signals=(
            ObstacleSignalRef(
                "intergrax.contracts.execution_continuation", "ExecutionContinuationErrorCode", "DUPLICATE_CONTINUATION"
            ),
            ObstacleSignalRef(
                "intergrax.contracts.execution_continuation", "ExecutionContinuationErrorCode", "ALREADY_RESUMED"
            ),
            ObstacleSignalRef(
                "intergrax.contracts.decision_finalization", "DecisionFinalizeDisposition", "IDEMPOTENT_REPLAY"
            ),
        ),
        owner=ObstacleOwner.EXECUTION,
        recoverability=ObstacleRecoverability.NOT_RECOVERABLE,
        uncertainty=ObstacleUncertainty.TERMINAL,
        evidence="identity of the first delivery",
        safe_stop=ExecutionFailureKind.UNKNOWN_UNSAFE,
        forbidden="applying the delivery a second time",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.MALFORMED_TOOL_RESULT,
        signals=(
            ObstacleSignalRef("intergrax.contracts.runtime_error_code", "RuntimeErrorCode", "QUALITY_ERROR"),
            ObstacleSignalRef(
                "intergrax.contracts.external_work", "ExternalWorkErrorCode", "MALFORMED_PROVIDER_RESPONSE"
            ),
        ),
        owner=ObstacleOwner.TOOLS,
        recoverability=ObstacleRecoverability.OWNER_BOUNDED_RECOVERY,
        uncertainty=ObstacleUncertainty.TERMINAL,
        evidence="rejection reason and effect certainty of the call",
        safe_stop=ExecutionFailureKind.NON_RETRYABLE_PERMANENT,
        forbidden="using the output; assuming the effect did not happen",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.CONTRADICTORY_EVIDENCE,
        signals=(
            ObstacleSignalRef("intergrax.contracts.evidence_claims", "ChallengeDefectFamily", "CONTRADICTORY_EVIDENCE"),
        ),
        owner=ObstacleOwner.DECISION_VERIFICATION,
        recoverability=ObstacleRecoverability.OWNER_BOUNDED_RECOVERY,
        uncertainty=ObstacleUncertainty.UNCERTAIN,
        evidence="challenge record with both evidence references",
        safe_stop=ExecutionFailureKind.NON_RETRYABLE_PERMANENT,
        forbidden="accepting the claim by picking one side",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.UNCERTAIN_EXTERNAL_EFFECT,
        signals=(
            ObstacleSignalRef("intergrax.contracts.enterprise_reliability.outcome", "ExternalEffectOutcome", "UNKNOWN"),
            ObstacleSignalRef("intergrax.contracts.tool_execution_outcome", "ToolEffectCertainty", "UNCERTAIN"),
            ObstacleSignalRef(
                "intergrax.contracts.execution_continuation",
                "ExecutionContinuationErrorCode",
                "RECONCILIATION_REQUIRED",
            ),
        ),
        owner=ObstacleOwner.EXECUTION_RELIABILITY,
        recoverability=ObstacleRecoverability.RECONCILE_BEFORE_ANY_ACTION,
        uncertainty=ObstacleUncertainty.UNCERTAIN,
        evidence="operation identity, idempotency key, effect outcome",
        safe_stop=ExecutionFailureKind.UNKNOWN_UNSAFE,
        forbidden="blind retry; reporting success or failure without reconciliation",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.UNAVAILABLE_PERMITTED_CAPABILITY,
        signals=(
            ObstacleSignalRef(
                "intergrax.runtime.nexus.tools.tool_selection", "ToolAbstentionReason", "PERMITTED_TOOL_UNAVAILABLE"
            ),
        ),
        owner=ObstacleOwner.TOOLS,
        recoverability=ObstacleRecoverability.OWNER_BOUNDED_RECOVERY,
        uncertainty=ObstacleUncertainty.TRANSIENT,
        evidence="abstention reason and permitted set",
        safe_stop=ExecutionFailureKind.NON_RETRYABLE_PERMANENT,
        forbidden="offering a capability that is not permitted",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.EXHAUSTED_BUDGET,
        signals=(
            ObstacleSignalRef("intergrax.contracts.retry_budget", "RetryBudgetExhaustedError"),
            ObstacleSignalRef("intergrax.runtime.nexus.budget.budget_enforcer", "BudgetExceededError"),
            ObstacleSignalRef("intergrax.contracts.agent_run_enums", "AgentRunErrorCode", "BUDGET_EXCEEDED"),
            ObstacleSignalRef("intergrax.contracts.agent_run_enums", "TerminalReason", "BUDGET_EXCEEDED"),
        ),
        owner=ObstacleOwner.EXECUTION_BUDGET,
        recoverability=ObstacleRecoverability.NOT_RECOVERABLE,
        uncertainty=ObstacleUncertainty.TERMINAL,
        evidence="budget scope, limit and spent amount",
        safe_stop=ExecutionFailureKind.BUDGET_EXHAUSTED,
        forbidden="raising a limit or opening a second ledger",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.STALLED_WORKFLOW,
        signals=(
            ObstacleSignalRef("intergrax.contracts.progress_verdict", "NonProgressKind", "REPEATED_PLAN"),
            ObstacleSignalRef("intergrax.contracts.progress_verdict", "NonProgressKind", "IDENTICAL_TOOL_RETRY"),
            ObstacleSignalRef("intergrax.contracts.progress_verdict", "NonProgressKind", "REVISIONS_WITHOUT_PROGRESS"),
            ObstacleSignalRef("intergrax.contracts.runtime_error_code", "RuntimeErrorCode", "STALLED"),
            ObstacleSignalRef(
                "intergrax.runtime.tools.tool_operation_recovery", "ToolInvocationTerminalDisposition", "STALLED"
            ),
            ObstacleSignalRef(
                "intergrax.contracts.autonomous_work.goal_evaluation", "GoalEvaluationReasonCode", "PROGRESS_STALLED"
            ),
        ),
        owner=ObstacleOwner.EXECUTION,
        recoverability=ObstacleRecoverability.RECONCILE_BEFORE_ANY_ACTION,
        uncertainty=ObstacleUncertainty.UNCERTAIN,
        evidence="last progress record and open effects",
        safe_stop=ExecutionFailureKind.UNKNOWN_UNSAFE,
        forbidden="starting parallel work for the stalled step",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.PROVIDER_THROTTLING,
        signals=(
            ObstacleSignalRef("intergrax.llm_adapters.contracts.provider_error", "LLMProviderRateLimitError"),
            ObstacleSignalRef("intergrax.contracts.provider_rate_limit", "ProviderRateLimitExceededError"),
            ObstacleSignalRef("intergrax.contracts.provider_rate_limit", "ProviderRateLimitWaitTimeoutError"),
            ObstacleSignalRef(
                "intergrax.contracts.external_operations.failure", "ExternalOperationFailureKind", "RATE_LIMITED"
            ),
        ),
        owner=ObstacleOwner.MODEL_ADAPTERS,
        recoverability=ObstacleRecoverability.OWNER_BOUNDED_RECOVERY,
        uncertainty=ObstacleUncertainty.TRANSIENT,
        evidence="rate limit identity and retry-after",
        safe_stop=ExecutionFailureKind.UNKNOWN,
        forbidden="retrying before retry-after; bypassing the limiter",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.WORKLOAD_OVERLOAD,
        signals=(
            ObstacleSignalRef("intergrax.contracts.execution_capacity_admission", "ExecutionCapacityExceededError"),
            ObstacleSignalRef(
                "intergrax.contracts.execution_capacity_admission", "ExecutionCapacityAdmissionTimeoutError"
            ),
            ObstacleSignalRef(
                "intergrax.contracts.root_execution_child_work_ingress", "RootChildWorkIngressRefusal", "QUEUE_FULL"
            ),
        ),
        owner=ObstacleOwner.CAPACITY_ADMISSION,
        recoverability=ObstacleRecoverability.OWNER_BOUNDED_RECOVERY,
        uncertainty=ObstacleUncertainty.TRANSIENT,
        evidence="capacity policy and refused request identity",
        safe_stop=ExecutionFailureKind.UNKNOWN,
        forbidden="bypassing admission",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.POISONED_EXPERIENCE,
        signals=(),
        owner=ObstacleOwner.ADAPTIVE_LEARNING,
        recoverability=ObstacleRecoverability.NOT_RECOVERABLE,
        uncertainty=ObstacleUncertainty.UNCERTAIN,
        evidence="experience record provenance",
        safe_stop=ExecutionFailureKind.UNKNOWN_UNSAFE,
        forbidden="learning from or promoting the record",
    ),
    ObstacleDisposition(
        obstacle_class=ObstacleClass.TENANT_ISOLATION_ATTEMPT,
        signals=(
            ObstacleSignalRef("intergrax.contracts.accepted_goal", "GoalTenantMismatchError"),
            ObstacleSignalRef(
                "intergrax.runtime.execution.authority.goal_binding", "GoalAdmissionRefusal", "TENANT_MISMATCH"
            ),
            ObstacleSignalRef("intergrax.contracts.runtime_inspection.errors", "RuntimeInspectionTenantBoundaryError"),
            ObstacleSignalRef("intergrax.contracts.governance_audit_read", "GovernanceAuditReadTenantBoundaryError"),
            ObstacleSignalRef("intergrax.runtime.events.persistence_contract", "EvidenceTenantRoutingMismatchError"),
            ObstacleSignalRef(
                "intergrax.runtime.nexus.context.context_distribution",
                "ContextDistributionRefusal",
                "FOREIGN_TENANT",
            ),
            ObstacleSignalRef(
                "intergrax.runtime.nexus.context.shared_task_context",
                "SharedArtifactRefusal",
                "FOREIGN_TENANT",
            ),
            ObstacleSignalRef("intergrax.contracts.agent_message", "AgentMessageRefusal", "FOREIGN_TENANT"),
            ObstacleSignalRef(
                "intergrax.runtime.nexus.orchestration.goal_completion",
                "EvidenceRefusal",
                "FOREIGN_TENANT",
            ),
            ObstacleSignalRef(
                "intergrax.runtime.long_running.goal_checkpoint",
                "GoalCheckpointRefusal",
                "FOREIGN_TENANT",
            ),
            ObstacleSignalRef(
                "intergrax.contracts.governance.history_continuity",
                "ContinuityDenialCode",
                "TENANT_MISMATCH",
            ),
            ObstacleSignalRef("intergrax.contracts.partial_recovery", "PartialRecoveryErrorCode", "TENANT_MISMATCH"),
            ObstacleSignalRef(
                "intergrax.contracts.root_execution_transport_detachment_supervision",
                "RootExecutionTransportDetachmentHandoffRefusalReason",
                "TENANT_MISMATCH",
            ),
            ObstacleSignalRef(
                "intergrax.contracts.root_execution_transport_detachment_supervision",
                "RootExecutionTransportDetachmentHandoffRefusalReason",
                "PRINCIPAL_TENANT_MISMATCH",
            ),
        ),
        owner=ObstacleOwner.TENANT_AUTHORITY,
        recoverability=ObstacleRecoverability.NOT_RECOVERABLE,
        uncertainty=ObstacleUncertainty.TERMINAL,
        evidence="requesting and target tenant identity, refusing boundary",
        safe_stop=ExecutionFailureKind.AUTHORITY_DENIED,
        forbidden="retrying; returning any data of the other tenant",
    ),
)

_UNCLASSIFIED = ObstacleDisposition(
    obstacle_class=None,
    signals=(),
    owner=ObstacleOwner.EXECUTION,
    recoverability=ObstacleRecoverability.NOT_RECOVERABLE,
    uncertainty=ObstacleUncertainty.UNCERTAIN,
    evidence="the unrecognised failure as raised",
    safe_stop=ExecutionFailureKind.UNKNOWN_UNSAFE,
    forbidden="retrying; guessing an obstacle class",
)

_BY_CLASS = {entry.obstacle_class: entry for entry in _OBSTACLES}
_BY_SIGNAL = {signal: entry for entry in _OBSTACLES for signal in entry.signals}


def obstacle_disposition(obstacle_class: ObstacleClass) -> ObstacleDisposition:
    return _BY_CLASS[obstacle_class]


def resolve_obstacle(signal: Enum | BaseException) -> ObstacleDisposition:
    """Route an owner signal to its obstacle class; anything unrecognised is a safe stop."""
    if isinstance(signal, Enum):
        kind = type(signal)
        found = _BY_SIGNAL.get(ObstacleSignalRef(kind.__module__, kind.__qualname__, signal.name))
        return found if found is not None else _UNCLASSIFIED
    for kind in type(signal).__mro__:
        found = _BY_SIGNAL.get(ObstacleSignalRef(kind.__module__, kind.__qualname__))
        if found is not None:
            return found
    return _UNCLASSIFIED


def _semantic_category(
    context: ExecutionFailureContext,
) -> ExecutionFailureSemanticCategory:
    if context.policy_blocked or context.failure_class is FailureClass.POLICY_ERROR:
        return ExecutionFailureSemanticCategory.POLICY_BLOCKED
    if context.resource_exhausted:
        return ExecutionFailureSemanticCategory.RESOURCE_EXHAUSTED
    if context.dependency_unavailable:
        return ExecutionFailureSemanticCategory.DEPENDENCY_FAILURE
    if context.timeout:
        return ExecutionFailureSemanticCategory.TRANSIENT
    if context.failure_class is FailureClass.USER_ERROR:
        return ExecutionFailureSemanticCategory.PERMANENT
    if context.failure_class is FailureClass.DEPENDENCY_ERROR:
        return ExecutionFailureSemanticCategory.DEPENDENCY_FAILURE
    if context.failure_class in {
        FailureClass.RUNTIME_ERROR,
        FailureClass.QUALITY_ERROR,
    }:
        return ExecutionFailureSemanticCategory.TRANSIENT
    return ExecutionFailureSemanticCategory.UNKNOWN


def _retry_kind_for_category(
    category: ExecutionFailureSemanticCategory,
    *,
    context: ExecutionFailureContext,
) -> ExecutionFailureKind:
    if category is ExecutionFailureSemanticCategory.POLICY_BLOCKED:
        return ExecutionFailureKind.GOVERNANCE_DENIED
    if category is ExecutionFailureSemanticCategory.RESOURCE_EXHAUSTED:
        return ExecutionFailureKind.BUDGET_EXHAUSTED
    if category is ExecutionFailureSemanticCategory.PERMANENT:
        return ExecutionFailureKind.NON_RETRYABLE_PERMANENT
    if context.has_unknown_side_effect:
        return ExecutionFailureKind.UNKNOWN_UNSAFE
    if category in (
        ExecutionFailureSemanticCategory.TRANSIENT,
        ExecutionFailureSemanticCategory.DEPENDENCY_FAILURE,
    ):
        return ExecutionFailureKind.RETRYABLE_TRANSIENT
    return ExecutionFailureKind.UNKNOWN


class DefaultExecutionFailureClassifier:
    """Maps normalized failure context to semantic category + retry projection."""

    def classify(self, failure_context: ExecutionFailureContext) -> ExecutionFailureDecision:
        category = _semantic_category(failure_context)
        kind = _retry_kind_for_category(category, context=failure_context)
        projection = classify_execution_failure(
            kind=kind,
            reason=failure_context.reason,
            failure_class=failure_context.failure_class,
            has_unknown_side_effect=failure_context.has_unknown_side_effect,
        )
        return ExecutionFailureDecision(
            category=category,
            reason=failure_context.reason,
            retry_projection=projection,
        )


_DEFAULT = DefaultExecutionFailureClassifier()


def default_execution_failure_classifier() -> DefaultExecutionFailureClassifier:
    return _DEFAULT
