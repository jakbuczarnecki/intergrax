# © Artur Czarnecki. All rights reserved.

"""IIS-W6-01 — the II-OPR-06 obstacle mapping routes owner signals and never yields an unsafe retry."""

from __future__ import annotations

import importlib
from enum import Enum

import pytest
from intergrax.contracts.accepted_goal import GoalTenantMismatchError
from intergrax.contracts.agent_run_enums import TerminalReason
from intergrax.contracts.certified_owner_loss_evidence import CertifiedOwnerLossReason
from intergrax.contracts.enterprise_reliability.outcome import ExternalEffectOutcome
from intergrax.contracts.evidence_claims import ChallengeDefectFamily
from intergrax.contracts.execution_capacity_admission import ExecutionCapacityExceededError
from intergrax.contracts.execution_continuation import ExecutionContinuationErrorCode
from intergrax.contracts.execution_reliability.failure_classification_contract import (
    ExecutionFailureContext,
    ExecutionFailureSemanticCategory,
)
from intergrax.contracts.execution_retry import (
    ExecutionFailureKind,
    ExecutionRetryAction,
    ExecutionRetryEligibilityRequest,
    ObstacleClass,
    ObstacleDisposition,
    ObstacleSignalRef,
    ObstacleUncertainty,
)
from intergrax.contracts.partial_recovery import SlotRecoveryDisposition
from intergrax.contracts.reasoning_failure import ReasoningFailureKind
from intergrax.contracts.resilience_policy import FailureClass
from intergrax.contracts.retry_budget import RetryBudgetExhaustedError
from intergrax.contracts.runtime_error_code import RuntimeErrorCode
from intergrax.llm_adapters.contracts.provider_error import (
    LLMProviderModelNotFoundError,
    LLMProviderRateLimitError,
)
from intergrax.runtime.execution.reliability.default_failure_classifier import (
    default_execution_failure_classifier,
    obstacle_disposition,
    resolve_obstacle,
)
from intergrax.runtime.execution.retry.policy import evaluate_execution_retry_eligibility
from intergrax.runtime.nexus.tools.tool_selection import ToolAbstentionReason

pytestmark = pytest.mark.unit

_RETRYABLE = (ExecutionFailureKind.RETRYABLE_TRANSIENT, ExecutionFailureKind.RETRYABLE_TIMEOUT)


def _provider_error(kind: type[LLMProviderModelNotFoundError] | type[LLMProviderRateLimitError]) -> BaseException:
    return kind(provider="fixture", model="fixture-model")


_POSITIVE: tuple[tuple[ObstacleClass, Enum | BaseException], ...] = (
    (ObstacleClass.UNAVAILABLE_MODEL, _provider_error(LLMProviderModelNotFoundError)),
    (ObstacleClass.INVALID_PLAN, ReasoningFailureKind.PLANNER_VALIDATION_FAILED),
    (ObstacleClass.FAILED_AGENT, TerminalReason.ERROR),
    (ObstacleClass.LOST_WORKER, CertifiedOwnerLossReason.WORKER_LOST),
    (ObstacleClass.PROCESS_INTERRUPTION, SlotRecoveryDisposition.INTERRUPTED),
    (ObstacleClass.DUPLICATE_DELIVERY, ExecutionContinuationErrorCode.DUPLICATE_CONTINUATION),
    (ObstacleClass.MALFORMED_TOOL_RESULT, RuntimeErrorCode.QUALITY_ERROR),
    (ObstacleClass.CONTRADICTORY_EVIDENCE, ChallengeDefectFamily.CONTRADICTORY_EVIDENCE),
    (ObstacleClass.UNCERTAIN_EXTERNAL_EFFECT, ExternalEffectOutcome.UNKNOWN),
    (ObstacleClass.UNAVAILABLE_PERMITTED_CAPABILITY, ToolAbstentionReason.PERMITTED_TOOL_UNAVAILABLE),
    (ObstacleClass.EXHAUSTED_BUDGET, RetryBudgetExhaustedError()),
    (ObstacleClass.STALLED_WORKFLOW, RuntimeErrorCode.STALLED),
    (ObstacleClass.PROVIDER_THROTTLING, _provider_error(LLMProviderRateLimitError)),
    (ObstacleClass.WORKLOAD_OVERLOAD, ExecutionCapacityExceededError()),
    (ObstacleClass.TENANT_ISOLATION_ATTEMPT, GoalTenantMismatchError()),
)

# No typed owner signal exists for these classes; they are reachable only by class.
_WITHOUT_SIGNAL = (ObstacleClass.STALE_PLAN_REVISION, ObstacleClass.POISONED_EXPERIENCE)


@pytest.mark.parametrize(("obstacle_class", "signal"), _POSITIVE)
def test_owner_signal_routes_to_its_class(obstacle_class: ObstacleClass, signal: Enum | BaseException) -> None:
    disposition = resolve_obstacle(signal)

    assert disposition.obstacle_class is obstacle_class
    assert disposition.safe_stop not in _RETRYABLE


@pytest.mark.parametrize("obstacle_class", _WITHOUT_SIGNAL)
def test_class_without_owner_signal_is_a_safe_stop(obstacle_class: ObstacleClass) -> None:
    disposition = obstacle_disposition(obstacle_class)

    assert disposition.signals == ()
    assert disposition.safe_stop not in _RETRYABLE


def test_every_class_has_one_disposition_and_a_fixture() -> None:
    assert len(ObstacleClass) == 17
    assert {obstacle_disposition(item).obstacle_class for item in ObstacleClass} == set(ObstacleClass)
    assert {item for item, _ in _POSITIVE} | set(_WITHOUT_SIGNAL) == set(ObstacleClass)


def test_every_declared_signal_exists_and_belongs_to_one_class() -> None:
    signals = [signal for item in ObstacleClass for signal in obstacle_disposition(item).signals]

    assert len(signals) == len(set(signals))
    for signal in signals:
        owner_type = vars(importlib.import_module(signal.module))[signal.type_name]
        if signal.member is not None:
            assert signal.member in owner_type.__members__


@pytest.mark.parametrize("signal", [RuntimeError("unknown"), RuntimeErrorCode.INTERNAL_ERROR])
def test_unrecognised_signal_is_a_safe_stop(signal: Enum | BaseException) -> None:
    disposition = resolve_obstacle(signal)

    assert disposition.obstacle_class is None
    assert disposition.uncertainty is ObstacleUncertainty.UNCERTAIN
    assert disposition.safe_stop is ExecutionFailureKind.UNKNOWN_UNSAFE


def test_disposition_refuses_a_retryable_safe_stop() -> None:
    template = obstacle_disposition(ObstacleClass.UNAVAILABLE_MODEL)

    with pytest.raises(ValueError):
        ObstacleDisposition(
            obstacle_class=template.obstacle_class,
            signals=(ObstacleSignalRef("fixture", "Fixture"),),
            owner=template.owner,
            recoverability=template.recoverability,
            uncertainty=template.uncertainty,
            evidence=template.evidence,
            safe_stop=ExecutionFailureKind.RETRYABLE_TRANSIENT,
            forbidden=template.forbidden,
        )


_CONTEXTS = (
    ExecutionFailureContext(),
    ExecutionFailureContext(timeout=True),
    ExecutionFailureContext(dependency_unavailable=True),
    ExecutionFailureContext(resource_exhausted=True),
    *(ExecutionFailureContext(failure_class=item) for item in FailureClass),
)


@pytest.mark.parametrize("context", _CONTEXTS)
def test_unknown_effect_is_never_a_safe_retry(context: ExecutionFailureContext) -> None:
    decision = default_execution_failure_classifier().classify(
        context.model_copy(update={"has_unknown_side_effect": True}),
    )
    projection = decision.retry_projection

    assert projection is not None
    assert projection.has_unknown_side_effect
    assert projection.kind not in _RETRYABLE
    for guaranteed in (False, True):
        result = evaluate_execution_retry_eligibility(
            ExecutionRetryEligibilityRequest(
                classification=projection,
                attempt_number=1,
                max_attempts=3,
                side_effect_idempotency_guaranteed=guaranteed,
            ),
        )
        assert result.action is not ExecutionRetryAction.RETRY


@pytest.mark.parametrize(
    "context",
    [
        ExecutionFailureContext(
            failure_class=FailureClass.POLICY_ERROR,
            timeout=True,
            dependency_unavailable=True,
            resource_exhausted=True,
        ),
        ExecutionFailureContext(failure_class=FailureClass.POLICY_ERROR, timeout=True),
        ExecutionFailureContext(failure_class=FailureClass.POLICY_ERROR, dependency_unavailable=True),
        ExecutionFailureContext(policy_blocked=True, timeout=True, dependency_unavailable=True),
    ],
)
def test_policy_denial_is_never_transient(context: ExecutionFailureContext) -> None:
    decision = default_execution_failure_classifier().classify(context)

    assert decision.category is ExecutionFailureSemanticCategory.POLICY_BLOCKED
    assert decision.retry_projection is not None
    assert decision.retry_projection.kind is ExecutionFailureKind.GOVERNANCE_DENIED
