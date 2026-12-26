# © Artur Czarnecki. All rights reserved.

"""IIS-W6-02: recovery strategy selection over existing owners."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.recovery_contract_wiring import (
    HostRecoveryCompositionError,
    HostRecoverySettings,
    compose_host_recovery,
)
from intergrax.contracts.autonomous_work.obstacle_recovery import RecoveryStrategy
from intergrax.contracts.execution_retry import (
    ExecutionFailureKind,
    ExecutionRetryEligibilityRequest,
    ObstacleClass,
)
from intergrax.contracts.progress_verdict import NonProgressKind, ProgressAction, ProgressVerdict
from intergrax.contracts.resilience_policy import FailureClass
from intergrax.runtime.execution.reliability.default_failure_classifier import resolve_obstacle
from intergrax.runtime.execution.retry import service
from intergrax.runtime.execution.retry.service import classify_retry_failure, select_execution_recovery
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.retry.coordinator import RetryCoordinator

pytestmark = pytest.mark.unit


def _request(*, attempt: int = 1, **facts) -> ExecutionRetryEligibilityRequest:
    facts.setdefault("failure_class", FailureClass.RUNTIME_ERROR)
    return ExecutionRetryEligibilityRequest(
        classification=classify_retry_failure(reason="test", **facts),
        attempt_number=attempt,
        max_attempts=3,
    )


def _coordinator() -> RetryCoordinator:
    return RetryCoordinator(max_run_retries=2, retry_run_on=frozenset({RuntimeErrorCode.VALIDATION_ERROR}))


def test_permitted_recoverable_failure_is_retried() -> None:
    selection = select_execution_recovery(_request())

    assert selection.chosen is RecoveryStrategy.RETRY
    assert RecoveryStrategy.RETRY not in {strategy for strategy, _ in selection.refused}
    assert _coordinator().should_retry_run(attempt=0, error_code=RuntimeErrorCode.VALIDATION_ERROR)


@pytest.mark.parametrize("idempotent", [False, True])
def test_unknown_effect_reconciles_first(idempotent: bool) -> None:
    request = _request(has_unknown_side_effect=True)
    request = ExecutionRetryEligibilityRequest(
        classification=request.classification,
        attempt_number=1,
        max_attempts=3,
        side_effect_idempotency_guaranteed=idempotent,
    )

    selection = select_execution_recovery(request)

    assert selection.chosen is RecoveryStrategy.WAIT
    assert selection.obstacle is not None
    assert selection.obstacle.obstacle_class is ObstacleClass.UNCERTAIN_EXTERNAL_EFFECT


def test_denial_stays_denied_for_every_alternative() -> None:
    selection = select_execution_recovery(_request(policy_blocked=True))

    assert selection.classification.kind is ExecutionFailureKind.GOVERNANCE_DENIED
    assert selection.chosen is RecoveryStrategy.STOP
    assert all("denied" in reason for _, reason in selection.refused)


def test_identical_failure_is_not_retried() -> None:
    selection = _coordinator().select_run_recovery(
        attempt=1,
        error_code=RuntimeErrorCode.VALIDATION_ERROR,
        failure="node-a:bad",
        previous_failure="node-a:bad",
    )

    assert selection.chosen is RecoveryStrategy.REPLAN


def test_exhausted_budget_is_a_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "_exhausted_budget_dimensions", lambda: ("max_llm_calls",))

    selection = select_execution_recovery(_request())

    assert selection.chosen is RecoveryStrategy.STOP
    assert "exhausted_budget=max_llm_calls" in selection.evidence


@pytest.mark.parametrize("kind", list(NonProgressKind))
def test_stall_verdict_is_a_stall_obstacle_and_follows_its_action(kind: NonProgressKind) -> None:
    assert resolve_obstacle(kind).obstacle_class is ObstacleClass.STALLED_WORKFLOW
    for action, chosen in (
        (ProgressAction.ALTERNATIVE, RecoveryStrategy.REPLAN),
        (ProgressAction.STOP, RecoveryStrategy.STOP),
    ):
        verdict = ProgressVerdict(action=action, planning=None, kind=kind, reason="non_progress")
        assert select_execution_recovery(_request(), progress=verdict).chosen is chosen


def test_unconfigured_recovery_composes_nothing() -> None:
    assert compose_host_recovery(None, tenant_id="t") is None
    assert compose_host_recovery(HostRecoverySettings(), tenant_id="t") is None


@pytest.mark.parametrize(
    "settings",
    [HostRecoverySettings(admission_policies={}), HostRecoverySettings(recovery_plugin_id="p")],
)
def test_configured_but_unusable_recovery_is_refused(settings: HostRecoverySettings) -> None:
    with pytest.raises(HostRecoveryCompositionError):
        compose_host_recovery(settings, tenant_id="t")
