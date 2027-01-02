# © Artur Czarnecki. All rights reserved.

"""AHS-W6-05: verification failure rolls back inside the window; a restart needs no new authority."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionOperationState,
    PromotionStage,
    RollbackTrigger,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import SQLitePromotionOperationJournal
from intergrax.runtime.adaptive.agent_design_search.promotion_rollback_monitor import AdasActivationVerifier
from intergrax.runtime.adaptive.contracts import HarnessOutcomeSignal, OutcomeEvalMode
from intergrax.runtime.adaptive.signal_store import InMemorySignalStore
from intergrax.runtime.adaptive.verification_loop import VerificationLoop
from intergrax.runtime.adaptive.verification_models import VerificationContext
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _PRINCIPAL, _SCOPE, _activate, _world

pytestmark = pytest.mark.unit

_NAMED: dict[str, Any] = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}


class _FailingSecurity:
    def evaluate(self) -> bool:
        return False


class _PassingSecurity:
    def evaluate(self) -> bool:
        return True


def _verifier(world, signals=None, security: type = _FailingSecurity) -> AdasActivationVerifier:  # type: ignore[no-untyped-def]
    loop = VerificationLoop(
        signal_store=signals or InMemorySignalStore(),
        profile_store=world.versions,
        security_checker=security(),
    )
    return AdasActivationVerifier(world.bridge, loop, timedelta(hours=1))


def _record(  # type: ignore[no-untyped-def]
    signals,
    at: datetime,
    *,
    utility: float,
    count: int = 3,
    mode: OutcomeEvalMode = OutcomeEvalMode.ONLINE,
    workspace_id: str | None = "ws-a",
) -> None:
    for _ in range(count):
        signals.append(
            HarnessOutcomeSignal(
                run_id="run",
                tenant_id="tenant-a",
                workspace_id=workspace_id,
                application_id="adas",
                agent_id="agent",
                task_class="merge-lab",
                eval_mode=mode,
                utility=utility,
                timestamp=at,
            )
        )


async def _activated(tmp_path: Path | None = None):  # type: ignore[no-untyped-def]
    """An activation with a healthy shadow history and a healthy baseline before it."""
    world = await _world(tmp_path)
    activation = _activate(world)
    signals = InMemorySignalStore()
    before = activation.recorded_at - timedelta(minutes=5)
    _record(signals, before, utility=0.9, mode=OutcomeEvalMode.SHADOW)
    _record(signals, before, utility=0.6)
    return world, activation, signals


def _verify(world, activation, signals, **changes):  # type: ignore[no-untyped-def]
    return _verifier(world, signals, _PassingSecurity).verify(
        _PRINCIPAL,
        tenant_id="tenant-a",
        workspace_id="ws-a",
        activation_operation_id=activation.operation_id,
        context=VerificationContext(),
        **changes,
    )


def _unverified(world) -> list[str]:  # type: ignore[no-untyped-def]
    return [item.operation_id for item in world.bridge.journal.unverified_activations(**_SCOPE)]


def _after(activation) -> datetime:  # type: ignore[no-untyped-def]
    return activation.recorded_at + timedelta(seconds=1)


async def test_degraded_online_signals_after_activation_roll_back_despite_a_healthy_shadow_history() -> None:
    world, activation, signals = await _activated()
    _record(signals, _after(activation), utility=0.1)

    result = _verify(world, activation, signals)

    assert not result.passed and result.rolled_back
    assert world.active() == "baseline-v1"


async def test_healthy_signals_after_activation_pass_and_are_recorded() -> None:
    world, activation, signals = await _activated()
    _record(signals, _after(activation), utility=0.8)

    result = _verify(world, activation, signals)

    assert result.passed and not result.pending
    assert world.active() == activation.request.target_version_id
    assert _unverified(world) == []


@pytest.mark.parametrize(("later", "passes"), [(0.8, True), (0.1, False)])
async def test_too_few_signals_stay_pending_until_more_arrive(later: float, passes: bool) -> None:
    world, activation, signals = await _activated()
    _record(signals, _after(activation), utility=later, count=2)

    waiting = _verify(world, activation, signals)

    assert waiting.pending and not waiting.passed and not waiting.rolled_back
    assert world.active() == activation.request.target_version_id
    assert _unverified(world) == [activation.operation_id]

    _record(signals, _after(activation), utility=later, count=1)
    decided = _verify(world, activation, signals)

    assert not decided.pending and decided.passed is passes and decided.rolled_back is not passes
    assert _unverified(world) == []


async def test_the_window_ending_with_too_few_signals_is_reported_and_is_not_a_pass() -> None:
    world, activation, signals = await _activated()

    result = _verify(world, activation, signals, now=activation.recorded_at + timedelta(hours=2))

    assert not result.passed and not result.pending and not result.rolled_back
    assert result.window_expired and result.insufficient_evidence
    assert result.failure_reasons[0].startswith("Insufficient evidence")
    assert world.active() == activation.request.target_version_id
    world.rollback(activation)
    assert world.active() == "baseline-v1"


@pytest.mark.parametrize("workspace_id", ["ws-b", None])
async def test_signals_of_another_or_no_workspace_are_not_counted(workspace_id: str | None) -> None:
    world, activation, signals = await _activated()
    _record(signals, _after(activation), utility=0.1, workspace_id=workspace_id)

    result = _verify(world, activation, signals)

    assert result.pending and not result.rolled_back
    assert world.active() == activation.request.target_version_id


async def test_a_restart_while_pending_resumes_under_the_same_authority(tmp_path: Path) -> None:
    world, activation, signals = await _activated(tmp_path)
    assert _verify(world, activation, signals).pending
    world.bridge = replace(
        world.bridge, journal=SQLitePromotionOperationJournal(tmp_path / "journal.db"), approvals=None
    )
    assert _unverified(world) == [activation.operation_id]
    _record(signals, _after(activation), utility=0.1)

    result = _verify(world, activation, signals)

    assert result.rolled_back and world.active() == "baseline-v1"
    record = world.bridge.rollback_record(activation.operation_id, **_SCOPE)
    assert record is not None and record.approval_id == activation.approval_id


async def test_a_failure_inside_the_window_restores_the_previous_version() -> None:
    world = await _world()
    activation = _activate(world)
    result = _verifier(world).verify(
        _PRINCIPAL, activation_operation_id=activation.operation_id, context=VerificationContext(), **_NAMED
    )
    assert result.rolled_back
    assert world.active() == "baseline-v1"
    record = world.bridge.rollback_record(activation.operation_id, **_SCOPE)
    assert record is not None and record.rollback_trigger is not None
    assert record.approval_id == activation.approval_id


async def test_a_failure_after_the_window_is_reported_without_rollback() -> None:
    world = await _world()
    activation = _activate(world)
    result = _verifier(world).verify(
        _PRINCIPAL,
        activation_operation_id=activation.operation_id,
        context=VerificationContext(),
        now=datetime.now(UTC) + timedelta(hours=2),
        **_NAMED,
    )
    assert result.window_expired and not result.rolled_back
    assert world.active() == activation.request.target_version_id


async def test_a_restart_finishes_the_decided_rollback_without_new_authority(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    activation = _activate(world)

    def _die(**_: object) -> None:
        raise OSError("process died during the rollback effect")

    with pytest.MonkeyPatch.context() as crash:
        crash.setattr(world.bridge.mutation_store, "commit_workspace_rollback", _die)
        with pytest.raises(OSError):
            world.bridge.rollback(
                _PRINCIPAL,
                activation_operation_id=activation.operation_id,
                trigger=RollbackTrigger.UTILITY_BELOW_THRESHOLD,
                evidence_ref="verification:window-1",
                **_SCOPE,
            )
    world.bridge = replace(world.bridge, approvals=None)
    result = _verifier(world).verify(
        _PRINCIPAL, activation_operation_id=activation.operation_id, context=VerificationContext(), **_NAMED
    )
    assert result.rolled_back
    assert world.active() == "baseline-v1"
    record = world.bridge.rollback_record(activation.operation_id, **_SCOPE)
    assert record is not None and record.state is PromotionOperationState.COMMITTED
    assert record.rollback_trigger is RollbackTrigger.UTILITY_BELOW_THRESHOLD
    assert activation.request.stage is PromotionStage.PRODUCTION


async def test_activation_through_the_verifier_is_verified_at_once() -> None:
    world = await _world()
    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    request = world.request(PromotionStage.PRODUCTION)
    activation, result = _verifier(world).activate_and_verify(
        _PRINCIPAL,
        request,
        context=VerificationContext(),
        approval_reference=world.grant(request),
        prior_operations=dict(world.evidence.stages),
    )
    assert activation.operation_id == request.operation_id
    assert result.rolled_back
    assert world.active() == "baseline-v1"
