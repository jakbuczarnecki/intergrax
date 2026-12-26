# © Artur Czarnecki. All rights reserved.

"""AHS-W6-05: verification failure rolls back inside the window; a restart needs no new authority."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionOperationState,
    PromotionStage,
    RollbackTrigger,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_rollback_monitor import AdasActivationVerifier
from intergrax.runtime.adaptive.signal_store import InMemorySignalStore
from intergrax.runtime.adaptive.verification_loop import VerificationLoop
from intergrax.runtime.adaptive.verification_models import VerificationContext
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _PRINCIPAL, _SCOPE, _activate, _world

pytestmark = pytest.mark.unit


class _FailingSecurity:
    def evaluate(self) -> bool:
        return False


def _verifier(world) -> AdasActivationVerifier:  # type: ignore[no-untyped-def]
    loop = VerificationLoop(
        signal_store=InMemorySignalStore(),
        profile_store=world.versions,
        security_checker=_FailingSecurity(),
    )
    return AdasActivationVerifier(world.bridge, loop, timedelta(hours=1))


async def test_a_failure_inside_the_window_restores_the_previous_version() -> None:
    world = await _world()
    activation = _activate(world)
    result = _verifier(world).verify(
        _PRINCIPAL, activation_operation_id=activation.operation_id, context=VerificationContext(), **_SCOPE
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
        **_SCOPE,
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
        _PRINCIPAL, activation_operation_id=activation.operation_id, context=VerificationContext(), **_SCOPE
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
