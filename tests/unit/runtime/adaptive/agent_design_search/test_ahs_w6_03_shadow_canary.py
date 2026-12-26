# © Artur Czarnecki. All rights reserved.

"""AHS-W6-03: shadow has no effects, canary serves listed tenants only, abort restores, one event each."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from intergrax.runtime.adaptive.agent_design_search.events import AgentDesignEventType
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionConflictError,
    PromotionStage,
    RollbackTrigger,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_rollback_monitor import (
    ActivationHealthSignal,
    AdasRollbackMonitor,
    RollbackThresholds,
)
from intergrax.runtime.adaptive.contracts import ProfileVersionStatus
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _PRINCIPAL, _SCOPE, _world

pytestmark = pytest.mark.unit


@dataclass
class _Breach:
    def signal_for(self, **scope: str) -> ActivationHealthSignal:
        return ActivationHealthSignal(**scope, evidence_ref="guardrail-1", policy_violation=True)


async def test_shadow_leaves_the_active_version_and_the_pointer_alone() -> None:
    world = await _world()
    world.promote(PromotionStage.SHADOW)
    assert world.active() == "baseline-v1"


async def test_an_unlisted_tenant_never_gets_the_candidate() -> None:
    world = await _world()
    world.promote(PromotionStage.SHADOW)
    request = world.bridge.prepare(
        stage=PromotionStage.CANARY,
        candidate_id=world.candidate_id,
        requested_by="operator-a",
        canary_traffic_percent=50.0,
        canary_tenant_allowlist=("tenant-b",),
        change_ticket_ref="CHG-1",
        **_SCOPE,
    )
    canary = world.bridge.promote(
        _PRINCIPAL,
        request,
        approval_reference=world.grant(request),
        prior_operations=dict(world.evidence.stages),
    )
    routed = {
        world.bridge.route_canary(canary_operation_id=canary.operation_id, routing_key=str(key), **_SCOPE)
        for key in range(100)
    }
    assert routed == {"baseline-v1"}


async def test_a_canary_without_an_allowlist_is_refused() -> None:
    world = await _world()
    with pytest.raises(PromotionConflictError, match="allow-list"):
        world.bridge.prepare(
            stage=PromotionStage.CANARY,
            candidate_id=world.candidate_id,
            requested_by="operator-a",
            canary_traffic_percent=50.0,
            **_SCOPE,
        )


async def test_guardrail_abort_restores_the_previous_version_and_emits_one_event_per_transition() -> None:
    world = await _world()
    world.promote(PromotionStage.SHADOW)
    canary = world.promote(PromotionStage.CANARY)
    monitor = AdasRollbackMonitor(
        world.bridge, _Breach(), RollbackThresholds(min_utility=0.5, max_regression_rate=0.1, max_cost=1.0)
    )
    aborted = monitor.check(_PRINCIPAL, activation_operation_id=canary.operation_id, **_SCOPE)
    assert aborted is not None and aborted.rollback_trigger is RollbackTrigger.POLICY_VIOLATION
    assert monitor.check(_PRINCIPAL, activation_operation_id=canary.operation_id, **_SCOPE) == aborted
    record = world.versions.get(canary.request.target_version_id)
    assert record is not None and record.status is ProfileVersionStatus.DRAFT
    for key in range(50):
        routed = world.bridge.route_canary(canary_operation_id=canary.operation_id, routing_key=str(key), **_SCOPE)
        assert routed == "baseline-v1"
    assert [event.event_type for event in world.events.emitted] == [
        AgentDesignEventType.PROMOTION_SHADOW_STARTED,
        AgentDesignEventType.PROMOTION_CANARY_STARTED,
        AgentDesignEventType.ROLLBACK_COMPLETED,
    ]
