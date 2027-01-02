# © Artur Czarnecki. All rights reserved.

"""AHS-W6-04: the approved digest is what activates; stale refused; same identity is idempotent."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionApprovalError,
    PromotionStage,
)
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _PRINCIPAL, _world

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("durable", [False, True])
async def test_a_repeat_returns_the_recorded_operation(tmp_path: Path, durable: bool) -> None:
    world = await _world(tmp_path if durable else None)
    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    activation = world.promote(PromotionStage.PRODUCTION)
    again = world.bridge.promote(_PRINCIPAL, activation.request, prior_operations=dict(world.evidence.stages))
    assert again == activation
    assert world.active() == activation.request.target_version_id


async def test_an_approval_of_another_digest_does_not_activate() -> None:
    world = await _world()
    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    request = world.request(PromotionStage.PRODUCTION)
    reference = world.grant(request, scope_changes={"artifact_id": "orchestration:" + "0" * 64})
    with pytest.raises(PromotionApprovalError):
        world.bridge.promote(
            _PRINCIPAL, request, approval_reference=reference, prior_operations=dict(world.evidence.stages)
        )
    assert world.active() == "baseline-v1"
