# © Artur Czarnecki. All rights reserved.

"""AHS-W6-02: per-stage evidence completeness, stable digest, refused before and at the authority."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    PromotionEvidenceError,
    PromotionStage,
)
from intergrax.runtime.adaptive.promotion_authority import promotion_evidence_digest
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _SCOPE, _world

pytestmark = pytest.mark.unit


async def test_a_missing_change_ticket_is_refused_before_submission() -> None:
    world = await _world()
    request = world.bridge.prepare(
        stage=PromotionStage.SHADOW,
        candidate_id=world.candidate_id,
        requested_by="operator-a",
        **_SCOPE,
    )
    with pytest.raises(PromotionEvidenceError) as error:
        world.bridge.approval_scope(request)
    assert error.value.gaps == ("change_ticket_ref",)


async def test_the_approval_scope_is_stable_and_bound_to_the_evidence() -> None:
    world = await _world()
    request = world.request(PromotionStage.SHADOW)
    first = world.bridge.approval_scope(request)
    assert world.bridge.approval_scope(request) == first
    changed = request.model_copy(update={"change_ticket_ref": "CHG-2"})
    assert world.bridge.approval_scope(changed).artifact_id != first.artifact_id


async def test_the_digest_ignores_the_order_of_report_references() -> None:
    from intergrax.runtime.adaptive.contracts import ProfileVersionStatus
    from intergrax.runtime.adaptive.profile_promotion import ProfilePromotionEvidenceBundle

    def bundle(refs: list[str]) -> ProfilePromotionEvidenceBundle:
        return ProfilePromotionEvidenceBundle(
            version_id="v",
            source_status=ProfileVersionStatus.DRAFT,
            target_status=ProfileVersionStatus.SHADOW,
            evaluation_report_refs=refs,
        )

    assert promotion_evidence_digest(bundle(["a", "b"])) == promotion_evidence_digest(bundle(["b", "a"]))
    assert promotion_evidence_digest(bundle(["a"])) != promotion_evidence_digest(bundle(["b"]))
