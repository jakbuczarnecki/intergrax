# © Artur Czarnecki. All rights reserved.

"""AHS-XP-05: stage-aware mandatory evidence completeness for profile promotion."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.contracts import ProfileVersionStatus as Status
from intergrax.runtime.adaptive.profile_promotion import (
    _MISSING_REASON,
    ProfilePromotionEvidenceBundle,
    evaluate_profile_promotion,
    mandatory_evidence_for_stage,
)
from intergrax.runtime.adaptive.profile_promotion import (
    ProfileEvidenceItem as Item,
)
from intergrax.runtime.adaptive.profile_promotion import (
    ProfilePromotionStage as Stage,
)

pytestmark = [pytest.mark.unit]

_TRANSITION = {
    Stage.SHADOW: (Status.DRAFT, Status.SHADOW),
    Stage.CANARY: (Status.SHADOW, Status.CANARY),
    Stage.PRODUCTION: (Status.CANARY, Status.ACTIVE),
}
_FIELD = {
    Item.ROLLBACK_PLAN: "rollback_plan_ref",
    Item.CHANGE_TICKET: "change_ticket_ref",
    Item.SECURITY_ADVERSARIAL: "security_adversarial_ref",
    Item.SHADOW_EVALUATION: "shadow_evaluation_ref",
    Item.CANARY_EVALUATION: "canary_evaluation_ref",
}


def _bundle(stage: Stage, *, omit: Item | None = None, blank: bool = False) -> ProfilePromotionEvidenceBundle:
    source, target = _TRANSITION[stage]
    values: dict[str, object] = {}
    for item in mandatory_evidence_for_stage(stage):
        if item is omit:
            continue
        if item is Item.EVALUATION_REPORT:
            values["evaluation_report_refs"] = ["  "] if blank else ["eval/report.json"]
        else:
            values[_FIELD[item]] = "  " if blank else f"ref/{item.value}"
    return ProfilePromotionEvidenceBundle(version_id="v1", source_status=source, target_status=target, **values)


def test_per_stage_lists_are_cumulative_and_exposed() -> None:
    shadow = set(mandatory_evidence_for_stage(Stage.SHADOW))
    canary = set(mandatory_evidence_for_stage(Stage.CANARY))
    production = set(mandatory_evidence_for_stage(Stage.PRODUCTION))
    assert Item.SECURITY_ADVERSARIAL in shadow
    assert Item.SHADOW_EVALUATION not in shadow
    assert shadow < canary < production
    assert canary - shadow == {Item.SHADOW_EVALUATION}
    assert production - canary == {Item.CANARY_EVALUATION}


@pytest.mark.parametrize("stage", list(Stage))
def test_complete_request_passes(stage: Stage) -> None:
    decision = evaluate_profile_promotion(_bundle(stage))
    assert decision.approved is True
    assert decision.reasons == []


@pytest.mark.parametrize(
    ("stage", "item"),
    [(stage, item) for stage in Stage for item in mandatory_evidence_for_stage(stage)],
)
def test_missing_any_one_mandatory_item_is_refused(stage: Stage, item: Item) -> None:
    decision = evaluate_profile_promotion(_bundle(stage, omit=item))
    assert decision.approved is False
    assert len(decision.reasons) == 1


@pytest.mark.parametrize("stage", list(Stage))
def test_blank_references_never_pass(stage: Stage) -> None:
    decision = evaluate_profile_promotion(_bundle(stage, blank=True))
    assert decision.approved is False
    assert decision.reasons == [_MISSING_REASON[item] for item in mandatory_evidence_for_stage(stage)]


def test_earlier_stage_evidence_does_not_satisfy_later_stage() -> None:
    source, target = _TRANSITION[Stage.PRODUCTION]
    bundle = _bundle(Stage.CANARY).model_copy(update={"source_status": source, "target_status": target})
    decision = evaluate_profile_promotion(bundle)
    assert decision.approved is False
    assert decision.reasons == ["Missing canary evaluation evidence"]
