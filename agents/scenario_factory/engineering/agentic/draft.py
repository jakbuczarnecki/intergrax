# © Artur Czarnecki. All rights reserved.

"""The engineering intent draft: derived only from the approved records, so it is reproducible."""

from __future__ import annotations

from pydantic import ValidationError

from agents.scenario_factory.canonical import CanonicalizationError, canonical_digest, canonical_json_bytes
from agents.scenario_factory.contracts import (
    BusinessScenarioSpecification,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    ScenarioTestPlan,
    SefIntentDraft,
)

from ..errors import BlueprintRefused

_INTENT_PREFIX = "sfx-intent-"


def build_intent_draft(
    *,
    blueprint: ScenarioBlueprint,
    specification: BusinessScenarioSpecification,
    test_plan: ScenarioTestPlan,
    approval: ScenarioApprovalRef,
) -> SefIntentDraft:
    """Draft for ``approval.approver`` to submit; the same inputs give the same draft."""
    try:
        blueprint.verify_digest()
        specification.verify_digest()
        test_plan.verify_digest()
    except CanonicalizationError as exc:
        raise BlueprintRefused("a record does not match its canonical digest") from exc
    scope = (blueprint.tenant_id, blueprint.workspace_id, blueprint.work_item_id, blueprint.scenario_id)
    for record in (specification, test_plan):
        if (record.tenant_id, record.workspace_id, record.work_item_id, record.scenario_id) != scope:
            raise BlueprintRefused("specification and test plan must share the scope of the blueprint")
    if blueprint.specification_ref != specification.artifact_ref():
        raise BlueprintRefused("the blueprint does not reference this exact specification")
    if test_plan.blueprint_ref != blueprint.artifact_ref():
        raise BlueprintRefused("the test plan does not reference this exact blueprint")

    body = {
        "blueprint": blueprint.model_dump(mode="json", by_alias=True),
        "blueprint_digest": blueprint.canonical_digest,
        "specification_ref": specification.artifact_ref().model_dump(mode="json"),
        "test_plan_ref": test_plan.artifact_ref().model_dump(mode="json"),
    }
    identity = [
        *scope,
        blueprint.canonical_digest,
        specification.canonical_digest,
        test_plan.canonical_digest,
        approval.binding_id,
    ]
    try:
        return SefIntentDraft(
            intent_id=_INTENT_PREFIX + canonical_digest(identity).removeprefix("sha256:"),
            text_untrusted=canonical_json_bytes(body).decode("utf-8"),
            operator_id=approval.approver.principal_id,
            created_at=approval.created_at,
        )
    except ValidationError as exc:
        raise BlueprintRefused("the records do not fit an engineering intent") from exc
