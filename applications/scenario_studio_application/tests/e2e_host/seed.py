# © Artur Czarnecki. All rights reserved.

"""REF-1 as the specs of ``web/e2e`` expect it: a mission with a grant, a recorded run, a design that waits."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from agents.scenario_factory import contracts as c
from agents.scenario_factory.autonomy import GrantRequest
from agents.scenario_factory.persistence import MissionStore
from agents.scenario_factory.tests.autonomy import support as autonomy

from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.serving import lifecycle_support as studio_support
from scenario_studio_application.tests.support import bearer


def seed_reference(studio: studio_support.Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")
    _grant(studio)
    # A second version of the design that waits for a decision: only the integration has a part, the rule has none.
    body = studio.design_body()
    body["claims"] = [{**body["claims"][0], "requirement_id": "INT-001"}]
    studio.on("sfx.store_blueprint", **body)


def _grant(studio: studio_support.Studio) -> None:
    mission = MissionStore(studio.records).mission(
        studio_support.SCOPE, studio_support.SCENARIO, studio_support.MISSION_ID
    )
    assert mission is not None
    start = datetime.now(UTC)
    envelope = autonomy.AutonomyEnvelope.sealed(
        tenant_id=studio_support.TENANT,
        mission_id=studio_support.MISSION_ID,
        goal_digest=mission.goal_digest,
        blueprint_digest_pin=studio.blueprint["canonical_digest"],
        approval_ref=studio.approval["binding_id"],
        max_iterations=3,
        max_parallel_candidates=2,
        cost_budget={"currency": "PLN", "max_amount": 100},
        mission_deadline=start + timedelta(hours=8),
        allowed_asset_refs=[autonomy.ASSET],
        allowed_effect_classes=["SANDBOX_RUN"],
        deny_egress=True,
        stop_on_stagnation_rounds=2,
    )
    request = GrantRequest.sealed(
        tenant_id=studio_support.TENANT,
        scenario_id=studio_support.SCENARIO,
        envelope=envelope,
        approval=c.ScenarioApprovalRef.model_validate(studio.approval),
        blueprint_ref=studio.blueprint_ref,
        proposed_by=autonomy.AGENT,
        expires_at=start + timedelta(hours=4),
    )
    # A sealed request states its own scope, so no workspace member is added to it.
    answer = studio.client.post(
        route_path("sfx.autonomy_record"),
        json=request.model_dump(mode="json", by_alias=True),
        params={"workspace": studio_support.WORKSPACE},
        headers=bearer(studio_support.TENANT, studio_support.APPROVER),
    )
    assert answer.status_code == 200, answer.json()
