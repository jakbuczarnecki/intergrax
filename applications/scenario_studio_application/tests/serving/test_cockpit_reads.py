# © Artur Czarnecki. All rights reserved.

"""What the mission cockpit reads and sends: goal, candidates, metrics, comparisons, mission commands."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.policy import SfxRequestContext

from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.serving import lifecycle_support as support
from scenario_studio_application.tests.serving.test_read_operations import _members
from scenario_studio_application.tests.support import bearer

pytestmark = pytest.mark.unit

_RULES = [{"metric": "acceptance_pass_rate_bp", "direction": "HIGHER_IS_BETTER", "threshold": 0}]


@pytest.fixture
def studio(tmp_path: Any) -> Iterator[support.Studio]:
    yield support.Studio(tmp_path)


def _send(studio: support.Studio, operation_id: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """The request as a client sends it: the record itself, the workspace beside it."""
    response = studio.client.post(
        route_path(operation_id),
        json=body,
        params={"workspace": support.WORKSPACE},
        headers=bearer(support.TENANT, support.OPERATOR),
    )
    return response.status_code, response.json()


def _declare(studio: support.Studio) -> dict[str, Any]:
    return studio.on("sfx.declare_metrics", mission_id=support.MISSION_ID, work_item_id=support.WORK_ITEM, rules=_RULES)


def test_a_mission_command_needs_neither_tenant_nor_digest(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")
    command = {
        "schema_version": "sfx.mission_command.v1",
        "scenario_id": support.SCENARIO,
        "mission_id": support.MISSION_ID,
        "work_item_id": support.WORK_ITEM,
        "reason": "look",
    }

    status, result = _send(studio, "sfx.mission_status", command)

    assert status == 200, result
    assert result["record"]["tenant_id"] == support.TENANT
    for differing in ({"tenant_id": "tenant-other"}, {"canonical_digest": "sha256:" + "1" * 64}):
        status, result = _send(studio, "sfx.mission_status", command | differing)
        assert status != 200, (differing, result)


def test_a_grant_query_needs_neither_tenant_nor_digest(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")
    query = {
        "schema_version": "sfx.autonomy_grant_query.v1",
        "scenario_id": support.SCENARIO,
        "mission_id": support.MISSION_ID,
    }

    status, result = _send(studio, "sfx.autonomy_read", query)

    assert (status != 200, result["sfx.error"]["code"]) == (True, "sfx.autonomy.no_grant")
    for differing, code in (
        ({"tenant_id": "tenant-other"}, "sfx.policy.tenant_mismatch"),
        ({"canonical_digest": "sha256:" + "1" * 64}, "sfx.autonomy.payload"),
    ):
        _, result = _send(studio, "sfx.autonomy_read", query | differing)
        assert result["sfx.error"]["code"] == code


def test_the_mission_states_its_locked_goal(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")

    [mission] = studio.on("sfx.list_missions")["missions"]

    assert mission["goal_digest"].startswith("sha256:")


def test_declarations_and_comparisons_are_listed_and_read(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")
    assert studio.on("sfx.list_metric_declarations")["declarations"] == []
    declared = _declare(studio)
    [listed] = studio.on("sfx.list_metric_declarations", mission_id=support.MISSION_ID)["declarations"]
    assert listed["declaration_digest"] == declared["canonical_digest"]
    assert (listed["rules"], listed["confirmed"]) == (_RULES, True)
    assert listed["declared_by"]["principal_id"] and listed["declared_at"]
    assert studio.on("sfx.list_metric_declarations", mission_id="mission-2")["declarations"] == []
    assert studio.on("sfx.list_comparisons")["comparisons"] == []

    studio._plan_and_submit()  # pyright: ignore[reportPrivateUsage]
    studio.run_job()
    studio._test()  # pyright: ignore[reportPrivateUsage]
    [candidate] = studio.on("sfx.list_candidates")["candidates"]
    assert candidate["improvement_hypothesis"] is None
    assert candidate["cost_counters"] is None or candidate["cost_counters"]["cost_total_minor"] is None
    studio.on(
        "sfx.compare_candidates",
        mission_id=support.MISSION_ID,
        work_item_id=support.WORK_ITEM,
        comparison_id="cmp-1",
        declaration_digest=listed["declaration_digest"],
    )

    [summary] = studio.on("sfx.list_comparisons", mission_id=support.MISSION_ID)["comparisons"]
    view = studio.on("sfx.read_comparison", mission_id=support.MISSION_ID, comparison_id="cmp-1")

    assert summary["comparison_id"] == "cmp-1"
    assert view["report"]["decision"] == summary["decision"]
    [compared] = view["comparison"]["candidates"]
    assert compared["business_metrics"]["acceptance_pass_rate_bp"] >= 0
    assert (
        studio.refused(
            "sfx.read_comparison", scenario_id=support.SCENARIO, mission_id=support.MISSION_ID, comparison_id="cmp-2"
        )
        == "sfx.persistence.not_found"
    )


def test_another_scope_sees_no_declaration_and_no_comparison(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")
    _declare(studio)
    other = build_service_layer(replace(studio.ports, memberships=_members("tenant-other", "workspace-other")))
    context = SfxRequestContext.model_validate(
        {
            "door": "STUDIO",
            "mode": "MANUAL",
            "requested_level": None,
            "credential": "IDP_BEARER",
            "actor_kind": "HUMAN",
            "tenant_id": "tenant-other",
            "principal_id": "reader",
            "workspace_id": "workspace-other",
        }
    )
    content = json.dumps({"workspace_id": "workspace-other", "scenario_id": support.SCENARIO}).encode()

    for operation_id in ("sfx.list_metric_declarations", "sfx.list_comparisons"):
        with pytest.raises(SfxError) as refused:
            other.invoke(operation_id, content, context)
        assert refused.value.code == "sfx.persistence.not_found"


def test_a_candidate_states_the_recorded_hypothesis_and_no_cost_it_lacks(studio: support.Studio) -> None:
    studio.walk_to("BUILT")
    studio.sandbox()
    studio.on("sfx.record_iteration", improvement_hypothesis="Match on tax id too.", **studio.iteration_body())

    [candidate] = studio.on("sfx.list_candidates")["candidates"]

    assert candidate["improvement_hypothesis"] == "Match on tax id too."
    assert candidate["cost_counters"] is None
