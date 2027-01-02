# © Artur Czarnecki. All rights reserved.

"""SFP-S13-01: the measurement plan doors over both transports."""

from __future__ import annotations

from typing import Any

import pytest
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.blueprint.support import NOW
from agents.scenario_factory.tests.measurement.support import terms
from agents.scenario_factory.tests.measurement.test_sfx_measurement_plan import SCENARIO, SCOPE, WORK_ITEM, World
from agents.scenario_factory.tests.parity.samples import encode
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_APPROVER = "user-approver"
_AUTHOR = "user-author"
_DOOR_NAMES = ["STUDIO", "MCP"]


def _call(world: World, door: str, operation_id: str, body: dict[str, Any], user: str, **caller: Any) -> dict[str, Any]:
    memberships = InMemoryWorkspaceMembershipRepository()
    for member in (_APPROVER, _AUTHOR):
        memberships.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=SCOPE.tenant_id,
                workspace_id=SCOPE.workspace_id,
                membership_id=f"membership-{member}",
                principal_id=member,
                role=WorkspaceMembershipRole.MEMBER,
                status=MembershipStatus.ACTIVE,
            )
        )
    ports = SfxPorts(
        records=world.records,
        approvals=world.approvals,
        decision_bindings=world.harness.bindings,
        memberships=memberships,
        clock=lambda: NOW,
    )
    who = principal(tenant_id=caller.pop("tenant_id", SCOPE.tenant_id), user_id=user, **caller)
    content = encode({"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO, **body})
    return DOORS[door](build_service_layer(ports), operation_id, content, who, workspace=SCOPE.workspace_id)


def _proposed(world: World, door: str) -> dict[str, Any]:
    body = {"work_item_id": WORK_ITEM, "terms": terms().model_dump(mode="json")}
    return _call(world, door, "sfx.propose_measurement_plan", body, _AUTHOR)["record"]


def _approval(plan: dict[str, Any]) -> dict[str, Any]:
    return {"reviewed_digest": plan["canonical_digest"], "reason": "success is defined"}


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_plan_is_stated_approved_changed_and_read(door: str) -> None:
    world = World()
    first = _proposed(world, door)
    approval = _call(world, door, "sfx.approve_measurement_plan", _approval(first), _APPROVER)["record"]
    change = {"terms": terms(baseline="39").model_dump(mode="json"), "reason": "the ledger was re-read"}
    second = _call(world, door, "sfx.change_measurement_plan", change, _AUTHOR)["record"]

    page = _call(world, door, "sfx.read_measurement_plans", {"approvals": [approval], "limit": 1}, _AUTHOR)
    rest = _call(world, door, "sfx.read_measurement_plans", {"after_version": 1}, _AUTHOR)["record"]

    assert second["version"] == 2
    assert page["record"]["entries"][0]["approval"]["binding_id"] == approval["binding_id"]
    assert page["record"]["next_after_version"] == 1
    assert [item["plan"]["version"] for item in rest["entries"]] == [2] and rest["next_after_version"] is None
    assert rest["entries"][0]["approval"] is None
    # A reloaded page holds no approval: the recorded one is still shown.
    reloaded = _call(world, door, "sfx.read_measurement_plans", {}, _AUTHOR)["record"]
    assert [item["approval"] for item in reloaded["entries"]] == [approval, None]


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize(
    ("user", "caller", "code"),
    [
        (_AUTHOR, {}, "sfx.approval.self_approval"),
        (_APPROVER, {"auth_mode": "api_key"}, "sfx.policy.authority_exceeded"),
    ],
)
def test_the_author_and_a_key_approve_nothing(door: str, user: str, caller: dict[str, Any], code: str) -> None:
    world = World()
    plan = _proposed(world, door)

    body = _call(world, door, "sfx.approve_measurement_plan", _approval(plan), user, **caller)

    assert body["sfx.error"]["code"] == code, body


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize(
    ("operation_id", "body"),
    [
        ("sfx.propose_measurement_plan", {"work_item_id": WORK_ITEM, "terms": terms().model_dump(mode="json")}),
        ("sfx.change_measurement_plan", {"terms": terms().model_dump(mode="json"), "reason": "again"}),
        ("sfx.read_measurement_plans", {}),
        ("sfx.approve_measurement_plan", {"reviewed_digest": "sha256:" + "0" * 64, "reason": "read"}),
    ],
)
def test_another_tenant_is_refused(door: str, operation_id: str, body: dict[str, Any]) -> None:
    refused = _call(World(), door, operation_id, body, _APPROVER, tenant_id="tenant-other")

    assert refused["sfx.error"]["code"] in {"sfx.policy.not_a_workspace_member", "sfx.policy.tenant_mismatch"}
