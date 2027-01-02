# © Artur Czarnecki. All rights reserved.

"""SFP-S13-01: the portfolio and proposal doors over both transports and the production handler composition."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.discovery.root_cause import FindingRef
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.discovery.finding_support import AUTHOR, RUN_ID, World, build_world
from agents.scenario_factory.tests.parity.samples import encode, sample
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, WORK_ITEM, at
from agents.scenario_factory.tests.portfolio.test_portfolio import rights, run_and_admit
from agents.scenario_factory.tests.value.test_opportunity import criteria, nothing, option
from agents.scenario_factory.value.opportunity import OpportunityService
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_APPROVER = "user-approver"
_DOOR_NAMES = ["STUDIO", "MCP"]
_NEW_OPERATIONS = (
    "sfx.list_opportunities",
    "sfx.decide_opportunity",
    "sfx.open_opportunity_scenario",
    "sfx.compose_proposal",
    "sfx.read_proposal",
    "sfx.approve_proposal",
    "sfx.export_proposal",
)


def _members(*users: str) -> InMemoryWorkspaceMembershipRepository:
    repository = InMemoryWorkspaceMembershipRepository()
    for user_id in users:
        repository.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=SCOPE.tenant_id,
                workspace_id=SCOPE.workspace_id,
                membership_id=f"membership-{user_id}",
                principal_id=user_id,
                role=WorkspaceMembershipRole.MEMBER,
                status=MembershipStatus.ACTIVE,
            )
        )
    return repository


@pytest.fixture
def world(tmp_path: Path) -> World:
    built = build_world(tmp_path)
    run_and_admit(built, RUN_ID, ("E1",), "15")
    return built


def _call(
    world: World, door: str, operation_id: str, body: dict[str, Any], user: str = _APPROVER, **caller: Any
) -> dict[str, Any]:
    ports = SfxPorts(
        records=world.backend.records,
        approvals=rights(),
        memberships=_members(_APPROVER, "user-other"),
        clock=lambda: at(30),
    )
    who = principal(tenant_id=caller.pop("tenant_id", SCOPE.tenant_id), user_id=user, **caller)
    content = encode({"workspace_id": SCOPE.workspace_id, **body})
    return DOORS[door](build_service_layer(ports), operation_id, content, who, workspace=SCOPE.workspace_id)


def _listed(world: World, door: str, **body: Any) -> dict[str, Any]:
    return _call(world, door, "sfx.list_opportunities", body)["record"]


def _code(body: dict[str, Any]) -> str:
    return body["sfx.error"]["code"]


def _decision(opportunity_id: str) -> dict[str, Any]:
    return {"opportunity_id": opportunity_id, "choice": "ACCEPTED", "reason": "checked with the owner"}


def test_both_doors_list_the_same_page(world: World) -> None:
    studio, mcp = (_listed(world, door) for door in _DOOR_NAMES)

    assert studio == mcp
    assert len(studio["entries"]) == 1 and studio["next_after_id"] is None


def _assess(world: World, risk: int | None) -> None:
    stored = world.service.findings(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID)[0]
    service = OpportunityService(records=world.backend.records)
    declared = service.declare_criteria(
        SCOPE, scenario_id=SCENARIO, work_item_id=WORK_ITEM, criteria=criteria(), created_by=AUTHOR, created_at=at(11)
    )
    seen = FindingRef(finding_id=stored.finding_id, finding_digest=stored.canonical_digest)
    change = option("fix", value=80, cost=10, effort=10, risk=risk).model_copy(update={"finding_refs": (seen,)})
    service.assess(
        SCOPE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        criteria_ref=declared.artifact_ref(),
        options=(change, nothing()),
        created_by=AUTHOR,
        created_at=at(12),
    )


def test_an_opportunity_is_read_with_its_title_and_only_the_recorded_cost_and_risk(world: World) -> None:
    [before] = _listed(world, "STUDIO")["described"]
    [stored] = world.service.findings(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID)
    _assess(world, risk=None)
    page = _listed(world, "STUDIO")
    [after] = page["described"]

    assert before["title"] == stored.statement and before["options"] == []
    assert after["opportunity_id"] == page["entries"][0]["opportunity_id"]
    [assessed] = after["options"]
    assert (assessed["option_id"], assessed["cost"]["low"], assessed["risk"]) == ("fix", 10, None)


def test_a_page_ends_with_the_cursor_of_the_next_one(world: World) -> None:
    run_and_admit(world, "run-2", ("E7",), "1", content=_second_loss(), minute=10)
    first = _listed(world, "STUDIO", limit=1)
    second = _listed(world, "STUDIO", limit=1, after_id=first["next_after_id"])

    assert first["next_after_id"] == first["entries"][0]["opportunity_id"]
    assert second["next_after_id"] is None
    assert second["entries"][0]["opportunity_id"] != first["entries"][0]["opportunity_id"]
    unknown = _call(world, "STUDIO", "sfx.list_opportunities", {"after_id": "no-such"})
    assert _code(unknown) == "sfx.validation.failed"


def _second_loss() -> dict[str, bytes]:
    from agents.scenario_factory.tests.discovery.finding_support import CONTENT

    return {**CONTENT, "erp": CONTENT["erp"] + b"E7,INV-700,4,30.00,29.75,EUR\n"}


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_person_decides_once_through_each_door(door: str, world: World) -> None:
    [entry] = _listed(world, door)["entries"]

    body = _call(world, door, "sfx.decide_opportunity", _decision(entry["opportunity_id"]))

    assert body["record"]["decided_by"] == {"principal_id": _APPROVER, "actor_kind": "HUMAN"}
    assert _listed(world, door)["entries"][0]["state"] == "ACCEPTED"


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize(
    ("user", "caller", "code"),
    [
        (_APPROVER, {"auth_mode": "api_key"}, "sfx.policy.authority_exceeded"),
        ("user-other", {}, "sfx.approval.not_permitted"),
    ],
)
def test_a_wrong_person_decides_nothing(door: str, user: str, caller: dict[str, Any], code: str, world: World) -> None:
    [entry] = _listed(world, door)["entries"]

    body = _call(world, door, "sfx.decide_opportunity", _decision(entry["opportunity_id"]), user, **caller)

    assert _code(body) == code, body
    assert _listed(world, door)["entries"][0]["state"] == "NEW"


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize("operation_id", _NEW_OPERATIONS)
def test_another_tenant_is_refused_without_learning_anything(door: str, operation_id: str, world: World) -> None:
    ports = SfxPorts(records=world.backend.records, memberships=_members(_APPROVER))
    content = encode(sample(operation_id, "STUDIO"))  # type: ignore[arg-type]

    body = DOORS[door](
        build_service_layer(ports),
        operation_id,
        content,
        principal(tenant_id="tenant-other", user_id=_APPROVER),
        workspace=SCOPE.workspace_id,
    )

    assert _code(body) in {"sfx.policy.not_a_workspace_member", "sfx.policy.tenant_mismatch"}, body


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_an_opportunity_nobody_accepted_opens_no_scenario(door: str, world: World) -> None:
    [entry] = _listed(world, door)["entries"]
    order = sample("sfx.open_opportunity_scenario", "STUDIO") | {"opportunity_id": entry["opportunity_id"]}
    del order["workspace_id"]

    body = _call(world, door, "sfx.open_opportunity_scenario", order)

    assert _code(body) == "sfx.portfolio.not_accepted", body


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_scenario_without_a_package_has_nothing_to_read(door: str, world: World) -> None:
    body = _call(world, door, "sfx.read_proposal", {"scenario_id": "ref1"})

    assert _code(body) == "sfx.persistence.not_found", body
