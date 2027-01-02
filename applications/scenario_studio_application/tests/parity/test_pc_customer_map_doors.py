# © Artur Czarnecki. All rights reserved.

"""SFP-S13-01: the customer map, repeated diagnosis and next step doors over both transports."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.services import customer_map_doors
from agents.scenario_factory.services.discovery_records import StoredDiscoveryRecords
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.customer_map.support import CONTENT, NEWER
from agents.scenario_factory.tests.customer_map.test_rediagnosis import (
    Diagnosing,
    drain,
    effect,
    first_diagnosis,
    portfolio,
    world,
)
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, World
from agents.scenario_factory.tests.discovery import finding_support as found
from agents.scenario_factory.tests.parity.samples import encode, sample
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, at
from agents.scenario_factory.tests.portfolio.test_portfolio import rights
from agents.scenario_factory.tests.register.support import World as RegisterWorld
from agents.scenario_factory.tests.scheduling.support import starter
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

__all__ = ["world"]

_APPROVER = "user-approver"
_DOOR_NAMES = ["STUDIO", "MCP"]
_NEW_OPERATIONS = (
    "sfx.read_customer_map",
    "sfx.request_rediagnosis",
    "sfx.compare_rediagnosis",
    "sfx.read_rediagnosis",
    "sfx.list_next_steps",
    "sfx.choose_next_step",
)


@pytest.fixture
def register(tmp_path: Path) -> Iterator[RegisterWorld]:
    built = RegisterWorld(tmp_path / "register")
    yield built
    built.close()


@pytest.fixture(autouse=True)
def run_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic exports of these runs are not released intake sources."""
    monkeypatch.setattr(customer_map_doors, "ReleasedFixtures", lambda *_: found.Fixtures(dict(CONTENT)))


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


def _ports(world: World, register: RegisterWorld) -> SfxPorts:
    records = world.backend.records
    return SfxPorts(
        records=records,
        discovery_records=StoredDiscoveryRecords(records),
        approvals=rights(),
        memberships=_members(_APPROVER, "user-other"),
        content_store=object(),  # type: ignore[arg-type]  # the run data above stands in for it
        connections=register.connections,
        integration_approvals=register.approvals,
        suspensions=world.board,
        rediagnosis_starter=starter(world),
        clock=lambda: at(40),
    )


def _call(
    ports: SfxPorts, door: str, operation_id: str, body: dict[str, Any], user: str = _APPROVER, **caller: Any
) -> dict[str, Any]:
    who = principal(tenant_id=caller.pop("tenant_id", SCOPE.tenant_id), user_id=user, **caller)
    content = encode({"workspace_id": SCOPE.workspace_id, **body})
    return DOORS[door](build_service_layer(ports), operation_id, content, who, workspace=SCOPE.workspace_id)


def _record(ports: SfxPorts, door: str, operation_id: str, body: dict[str, Any]) -> dict[str, Any]:
    answer = _call(ports, door, operation_id, body)
    assert "record" in answer, answer
    return answer["record"]


def _code(body: dict[str, Any]) -> str:
    return body["sfx.error"]["code"]


def _effect_of(value: c.ScenarioValueReport) -> dict[str, Any]:
    return {"effect_ref": value.artifact_ref().model_dump(mode="json"), "diagnosis_scenario_id": SCENARIO}


def _request_of(value: c.ScenarioValueReport) -> dict[str, Any]:
    return {**_effect_of(value), "effect_scenario_id": SCENARIO, "deployment_id": DEPLOYMENT}


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_the_whole_chain_runs_through_one_door(door: str, world: World, register: RegisterWorld) -> None:
    ports = _ports(world, register)
    runner = Diagnosing(world)
    first_diagnosis(world, runner)
    value = effect(world)

    requested = _record(ports, door, "sfx.request_rediagnosis", _request_of(value))
    runner.sources, runner.amounts, runner.minute = ("erp-2", "bank"), NEWER, 30
    drain(world, runner)
    delta = _record(ports, door, "sfx.compare_rediagnosis", _effect_of(value))
    read = _record(ports, door, "sfx.read_rediagnosis", _effect_of(value))
    drawn = _record(ports, door, "sfx.read_customer_map", {})
    listed = _record(ports, door, "sfx.list_next_steps", {})
    candidate = listed["candidates"][0]
    choice = {
        "proposal_digest": listed["proposal_digest"],
        "opportunity_id": candidate["opportunity_id"],
        "reason": "build this next",
    }
    decided = _record(ports, door, "sfx.choose_next_step", choice)
    order = sample("sfx.open_opportunity_scenario", "STUDIO") | {"opportunity_id": candidate["opportunity_id"]}
    del order["workspace_id"]
    opened = _record(ports, door, "sfx.open_opportunity_scenario", order)

    assert read["history"] == [requested] and read["comparison"] == delta
    assert SCENARIO in {item["scenario_id"] for item in drawn["scenarios"]} and drawn["uncovered_needs"]
    assert candidate["findings"] and "candidate_links" in candidate
    assert decided["decided_by"] == {"principal_id": _APPROVER, "actor_kind": "HUMAN"}
    assert opened["findings"] == candidate["findings"]


def test_both_doors_read_the_same_map_proposal_and_history(world: World, register: RegisterWorld) -> None:
    ports = _ports(world, register)
    first_diagnosis(world, Diagnosing(world))
    value = effect(world)
    _record(ports, "STUDIO", "sfx.request_rediagnosis", _request_of(value))

    for operation_id, body in (
        ("sfx.read_customer_map", {}),
        ("sfx.list_next_steps", {}),
        ("sfx.read_rediagnosis", _effect_of(value)),
    ):
        studio, mcp = (_record(ports, door, operation_id, body) for door in _DOOR_NAMES)
        assert studio == mcp


def test_the_lists_are_paged(world: World, register: RegisterWorld) -> None:
    ports = _ports(world, register)
    runner = Diagnosing(world)
    first_diagnosis(world, runner)
    value = effect(world)
    _record(ports, "STUDIO", "sfx.request_rediagnosis", _request_of(value))
    runner.minute = 30
    drain(world, runner)
    assert _code(_call(ports, "STUDIO", "sfx.compare_rediagnosis", _effect_of(value))) == "sfx.map.no_newer_data"

    history = _record(ports, "STUDIO", "sfx.read_rediagnosis", {**_effect_of(value), "limit": 1})
    rest = _record(
        ports, "STUDIO", "sfx.read_rediagnosis", {**_effect_of(value), "after_version": history["next_after_version"]}
    )
    steps = _record(ports, "STUDIO", "sfx.list_next_steps", {"limit": 1})

    assert history["history"][0]["refused_run_id"] is None and history["comparison"] is None
    assert [item["refused_run_id"] for item in rest["history"]] == ["run-2"] and rest["next_after_version"] is None
    assert [item["rank"] for item in steps["candidates"]] == [1] and steps["next_after_rank"] == 1
    unknown = _call(ports, "STUDIO", "sfx.read_customer_map", {"after_scenario_id": "no-such"})
    assert _code(unknown) == "sfx.validation.failed"


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize(
    ("user", "caller", "code"),
    [
        (_APPROVER, {"auth_mode": "api_key"}, "sfx.policy.authority_exceeded"),
        ("user-other", {}, "sfx.approval.not_permitted"),
    ],
)
def test_a_wrong_person_chooses_nothing(
    door: str, user: str, caller: dict[str, Any], code: str, world: World, register: RegisterWorld
) -> None:
    ports = _ports(world, register)
    first_diagnosis(world, Diagnosing(world))
    listed = _record(ports, door, "sfx.list_next_steps", {})
    chosen = listed["candidates"][0]["opportunity_id"]
    choice = {"proposal_digest": listed["proposal_digest"], "opportunity_id": chosen, "reason": "mine"}

    body = _call(ports, door, "sfx.choose_next_step", choice, user, **caller)

    assert _code(body) == code, body
    assert portfolio(world).entry(SCOPE, chosen).state == "NEW"


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize("operation_id", _NEW_OPERATIONS)
def test_another_tenant_is_refused_without_learning_anything(
    door: str, operation_id: str, world: World, register: RegisterWorld
) -> None:
    content = encode(sample(operation_id, "STUDIO"))  # type: ignore[arg-type]

    body = DOORS[door](
        build_service_layer(_ports(world, register)),
        operation_id,
        content,
        principal(tenant_id="tenant-other", user_id=_APPROVER),
        workspace=SCOPE.workspace_id,
    )

    assert _code(body) in {"sfx.policy.not_a_workspace_member", "sfx.policy.tenant_mismatch"}, body


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_host_without_a_starter_says_so(door: str, world: World, register: RegisterWorld) -> None:
    ports = SfxPorts(
        records=world.backend.records,
        approvals=rights(),
        memberships=_members(_APPROVER),
        content_store=object(),  # type: ignore[arg-type]
        suspensions=world.board,
    )
    first_diagnosis(world, Diagnosing(world))

    body = _call(ports, door, "sfx.request_rediagnosis", _request_of(effect(world)))

    assert _code(body) == "sfx.port.unbound", body
