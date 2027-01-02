# © Artur Czarnecki. All rights reserved.

"""SFP-S13-01 and S13-02: the runs of a deployment and its suspension are read through the doors."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.deployment import IncidentService
from agents.scenario_factory.deployment.errors import DeploymentRefused
from agents.scenario_factory.deployment.journal import RunRef, RunState
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.parity.samples import encode
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Platform, open_scenario
from agents.scenario_factory.tests.scheduling.support import starter
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_PERSON = "user-operator"
_DOOR_NAMES = ["STUDIO", "MCP"]
_FOREIGN = {"sfx.policy.not_a_workspace_member", "sfx.policy.tenant_mismatch"}


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    platform = Platform("sqlite", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    built = World(tmp_path, backend)
    built.service.deploy(SCOPE, built.order(), deployed_by=PERSON)
    yield built
    platform.close()


def _call(world: World, door: str, operation_id: str, body: dict[str, Any], **caller: Any) -> dict[str, Any]:
    memberships = InMemoryWorkspaceMembershipRepository()
    memberships.create(
        CreateWorkspaceMembershipCommand(
            tenant_id=SCOPE.tenant_id,
            workspace_id=SCOPE.workspace_id,
            membership_id=f"membership-{_PERSON}",
            principal_id=_PERSON,
            role=WorkspaceMembershipRole.MEMBER,
            status=MembershipStatus.ACTIVE,
        )
    )
    ports = SfxPorts(records=world.backend.records, memberships=memberships, suspensions=world.board, clock=world.clock)
    who = principal(tenant_id=caller.pop("tenant_id", SCOPE.tenant_id), user_id=_PERSON, **caller)
    content = encode({"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO, **body})
    return DOORS[door](build_service_layer(ports), operation_id, content, who, workspace=SCOPE.workspace_id)


def _run(world: World, start: str) -> RunRef:
    return RunRef(SCOPE, SCENARIO, DEPLOYMENT, start)


def _suspend(world: World) -> str:
    incidents = IncidentService(records=world.backend.records, board=world.board, clock=world.clock)
    return incidents.suspend(SCOPE, SCENARIO, DEPLOYMENT, cause_code="wrong-results", suspended_by=PERSON).incident_id


def _rows(world: World, door: str, **body: Any) -> list[dict[str, Any]]:
    return _call(world, door, "sfx.list_runs", body)["record"]["runs"]


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_every_start_is_listed_with_its_state_and_why(world: World, door: str) -> None:
    journal = world.board.journal
    journal.accept(_run(world, "queued"), 0)
    journal.accept(_run(world, "running"), 0)
    journal.claim_run(_run(world, "running"))
    journal.claim_run(_run(world, "finished"))
    journal.finish_run(_run(world, "finished"), RunState.DONE, result={"run_id": "run-1"})
    journal.claim_run(_run(world, "refused"))
    journal.finish_run(_run(world, "refused"), RunState.REFUSED, code="sfx.diagnosis.budget")
    journal.claim_run(_run(world, "stopped"))
    journal.finish_run(_run(world, "stopped"), RunState.REFUSED, refused_by="inc-1")

    rows = {row["start_key"]: row for row in _rows(world, door)}

    assert {key: row["state"] for key, row in rows.items()} == {
        "queued": "QUEUED",
        "running": "STARTED",
        "finished": "DONE",
        "refused": "REFUSED",
        "stopped": "STOPPED_BY_INCIDENT",
    }
    assert rows["finished"]["run_id"] == "run-1"
    assert rows["refused"]["code"] == "sfx.diagnosis.budget"
    assert rows["stopped"]["stopped_by"] == "inc-1"


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_start_refused_before_the_queue_is_listed(world: World, door: str) -> None:
    _suspend(world)
    with pytest.raises(DeploymentRefused):
        starter(world).event(SCOPE, SCENARIO, DEPLOYMENT, event_type="invoice.received", event_id="e-1")

    (row,) = _rows(world, door, deployment_id=DEPLOYMENT)

    assert (row["state"], row["code"]) == ("REFUSED", "sfx.suspension.suspended")


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_the_list_is_paged_without_gaps(world: World, door: str) -> None:
    for start in ("a", "b", "c"):
        world.board.journal.claim_run(_run(world, start))

    first = _call(world, door, "sfx.list_runs", {"limit": 2})["record"]
    cursor = {
        "after_deployment_id": first["next_after_deployment_id"],
        "after_start_key": first["next_after_start_key"],
    }
    second = _call(world, door, "sfx.list_runs", {"limit": 2, **cursor})["record"]

    assert [row["start_key"] for row in first["runs"] + second["runs"]] == ["a", "b", "c"]
    assert second["next_after_start_key"] is None


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_the_deployment_read_says_who_suspended_it_when_and_why(world: World, door: str) -> None:
    body = {"deployment_id": DEPLOYMENT}
    before = _call(world, door, "sfx.read_deployment", body)["record"]
    incident_id = _suspend(world)

    after = _call(world, door, "sfx.read_deployment", body)["record"]

    assert (before["state"], before["suspension"]) == ("ACTIVE", None)
    assert (before["resume_possible"], after["resume_possible"]) == (False, True)
    assert before["deployment"]["package"]["package_version"] == "1.1.0"
    assert before["deployment"]["environment_class"] == "LAB"
    assert after["state"] == "SUSPENDED"
    assert after["suspension"]["incident_id"] == incident_id
    assert after["suspension"]["suspended_by"]["principal_id"] == PERSON.principal_id
    assert after["suspension"]["suspended_at"] and after["suspension"]["cause_code"] == "wrong-results"


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize("operation_id", ["sfx.list_runs", "sfx.read_deployment"])
def test_another_tenant_reads_neither(world: World, door: str, operation_id: str) -> None:
    refused = _call(world, door, operation_id, {"deployment_id": DEPLOYMENT}, tenant_id="tenant-other")

    assert refused["sfx.error"]["code"] in _FOREIGN, refused


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_an_unknown_deployment_is_refused(world: World, door: str) -> None:
    refused = _call(world, door, "sfx.list_runs", {"deployment_id": "dep-none"})

    assert refused["sfx.error"]["code"] == "sfx.deployment.unknown", refused
