# © Artur Czarnecki. All rights reserved.

"""SFP-S13-01 over SFP-S11-05: a stopped deployment is assessed and resumed through the doors."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.deployment import DeploymentRefused, IncidentService
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.parity.samples import encode
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Platform, open_scenario
from agents.scenario_factory.tests.scheduling.support import CoveringApprovals, approval_of, limits, qualify, starter
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_PERSON = "user-operator"
_DOOR_NAMES = ["STUDIO", "MCP"]
_STOPS = [
    ("sfx.stop_diagnosis", {}),
    ("sfx.deployment_suspend", {"cause_code": "wrong-results"}),
]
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
    ports = SfxPorts(
        records=world.backend.records,
        approvals=CoveringApprovals(),  # type: ignore[arg-type]
        memberships=memberships,
        suspensions=world.board,
        incidents=IncidentService(records=world.backend.records, board=world.board, clock=world.clock),
        clock=world.clock,
    )
    who = principal(tenant_id=caller.pop("tenant_id", SCOPE.tenant_id), user_id=_PERSON, **caller)
    content = encode({"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO, **body})
    return DOORS[door](build_service_layer(ports), operation_id, content, who, workspace=SCOPE.workspace_id)


def _schedule(world: World, door: str) -> None:
    blueprint, qualification = qualify(world, world.new)
    order = {
        "deployment_id": DEPLOYMENT,
        "qualification_ref": qualification.artifact_ref().model_dump(mode="json"),
        "blueprint_ref": blueprint.artifact_ref().model_dump(mode="json"),
        "approval": approval_of(qualification).model_dump(mode="json"),
        "limits": limits().model_dump(mode="json"),
    }
    assert "record" in _call(world, door, "sfx.schedule_diagnosis", order)


def _start(world: World, event_id: str) -> Any:
    return starter(world).event(SCOPE, SCENARIO, DEPLOYMENT, event_type="invoice.received", event_id=event_id)


def _resume_body() -> dict[str, str]:
    return {"deployment_id": DEPLOYMENT, "reason_code": "cause-removed"}


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize(("stop", "extra"), _STOPS)
def test_a_diagnosis_stopped_through_either_door_is_assessed_and_resumed(
    world: World, door: str, stop: str, extra: dict[str, str]
) -> None:
    _schedule(world, door)
    incident = _call(world, door, stop, {"deployment_id": DEPLOYMENT, **extra})["record"]
    with pytest.raises(DeploymentRefused, match="sfx.suspension.suspended"):
        _start(world, "e-stopped")
    evidence = [{"evidence_id": "review", "digest": "sha256:" + "a" * 64}]

    assessed = _call(
        world, door, "sfx.incident_assess", {"incident_id": incident["incident_id"], "evidence": evidence}
    )["record"]
    resumed = _call(world, door, "sfx.deployment_resume", _resume_body())["record"]
    read = _call(
        world, door, "sfx.read_version", {"artifact_id": resumed["artifact_id"], "version": resumed["version"]}
    )["record"]

    assert assessed["version"] == 2 and evidence[0] in assessed["evidence"]
    assert resumed["resumption"]["resumed_by"]["principal_id"] == _PERSON
    assert read == resumed
    assert world.board.holder(SCOPE, SCENARIO, DEPLOYMENT) is None
    assert _start(world, "e-resumed").status == "STARTED"


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize(
    ("caller", "codes"),
    [
        ({"auth_mode": "api_key"}, {"sfx.policy.authority_exceeded"}),
        ({"tenant_id": "tenant-other"}, _FOREIGN),
    ],
)
def test_a_key_and_another_tenant_do_not_resume(
    world: World, door: str, caller: dict[str, Any], codes: set[str]
) -> None:
    incident = _call(world, door, "sfx.deployment_suspend", {"deployment_id": DEPLOYMENT, "cause_code": "x"})

    refused = _call(world, door, "sfx.deployment_resume", _resume_body(), **caller)

    assert refused["sfx.error"]["code"] in codes, refused
    assert world.board.holder(SCOPE, SCENARIO, DEPLOYMENT) == incident["record"]["incident_id"]


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_another_tenant_does_not_assess(world: World, door: str) -> None:
    incident = _call(world, door, "sfx.deployment_suspend", {"deployment_id": DEPLOYMENT, "cause_code": "x"})
    body = {"incident_id": incident["record"]["incident_id"]}

    refused = _call(world, door, "sfx.incident_assess", body, tenant_id="tenant-other")

    assert refused["sfx.error"]["code"] in _FOREIGN, refused


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_deployment_that_is_not_stopped_is_not_resumed(world: World, door: str) -> None:
    refused = _call(world, door, "sfx.deployment_resume", _resume_body())

    assert refused["sfx.error"]["code"] == "sfx.suspension.not_suspended", refused
