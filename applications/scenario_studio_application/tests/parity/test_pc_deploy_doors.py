# © Artur Czarnecki. All rights reserved.

"""SFP-S13-02: a person deploys a package through the doors, only through the admission gate."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.deployment.contracts import DeploymentRecord
from agents.scenario_factory.persistence import sfx_artifact_id
from agents.scenario_factory.persistence.scope import DEPLOYMENT_RECORD_KIND
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, World
from agents.scenario_factory.tests.parity.samples import encode
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Platform, open_scenario
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_PERSON = "user-operator"
_DOOR_NAMES = ["STUDIO", "MCP"]


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    platform = Platform("sqlite", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    yield World(tmp_path, backend)
    platform.close()


def _body(world: World, **changes: Any) -> dict[str, Any]:
    order = world.order(**changes)
    assert order.plan_approval is not None
    return {
        "workspace_id": SCOPE.workspace_id,
        "scenario_id": SCENARIO,
        "deployment_id": order.deployment_id,
        "environment_class": order.environment_class,
        "package": order.package.model_dump(mode="json"),
        "decision_id": order.decision_id,
        "rollback": order.rollback.model_dump(mode="json"),
        "start": order.start.model_dump(mode="json"),
        "plan_approval": order.plan_approval.model_dump(mode="json"),
    }


def _call(world: World, door: str, body: dict[str, Any], *, bound: bool = True, **caller: Any) -> dict[str, Any]:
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
        memberships=memberships,
        deployments=world.service if bound else None,
        clock=world.clock,
    )
    who = principal(tenant_id=caller.pop("tenant_id", SCOPE.tenant_id), user_id=_PERSON, **caller)
    return DOORS[door](build_service_layer(ports), "sfx.deploy", encode(body), who, workspace=SCOPE.workspace_id)


def _record(world: World) -> DeploymentRecord | None:
    artifact_id = sfx_artifact_id(SCENARIO, DEPLOYMENT_RECORD_KIND, DEPLOYMENT)
    return world.backend.records.current(SCOPE, artifact_id, DeploymentRecord)


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_person_deploys_the_admitted_package(door: str, world: World) -> None:
    held = dict(world.decisions.held)

    done = _call(world, door, _body(world))["record"]
    again = _call(world, door, _body(world))["record"]

    stored = _record(world)
    assert stored is not None and stored.package == world.new and stored.admission.decision_id == "decision-new"
    assert (done["version"], again["version"], done["created_by"]["actor_kind"]) == (1, 1, "HUMAN")
    assert world.decisions.held == held, "deploying never creates or changes an admission decision"


@pytest.mark.parametrize("environment", ["PILOT", "PRODUCTION"])
def test_pilot_and_production_stay_refused(environment: str, world: World) -> None:
    test_decision = _call(world, "STUDIO", _body(world, environment_class=environment))
    world.decisions.issue("decision-real", world.new, kind="ADMISSION", environment_class=environment)
    real = _call(world, "STUDIO", _body(world, environment_class=environment, decision_id="decision-real"))

    assert test_decision["sfx.error"]["code"] == "sfx.deployment.test_decision_scope"
    assert real["sfx.error"]["code"] == "sfx.deployment.production_closed"
    assert "OD-P-05" in real["sfx.error"]["message"] and _record(world) is None


def test_a_package_the_decision_does_not_name_is_not_deployed(world: World) -> None:
    refused = _call(world, "STUDIO", _body(world, decision_id="decision-old"))

    assert refused["sfx.error"]["code"] == "sfx.deployment.decision_version" and _record(world) is None


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_an_agent_credential_deploys_nothing(door: str, world: World) -> None:
    assert "sfx.error" in _call(world, door, _body(world), auth_mode="api_key")
    assert _record(world) is None


def test_another_tenant_is_refused_without_learning_anything(world: World) -> None:
    refused = _call(world, "STUDIO", _body(world), tenant_id="tenant-b")

    assert refused["sfx.error"]["code"] in {"sfx.policy.not_a_workspace_member", "sfx.policy.tenant_mismatch"}
    assert "1.1.0" not in str(refused) and _record(world) is None


def test_a_host_that_runs_no_scenarios_says_so(world: World) -> None:
    assert _call(world, "STUDIO", _body(world), bound=False)["sfx.error"]["code"] == "sfx.port.unbound"
    assert _record(world) is None
