# © Artur Czarnecki. All rights reserved.

"""SFP-S13-01: the door of the declared production limits over both transports."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.parity.samples import encode
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, WORK_ITEM, Platform, open_scenario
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
    ports = SfxPorts(records=world.backend.records, memberships=memberships, clock=world.clock)
    who = principal(tenant_id=caller.pop("tenant_id", SCOPE.tenant_id), user_id=_PERSON, **caller)
    content = encode({"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO, **body})
    return DOORS[door](build_service_layer(ports), operation_id, content, who, workspace=SCOPE.workspace_id)


def _limits(**changes: Any) -> dict[str, Any]:
    indicators = [
        {
            "indicator_id": name,
            "kind": kind,
            "bound": "AT_MOST",
            "limit": 10,
            "unit": "count",
            "max_age_seconds": 60,
        }
        for name, kind in (("error-rate", "TECHNICAL"), ("open-cases", "BUSINESS"))
    ]
    body: dict[str, Any] = {
        "work_item_id": WORK_ITEM,
        "deployment_id": DEPLOYMENT,
        "indicators": indicators,
        "detect_within_seconds": 300,
        "sampling": {"size": 5, "seed": "seed-1", "min_pass": 8_000},
    }
    return {**body, **changes}


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_person_declares_and_reads_the_limits_of_a_deployed_version(world: World, door: str) -> None:
    plan = _call(world, door, "sfx.declare_indicator_plan", _limits())["record"]
    address = {"artifact_id": plan["artifact_id"], "version": plan["version"]}
    read = _call(world, door, "sfx.read_version", address)["record"]

    assert read == plan and plan["deployment_id"] == DEPLOYMENT
    assert plan["created_by"]["principal_id"] == _PERSON


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize(
    ("body", "caller", "codes"),
    [
        (_limits(deployment_id="deployment-unknown"), {}, {"sfx.monitoring.no_deployment"}),
        (_limits(), {"auth_mode": "api_key"}, {"sfx.policy.authority_exceeded"}),
        (_limits(), {"tenant_id": "tenant-other"}, {"sfx.policy.not_a_workspace_member", "sfx.policy.tenant_mismatch"}),
    ],
)
def test_limits_are_refused(
    world: World, door: str, body: dict[str, Any], caller: dict[str, Any], codes: set[str]
) -> None:
    refused = _call(world, door, "sfx.declare_indicator_plan", body, **caller)

    assert refused["sfx.error"]["code"] in codes, refused


def test_the_service_refusal_of_one_kind_of_limit_reaches_the_caller(world: World) -> None:
    only_technical = _limits()["indicators"][:1]

    refused = _call(world, "STUDIO", "sfx.declare_indicator_plan", _limits(indicators=only_technical))

    assert refused["sfx.error"]["code"] == "sfx.monitoring.invalid_plan", refused
