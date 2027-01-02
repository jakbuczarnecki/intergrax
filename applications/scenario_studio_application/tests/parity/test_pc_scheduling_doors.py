# © Artur Czarnecki. All rights reserved.

"""SFP-S13-01: the doors of a scheduled diagnosis over both transports, on a deployed version."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.persistence.artifacts import version_id
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.blueprint.support import proposal
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, DurableStore, World
from agents.scenario_factory.tests.parity.samples import encode
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Platform, at, open_scenario
from agents.scenario_factory.tests.scheduling.support import (
    CoveringApprovals,
    approval_of,
    limits,
    qualify,
    starter,
)
from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import (
    CreateCollaborativeDecisionBindingCommand,
    CreateWorkspaceMembershipCommand,
)
from intergrax.contracts.collaborative_work import MembershipStatus, WorkArtifactVersionRef, WorkspaceMembershipRole
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.worker.retry_policy import RetryPolicy

from scenario_studio_application.host.composition import JobResources, compose_ports
from scenario_studio_application.host.resources import build_host_resources
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest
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


def _call(
    world: World, door: str, operation_id: str, body: dict[str, Any], *, bound: bool = True, **caller: Any
) -> dict[str, Any]:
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
        suspensions=world.board if bound else None,
        decision_bindings=world.backend.bindings,
        clock=world.clock,
    )
    who = principal(tenant_id=caller.pop("tenant_id", SCOPE.tenant_id), user_id=_PERSON, **caller)
    content = encode({"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO, **body})
    return DOORS[door](build_service_layer(ports), operation_id, content, who, workspace=SCOPE.workspace_id)


def _order(world: World, **evidence: Any) -> dict[str, Any]:
    blueprint, qualification = qualify(world, world.new, **evidence)
    return {
        "deployment_id": DEPLOYMENT,
        "qualification_ref": qualification.artifact_ref().model_dump(mode="json"),
        "blueprint_ref": blueprint.artifact_ref().model_dump(mode="json"),
        "approval": approval_of(qualification).model_dump(mode="json"),
        "limits": limits().model_dump(mode="json"),
    }


def _start(world: World, event_id: str) -> Any:
    return starter(world).event(SCOPE, SCENARIO, DEPLOYMENT, event_type="invoice.received", event_id=event_id)


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_person_schedules_reads_and_stops_a_diagnosis(world: World, door: str) -> None:
    schedule = _call(world, door, "sfx.schedule_diagnosis", _order(world))["record"]
    assert _start(world, "e-1").status == "STARTED"

    read = _call(
        world, door, "sfx.read_version", {"artifact_id": schedule["artifact_id"], "version": schedule["version"]}
    )["record"]
    incident = _call(world, door, "sfx.stop_diagnosis", {"deployment_id": DEPLOYMENT})["record"]
    stopped = _call(
        world, door, "sfx.read_version", {"artifact_id": incident["artifact_id"], "version": incident["version"]}
    )["record"]

    assert read == schedule and stopped == incident
    assert schedule["created_by"]["principal_id"] == _PERSON
    assert world.board.holder(SCOPE, SCENARIO, DEPLOYMENT) == incident["incident_id"]


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_the_checks_of_the_service_hold_at_the_door(world: World, door: str) -> None:
    refused = _call(world, door, "sfx.schedule_diagnosis", _order(world, verdict="FAIL"))

    assert refused["sfx.error"]["code"] == "sfx.diagnosis.not_qualified", refused


@pytest.mark.parametrize("door", _DOOR_NAMES)
@pytest.mark.parametrize("operation_id", ["sfx.schedule_diagnosis", "sfx.stop_diagnosis"])
@pytest.mark.parametrize(
    ("caller", "codes"),
    [
        ({"auth_mode": "api_key"}, {"sfx.policy.authority_exceeded"}),
        ({"tenant_id": "tenant-other"}, {"sfx.policy.not_a_workspace_member", "sfx.policy.tenant_mismatch"}),
    ],
)
def test_a_key_and_another_tenant_are_refused(
    world: World, door: str, operation_id: str, caller: dict[str, Any], codes: set[str]
) -> None:
    body = _order(world) if operation_id == "sfx.schedule_diagnosis" else {"deployment_id": DEPLOYMENT}

    refused = _call(world, door, operation_id, body, **caller)

    assert refused["sfx.error"]["code"] in codes, refused
    assert world.board.holder(SCOPE, SCENARIO, DEPLOYMENT) is None


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_a_host_without_a_durable_stop_refuses(world: World, door: str) -> None:
    refused = _call(world, door, "sfx.stop_diagnosis", {"deployment_id": DEPLOYMENT}, bound=False)

    assert refused["sfx.error"]["code"] == "sfx.port.unbound", refused


def test_the_host_binds_a_stop_only_over_a_store_that_survives_a_restart(tmp_path: Path) -> None:
    environment = build_scenario_studio_manifest().environment
    assert environment is not None
    bootstrap_application_integration_catalog()
    built = build_host_resources(ScenarioStudioApplicationSettings(data_dir=str(tmp_path / "data")), environment)
    try:
        found = []
        for documents in (DurableStore(tmp_path / "documents.jsonl"), InMemoryDocumentStore()):
            jobs = JobResources(
                documents=documents,
                checkpoints=object(),  # type: ignore[arg-type]
                assignments=object(),  # type: ignore[arg-type]
                execution_links=object(),  # type: ignore[arg-type]
                retry_policy=RetryPolicy(
                    max_retries=0,
                    initial_backoff_seconds=0.0,
                    backoff_multiplier=1.0,
                    max_backoff_seconds=None,
                    jitter=False,
                    retry_on_lock_conflict=False,
                    retry_on_handler_exception=False,
                ),
            )
            ports = compose_ports(
                replace(built.resources, jobs=jobs), workspace_root=None, job_worker_principal_id=None
            )
            found.append(ports.suspensions is not None)
    finally:
        built.close()

    assert found == [True, False]


def _certify(world: World, package: Any) -> str:
    """A tested record of ``package`` and the binding of its certification approval."""
    _, tested = qualify(world, package, name="sandbox_tested")
    world.backend.bindings.create(
        CreateCollaborativeDecisionBindingCommand(
            tenant_id=SCOPE.tenant_id,
            workspace_id=SCOPE.workspace_id,
            binding_id="binding-certification",
            work_item_id=tested.work_item_id,
            work_artifact_version=WorkArtifactVersionRef(
                tenant_id=SCOPE.tenant_id,
                workspace_id=SCOPE.workspace_id,
                work_item_id=tested.work_item_id,
                work_artifact_id=tested.artifact_id,
                work_artifact_version_id=version_id(tested.artifact_id, tested.version),
            ),
            decision_proposal=proposal(SCOPE.tenant_id),
            created_by_principal_id="user-approver",
            created_at=at(0),
        )
    )
    return tested.canonical_digest


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_what_the_read_returns_schedules_the_diagnosis(world: World, door: str) -> None:
    digest = _certify(world, world.new)

    read = _call(world, door, "sfx.read_schedule_approval", {"deployment_id": DEPLOYMENT})["record"]
    order = {key: read[key] for key in ("deployment_id", "qualification_ref", "blueprint_ref", "approval")}
    schedule = _call(world, door, "sfx.schedule_diagnosis", {**order, "limits": limits().model_dump(mode="json")})

    assert read["approval"]["approved_artifact_digest"] == digest
    assert schedule["record"]["approval"] == read["approval"]


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_the_approval_of_another_version_is_not_returned(world: World, door: str) -> None:
    _certify(world, world.old)

    read = _call(world, door, "sfx.read_schedule_approval", {"deployment_id": DEPLOYMENT})["record"]

    assert (read["qualification_ref"], read["blueprint_ref"], read["approval"]) == (None, None, None)


@pytest.mark.parametrize("door", _DOOR_NAMES)
def test_another_tenant_does_not_read_the_approval(world: World, door: str) -> None:
    _certify(world, world.new)

    refused = _call(world, door, "sfx.read_schedule_approval", {"deployment_id": DEPLOYMENT}, tenant_id="tenant-other")

    assert refused["sfx.error"]["code"] in ("sfx.policy.not_a_workspace_member", "sfx.policy.tenant_mismatch")
