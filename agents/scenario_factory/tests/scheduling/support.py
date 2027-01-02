# © Artur Czarnecki. All rights reserved.

"""A deployed diagnostic version with its qualification. ``CoveringApprovals`` checks the digest view only."""

from __future__ import annotations

from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint.approval import require_covering_approval
from agents.scenario_factory.deployment import DeploymentStarter
from agents.scenario_factory.persistence.scope import sfx_artifact_id
from agents.scenario_factory.scheduling import (
    DiagnosisLimits,
    DiagnosisSchedule,
    DiagnosisScheduleService,
    ScheduleOrder,
    diagnosis_starter,
)
from agents.scenario_factory.tests.deployment.stop_support import incidents
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, WORK_ITEM, at
from agents.scenario_factory.tests.ref1_fixtures import payloads


class CoveringApprovals:
    """No approval authority: it applies the platform-independent cover check of the approval module."""

    def require_valid(self, approval: Any, artifact: Any, *, approval_kind: Any, contributors: Any) -> None:
        require_covering_approval(approval, artifact, approval_kind=approval_kind)


def limits(**changes: Any) -> DiagnosisLimits:
    fields: dict[str, Any] = {
        "max_starts": 100,
        "window_seconds": 86_400,
        "cost_per_start_minor_units": 10,
        "cost_budget_minor_units": 10_000,
        "currency": "EUR",
    }
    return DiagnosisLimits.model_validate({**fields, **changes})


def _publish(world: World, record_type: type[Any], kind: str, name: str, **changes: Any) -> Any:
    artifact_id = sfx_artifact_id(SCENARIO, kind, name)
    records = world.backend.records
    record = record_type.sealed(
        **{
            **payloads()[record_type],
            "tenant_id": SCOPE.tenant_id,
            "workspace_id": SCOPE.workspace_id,
            "work_item_id": WORK_ITEM,
            "scenario_id": SCENARIO,
            "artifact_id": artifact_id,
            "version": records.current_version_number(SCOPE, artifact_id) + 1,
            **changes,
        }
    )
    records.append_envelope(SCOPE, record)
    return record


def qualify(
    world: World,
    package: c.PackageIdentity,
    *,
    scenario_type: str | None = "diagnostic",
    verdict: str = "PASS",
    name: str = "diagnosis",
) -> tuple[c.ScenarioBlueprint, c.ScenarioQualificationRecord]:
    blueprint = _publish(world, c.ScenarioBlueprint, "blueprint", name, scenario_type=scenario_type)
    qualification = _publish(
        world,
        c.ScenarioQualificationRecord,
        "qualification",
        name,
        package=package,
        blueprint_digest=blueprint.canonical_digest,
        verdict=verdict,
    )
    return blueprint, qualification


def approval_of(record: c.ScenarioQualificationRecord) -> c.ScenarioApprovalRef:
    return c.ScenarioApprovalRef.sealed(
        tenant_id=record.tenant_id,
        workspace_id=record.workspace_id,
        work_item_id=record.work_item_id,
        binding_id="binding-double",
        approval_kind="SANDBOX_CERTIFICATION",
        work_artifact_version_ref=c.WorkArtifactVersionLocator(
            work_artifact_id=record.artifact_id, work_artifact_version_id=f"{record.artifact_id}:v{record.version}"
        ),
        approved_artifact_digest=record.canonical_digest,
        decision_proposal_ref=c.DecisionProposalLocator(decision_id="d-1", lineage_version="1", branch_id="main"),
        approver=c.HumanApprover(principal_id="user-approver", actor_kind="HUMAN"),
        created_at="2027-03-01T00:00:00+00:00",
    )


def schedules(world: World) -> DiagnosisScheduleService:
    return DiagnosisScheduleService(
        records=world.backend.records, approvals=CoveringApprovals(), incidents=incidents(world)
    )


def order(
    blueprint: c.ScenarioBlueprint, qualification: c.ScenarioQualificationRecord, **changes: Any
) -> ScheduleOrder:
    fields: dict[str, Any] = {
        "scenario_id": SCENARIO,
        "deployment_id": DEPLOYMENT,
        "qualification_ref": qualification.artifact_ref(),
        "blueprint_ref": blueprint.artifact_ref(),
        "approval": approval_of(qualification),
        "limits": limits(),
    }
    return ScheduleOrder(**{**fields, **changes})


def schedule(world: World, **changes: Any) -> DiagnosisSchedule:
    """Qualify and approve the deployed version, then schedule it."""
    blueprint, qualification = qualify(world, world.new)
    return schedules(world).schedule(SCOPE, order(blueprint, qualification, **changes), scheduled_by=PERSON, at=at(1))


def starter(world: World) -> DeploymentStarter:
    return diagnosis_starter(
        schedules=schedules(world),
        records=world.backend.records,
        gate=world.gate,
        store=world.documents,
        queue=world.queue,
        board=world.board,
        clock=world.clock,
    )
