# © Artur Czarnecki. All rights reserved.

"""Doors of a scheduled diagnosis: schedule a deployed version, stop it (SFP-S13-01 over SFP-S8, S11-05).

``require_approved`` stays internal: the platform asks it before every start, no caller does.
The schedule and the incident are read with ``sfx.read_version``; what a person needs to schedule after
a reload is read with ``sfx.read_schedule_approval``.
"""

from __future__ import annotations

from typing import Literal

from ..blueprint.errors import ApprovalError
from ..contracts import (
    Identifier,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    ScenarioQualificationRecord,
    SfxContractModel,
)
from ..contracts.base import ArtifactVersionRef, PackageIdentity
from ..deployment.incident import IncidentService
from ..deployment.service import read_deployment
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..scheduling.contracts import DiagnosisLimits
from ..scheduling.service import DiagnosisScheduleService, ScheduleOrder
from . import commands as c
from .approvals import recorded_approval_refs
from .certification import QUALIFICATION_KIND
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .reads import bindings_of
from .support import (
    Operation,
    actor_of,
    command_operation,
    human_approver,
    record_result,
    scope_of,
    view_result,
)


class ScheduleDiagnosisCommand(c.ScenarioCommand):
    deployment_id: Identifier
    qualification_ref: ArtifactVersionRef
    blueprint_ref: ArtifactVersionRef
    #: The ``SANDBOX_CERTIFICATION`` approval of that qualification; verified, not trusted.
    approval: ScenarioApprovalRef
    limits: DiagnosisLimits


class StopDiagnosisCommand(c.ScenarioCommand):
    deployment_id: Identifier


class ReadScheduleApprovalCommand(c.ScenarioCommand):
    deployment_id: Identifier


class ScheduleApprovalView(SfxContractModel):
    """What ``sfx.schedule_diagnosis`` takes for the version the deployment runs; ``None``: not recorded."""

    schema_version: Literal["sfx.schedule_approval.v1"] = "sfx.schedule_approval.v1"
    deployment_id: Identifier
    package: PackageIdentity
    #: The tested record of exactly this package, which the certification approval binds.
    qualification_ref: ArtifactVersionRef | None
    blueprint_ref: ArtifactVersionRef | None
    #: The ``SANDBOX_CERTIFICATION`` approval that verifies for that exact version.
    approval: ScenarioApprovalRef | None


def _read_approval(ports: SfxPorts, command: ReadScheduleApprovalCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = bound(ports.records, "records")
    deployment = read_deployment(records, scope, command.scenario_id, command.deployment_id)
    artifact_id = sfx_artifact_id(command.scenario_id, QUALIFICATION_KIND, "sandbox_tested")
    qualification = records.current(scope, artifact_id, ScenarioQualificationRecord)
    if qualification is not None and (qualification.package, qualification.verdict) != (deployment.package, "PASS"):
        qualification = None
    blueprint_ref = approval = None
    if qualification is not None:
        blueprint_ref = _blueprint_of(records, scope, command.scenario_id, qualification.blueprint_digest)
        approval = _approval_of(ports, scope, qualification)
    view = ScheduleApprovalView(
        deployment_id=deployment.deployment_id,
        package=deployment.package,
        qualification_ref=None if qualification is None else qualification.artifact_ref(),
        blueprint_ref=blueprint_ref,
        approval=approval,
    )
    return view_result("sfx.read_schedule_approval", view.schema_version, view)


def _blueprint_of(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, digest: str
) -> ArtifactVersionRef | None:
    for artifact_id in records.scenario_artifact_ids(scope, scenario_id):
        if artifact_id.split(":")[2] != "blueprint":
            continue
        for blueprint in records.history(scope, artifact_id, ScenarioBlueprint):
            if blueprint.canonical_digest == digest:
                return blueprint.artifact_ref()
    return None


def _approval_of(
    ports: SfxPorts, scope: SfxScope, qualification: ScenarioQualificationRecord
) -> ScenarioApprovalRef | None:
    """The same check ``sfx.schedule_diagnosis`` makes; an approval that does not pass it is not returned."""
    approvals = ports.approvals
    if approvals is None or ports.decision_bindings is None:
        return None
    bindings = bindings_of(ports, scope, qualification.work_item_id)
    for approval in recorded_approval_refs(ScenarioApprovalRef, "SANDBOX_CERTIFICATION", qualification, bindings):
        try:
            approvals.require_valid(
                approval,
                qualification,
                approval_kind="SANDBOX_CERTIFICATION",
                contributors=(qualification.implementer,),
            )
        except ApprovalError:
            continue
        return approval
    return None


def _schedules(ports: SfxPorts) -> DiagnosisScheduleService:
    records = bound(ports.records, "records")
    incidents = IncidentService(records=records, board=bound(ports.suspensions, "suspensions"), clock=ports.clock)
    return DiagnosisScheduleService(records=records, approvals=bound(ports.approvals, "approvals"), incidents=incidents)


def _schedule(ports: SfxPorts, command: ScheduleDiagnosisCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    order = ScheduleOrder(
        scenario_id=command.scenario_id,
        deployment_id=command.deployment_id,
        qualification_ref=command.qualification_ref,
        blueprint_ref=command.blueprint_ref,
        approval=command.approval,
        limits=command.limits,
    )
    schedule = _schedules(ports).schedule(scope, order, scheduled_by=actor_of(context), at=ports.clock())
    return record_result("sfx.schedule_diagnosis", schedule)


def _stop(ports: SfxPorts, command: StopDiagnosisCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    incident = _schedules(ports).stop(scope, command.scenario_id, command.deployment_id, stopped_by=actor_of(context))
    return record_result("sfx.stop_diagnosis", incident)


SCHEDULING_OPERATIONS: tuple[Operation, ...] = (
    command_operation("sfx.schedule_diagnosis", "L2", ScheduleDiagnosisCommand, _schedule),
    command_operation("sfx.stop_diagnosis", "L2", StopDiagnosisCommand, _stop),
    command_operation("sfx.read_schedule_approval", "L0", ReadScheduleApprovalCommand, _read_approval, writes=False),
)
