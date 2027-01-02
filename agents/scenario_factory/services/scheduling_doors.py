# © Artur Czarnecki. All rights reserved.

"""Doors of a scheduled diagnosis: schedule a deployed version, stop it (SFP-S13-01 over SFP-S8, S11-05).

``require_approved`` stays internal: the platform asks it before every start, no caller does.
The schedule and the incident are read with ``sfx.read_version``.
"""

from __future__ import annotations

from ..contracts import Identifier, ScenarioApprovalRef
from ..contracts.base import ArtifactVersionRef
from ..deployment.incident import IncidentService
from ..scheduling.contracts import DiagnosisLimits
from ..scheduling.service import DiagnosisScheduleService, ScheduleOrder
from . import commands as c
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .support import Operation, actor_of, command_operation, human_approver, record_result, scope_of


class ScheduleDiagnosisCommand(c.ScenarioCommand):
    deployment_id: Identifier
    qualification_ref: ArtifactVersionRef
    blueprint_ref: ArtifactVersionRef
    #: The ``SANDBOX_CERTIFICATION`` approval of that qualification; verified, not trusted.
    approval: ScenarioApprovalRef
    limits: DiagnosisLimits


class StopDiagnosisCommand(c.ScenarioCommand):
    deployment_id: Identifier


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
)
