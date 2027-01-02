# © Artur Czarnecki. All rights reserved.

"""The doors of the kill switch and its incident (SFP-S11-05, SFP-S16-02, SFP-S13-01).

Anyone who may write can suspend or assess, also an automatic actor, and nothing is asked in
advance: the returned incident record names the dependent scenarios that the stop hits. Only a
person with an identity-provider identity resumes. The incident is read with ``sfx.read_version``.
"""

from __future__ import annotations

from typing import Final

from ..contracts.base import ArrayOf, Identifier
from ..services import commands as c
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.support import actor_of, command_operation, human_approver, record_result, scope_of
from .incident_contracts import IncidentEvidence


class SuspendCommand(c.ScenarioCommand):
    deployment_id: Identifier
    cause_code: Identifier


def _suspend(ports: SfxPorts, command: SuspendCommand, context: SfxRequestContext) -> SfxResult:
    incident = bound(ports.incidents, "incidents").suspend(
        scope_of(context, command.workspace_id),
        command.scenario_id,
        command.deployment_id,
        cause_code=command.cause_code,
        suspended_by=actor_of(context),
    )
    return record_result("sfx.deployment_suspend", incident)


class AssessIncidentCommand(c.ScenarioCommand):
    incident_id: Identifier
    evidence: ArrayOf[IncidentEvidence] = ()


class ResumeCommand(c.ScenarioCommand):
    deployment_id: Identifier
    reason_code: Identifier


def _assess(ports: SfxPorts, command: AssessIncidentCommand, context: SfxRequestContext) -> SfxResult:
    incident = bound(ports.incidents, "incidents").assess(
        scope_of(context, command.workspace_id),
        command.scenario_id,
        command.incident_id,
        assessed_by=actor_of(context),
        evidence=command.evidence,
    )
    return record_result("sfx.incident_assess", incident)


def _resume(ports: SfxPorts, command: ResumeCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    incident = bound(ports.incidents, "incidents").resume(
        scope,
        command.scenario_id,
        command.deployment_id,
        resumed_by=actor_of(context),
        reason_code=command.reason_code,
    )
    return record_result("sfx.deployment_resume", incident)


DEPLOYMENT_OPERATIONS: Final = (
    command_operation("sfx.deployment_suspend", "L1", SuspendCommand, _suspend),
    command_operation("sfx.incident_assess", "L1", AssessIncidentCommand, _assess),
    command_operation("sfx.deployment_resume", "L2", ResumeCommand, _resume),
)
