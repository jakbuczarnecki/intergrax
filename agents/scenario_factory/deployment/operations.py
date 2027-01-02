# © Artur Czarnecki. All rights reserved.

"""The doors of deploying, the kill switch and its incident (SFP-S11-05, SFP-S16-02, SFP-S13-01).

Anyone who may write can suspend or assess, also an automatic actor, and nothing is asked in
advance: the returned incident record names the dependent scenarios that the stop hits. Only a
person with an identity-provider identity resumes. The incident is read with ``sfx.read_version``.

Deploying is a person's act that consumes an admission decision through ``AdmissionGate``; it issues
and changes none.
"""

from __future__ import annotations

from typing import Final

from ..contracts import PackageIdentity, ScenarioApprovalRef
from ..contracts.base import ArrayOf, Identifier
from ..measurement.service import current_plan
from ..services import commands as c
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.support import actor_of, command_operation, human_approver, record_result, scope_of
from .contracts import DeploymentEnvironment, RollbackTarget, StartPlan
from .incident_contracts import IncidentEvidence
from .service import DeploymentOrder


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


class DeployCommand(c.ScenarioCommand):
    deployment_id: Identifier
    environment_class: DeploymentEnvironment
    package: PackageIdentity
    #: The admission decision, issued by its owner, that names this package.
    decision_id: Identifier
    rollback: RollbackTarget
    start: StartPlan
    #: The person's approval of the current measurement plan.
    plan_approval: ScenarioApprovalRef | None = None


def _deploy(ports: SfxPorts, command: DeployCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    deployments = bound(ports.deployments, "deployments")
    plan = current_plan(bound(ports.records, "records"), scope, command.scenario_id)
    order = DeploymentOrder(
        scenario_id=command.scenario_id,
        work_item_id=plan.work_item_id,
        deployment_id=command.deployment_id,
        environment_class=command.environment_class,
        package=command.package,
        decision_id=command.decision_id,
        rollback=command.rollback,
        start=command.start,
        plan_approval=command.plan_approval,
    )
    record, composed = deployments.deploy(scope, order, deployed_by=actor_of(context))
    # Composing proved the package loads; the worker composes its own runtime at every start.
    composed.runtime.close()
    return record_result("sfx.deploy", record)


DEPLOYMENT_OPERATIONS: Final = (
    command_operation("sfx.deploy", "L2", DeployCommand, _deploy),
    command_operation("sfx.deployment_suspend", "L1", SuspendCommand, _suspend),
    command_operation("sfx.incident_assess", "L1", AssessIncidentCommand, _assess),
    command_operation("sfx.deployment_resume", "L2", ResumeCommand, _resume),
)
