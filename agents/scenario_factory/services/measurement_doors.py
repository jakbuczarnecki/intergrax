# © Artur Czarnecki. All rights reserved.

"""Doors of the measurement plan: state, change, read and approve it (SFP-S13-01 over SFP-S8).

The launch gate stays internal: a launch calls it, no caller asks for it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated

from intergrax.contracts.collaborative_work import WorkArtifactVersionRef
from pydantic import Field

from ..blueprint.errors import ApprovalError
from ..contracts import Identifier, ScenarioApprovalRef, SfxContractModel
from ..contracts.base import ArrayOf, Digest
from ..measurement.contracts import MeasurementPlan, PlanTerms
from ..measurement.service import PLAN_APPROVAL_KIND, MeasurementPlanService, PlanVersionView, current_plan
from ..persistence import SfxScope
from ..persistence.artifacts import version_id
from . import commands as c
from .approvals import recorded_approval_refs
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .reads import bindings_of
from .support import Operation, actor_of, command_operation, human_approver, record_result, scope_of, view_result


class ProposeMeasurementPlanCommand(c.ScenarioCommand):
    work_item_id: Identifier
    terms: PlanTerms


class ChangeMeasurementPlanCommand(c.ScenarioCommand):
    terms: PlanTerms
    reason: c.Reason


class ReadMeasurementPlansCommand(c.ScenarioCommand):
    #: Approvals the caller holds; a version one of them covers is shown with it.
    approvals: ArrayOf[ScenarioApprovalRef] = ()
    after_version: Annotated[int, Field(ge=0)] = 0
    limit: Annotated[int, Field(ge=1, le=100)] = 50


class ApproveMeasurementPlanCommand(c.ScenarioCommand):
    #: The digest of the plan version the person reviewed.
    reviewed_digest: Digest
    reason: c.Reason


class PlanVersionEntry(SfxContractModel):
    plan: MeasurementPlan
    approval: ScenarioApprovalRef | None


class MeasurementPlanPageView(SfxContractModel):
    schema_version: str = "sfx.measurement_plan_page.v1"
    entries: ArrayOf[PlanVersionEntry]
    next_after_version: int | None


def _plans(ports: SfxPorts) -> MeasurementPlanService:
    return MeasurementPlanService(records=bound(ports.records, "records"), clock=ports.clock)


def _propose(ports: SfxPorts, command: ProposeMeasurementPlanCommand, context: SfxRequestContext) -> SfxResult:
    plan = _plans(ports).propose(
        scope_of(context, command.workspace_id),
        work_item_id=command.work_item_id,
        scenario_id=command.scenario_id,
        terms=command.terms,
        created_by=actor_of(context),
    )
    return record_result("sfx.propose_measurement_plan", plan)


def _change(ports: SfxPorts, command: ChangeMeasurementPlanCommand, context: SfxRequestContext) -> SfxResult:
    plan = _plans(ports).change(
        scope_of(context, command.workspace_id),
        scenario_id=command.scenario_id,
        terms=command.terms,
        reason=command.reason,
        created_by=actor_of(context),
    )
    return record_result("sfx.change_measurement_plan", plan)


def _recorded_approvals(
    ports: SfxPorts, scope: SfxScope, versions: Sequence[PlanVersionView]
) -> tuple[ScenarioApprovalRef, ...]:
    approvals = ports.approvals
    if approvals is None or ports.decision_bindings is None or not versions:
        return ()
    bindings = bindings_of(ports, scope, versions[0].plan.work_item_id)
    found: list[ScenarioApprovalRef] = []
    for item in versions:
        for approval in recorded_approval_refs(ScenarioApprovalRef, PLAN_APPROVAL_KIND, item.plan, bindings):
            try:
                approvals.require_valid(approval, item.plan, approval_kind=PLAN_APPROVAL_KIND, contributors=())
            except ApprovalError:
                continue
            found.append(approval)
            break
    return tuple(found)


def _read(ports: SfxPorts, command: ReadMeasurementPlansCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    plans = _plans(ports)
    recorded = _recorded_approvals(ports, scope, plans.history(scope, command.scenario_id, ()))
    # A recorded approval wins over one the caller holds for the same version.
    versions = plans.history(scope, command.scenario_id, (*command.approvals, *recorded))
    later = [item for item in versions if item.plan.version > command.after_version]
    page = later[: command.limit]
    view = MeasurementPlanPageView(
        entries=tuple(PlanVersionEntry(plan=item.plan, approval=item.approval) for item in page),
        next_after_version=page[-1].plan.version if len(later) > len(page) else None,
    )
    return view_result("sfx.read_measurement_plans", view.schema_version, view)


def _approve(ports: SfxPorts, command: ApproveMeasurementPlanCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    plan = current_plan(bound(ports.records, "records"), scope, command.scenario_id)
    approval = bound(ports.approvals, "approvals").approve(
        approval_kind=PLAN_APPROVAL_KIND,
        artifact=plan,
        reviewed_digest=command.reviewed_digest,
        version_ref=WorkArtifactVersionRef(
            tenant_id=plan.tenant_id,
            workspace_id=plan.workspace_id,
            work_item_id=plan.work_item_id,
            work_artifact_id=plan.artifact_id,
            work_artifact_version_id=version_id(plan.artifact_id, plan.version),
        ),
        approver=evidence,
        principal=principal,
        contributors=(),
        reason=command.reason,
    )
    return record_result("sfx.approve_measurement_plan", approval)


MEASUREMENT_OPERATIONS: tuple[Operation, ...] = (
    command_operation("sfx.propose_measurement_plan", "L1", ProposeMeasurementPlanCommand, _propose),
    command_operation("sfx.change_measurement_plan", "L1", ChangeMeasurementPlanCommand, _change),
    command_operation("sfx.read_measurement_plans", "L0", ReadMeasurementPlansCommand, _read, writes=False),
    command_operation("sfx.approve_measurement_plan", "L2", ApproveMeasurementPlanCommand, _approve),
)
