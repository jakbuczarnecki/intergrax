# © Artur Czarnecki. All rights reserved.

"""The doors of the scenario register and of integration reuse (SFP-S13-01, SFP-S16-01).

Reading is paged by scenario. A person approves a declared use; whoever declared it never does.
"""

from __future__ import annotations

from typing import Final

from intergrax.contracts.collaborative_work import WorkArtifactVersionRef

from ..blueprint.errors import ApprovalError
from ..contracts import PrincipalRef, SfxContractModel
from ..contracts.base import ArrayOf, ArtifactVersionRef, Digest, Identifier, NonEmptyArrayOf
from ..execution.connection_records import DataOrigin
from ..persistence import SfxArtifactStore
from ..services import commands as c
from ..services.errors import SfxError
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.reads import DEFAULT_PAGE, PageLimit, page_of
from ..services.support import (
    actor_of,
    command_operation,
    human_approver,
    record_result,
    scope_of,
    stored_record,
    view_result,
)
from .approval import IntegrationUseApprovalService, use_approval_artifact_id
from .build import ScenarioRegisterBuilder
from .contracts import (
    IntegrationUse,
    IntegrationUseApproval,
    RegisteredScenario,
    RegisterGap,
)
from .owners import declare_owner
from .reuse import IntegrationReuse, ReuseOrder, use_artifact_id


class RegisterQuery(c.Command):
    after_scenario_id: Identifier | None = None
    limit: PageLimit = DEFAULT_PAGE


class DeclareOwnerCommand(c.ScenarioCommand):
    work_item_id: Identifier
    #: The person at the customer.
    customer_owner_id: Identifier


class DeclareUseCommand(c.ScenarioCommand):
    work_item_id: Identifier
    inventory_ref: ArtifactVersionRef
    source_scenario_id: Identifier
    qualification_ref: ArtifactVersionRef
    system_id: Identifier
    operation_ids: NonEmptyArrayOf[Identifier]
    data_origin: DataOrigin


class ReadUseCommand(c.ScenarioCommand):
    system_id: Identifier
    source_scenario_id: Identifier


class ApproveUseCommand(c.ScenarioCommand):
    use_ref: ArtifactVersionRef
    #: The digest the person reviewed.
    reviewed_digest: Digest
    reason: c.Reason


class RegisterPageView(SfxContractModel):
    workspace_id: Identifier
    #: Of the whole register, not of this page.
    complete: bool
    scenarios: ArrayOf[RegisteredScenario]
    gaps: ArrayOf[RegisterGap]
    next_after_scenario_id: Identifier | None


class IntegrationUseView(SfxContractModel):
    use: IntegrationUse
    approval: IntegrationUseApproval | None
    #: A stored person's decision covers exactly this version of the use.
    approved: bool


def _approvals(ports: SfxPorts) -> IntegrationUseApprovalService:
    return bound(ports.use_approvals, "integration use approvals")


def _records(ports: SfxPorts) -> SfxArtifactStore:
    return bound(ports.records, "records")


def _read(ports: SfxPorts, command: RegisterQuery, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    register = ScenarioRegisterBuilder(
        records=_records(ports), connections=bound(ports.connections, "connections"), approvals=_approvals(ports)
    ).build(scope)
    after = command.after_scenario_id or ""
    ids = sorted({item.scenario_id for item in register.scenarios} | {gap.scenario_id for gap in register.gaps})
    page, last = page_of([item for item in ids if item > after], command.limit)
    view = RegisterPageView(
        workspace_id=scope.workspace_id,
        complete=register.complete,
        scenarios=tuple(item for item in register.scenarios if item.scenario_id in page),
        gaps=tuple(gap for gap in register.gaps if gap.scenario_id in page),
        next_after_scenario_id=last,
    )
    return view_result("sfx.register_read", "sfx.register_page_view.v1", view)


def _declare_owner(ports: SfxPorts, command: DeclareOwnerCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    record = declare_owner(
        _records(ports),
        scope,
        scenario_id=command.scenario_id,
        work_item_id=command.work_item_id,
        customer_owner=PrincipalRef(principal_id=command.customer_owner_id, actor_kind="HUMAN"),
        actor=actor_of(context),
        at=ports.clock(),
    )
    return record_result("sfx.register_declare_owner", record)


def _declare_use(ports: SfxPorts, command: DeclareUseCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    reuse = IntegrationReuse(
        records=_records(ports), connections=bound(ports.connections, "connections"), approvals=_approvals(ports)
    )
    order = ReuseOrder(
        scenario_id=command.scenario_id,
        work_item_id=command.work_item_id,
        inventory_ref=command.inventory_ref,
        source_scenario_id=command.source_scenario_id,
        qualification_ref=command.qualification_ref,
        system_id=command.system_id,
        operation_ids=tuple(command.operation_ids),
        data_origin=command.data_origin,
    )
    use = reuse.declare(scope, order, actor=actor_of(context), at=ports.clock())
    return record_result("sfx.register_declare_use", use)


def _read_use(ports: SfxPorts, command: ReadUseCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    records = _records(ports)
    artifact_id = use_artifact_id(command.scenario_id, command.system_id, command.source_scenario_id)
    use = records.current(scope, artifact_id, IntegrationUse)
    if use is None:
        raise SfxError("sfx.persistence.not_found", "this scenario declared no such use; declare it first")
    approval = records.current(scope, use_approval_artifact_id(use), IntegrationUseApproval)
    approved = False
    if approval is not None:
        try:
            _approvals(ports).require_use_approval(approval, use)
            approved = True
        except ApprovalError:
            approved = False
    view = IntegrationUseView(use=use, approval=approval, approved=approved)
    return view_result("sfx.register_read_use", "sfx.integration_use_view.v1", view)


def _approve_use(ports: SfxPorts, command: ApproveUseCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    records = _records(ports)
    use = stored_record(records, scope, command.scenario_id, command.use_ref, IntegrationUse)
    stored = records.require_reference(scope, command.scenario_id, command.use_ref)
    approval = _approvals(ports).approve_use(
        records=records,
        use=use,
        reviewed_digest=command.reviewed_digest,
        version_ref=WorkArtifactVersionRef(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=stored.work_item_id,
            work_artifact_id=stored.work_artifact_id,
            work_artifact_version_id=stored.work_artifact_version_id,
        ),
        approver=evidence,
        principal=principal,
        at=ports.clock(),
        reason=command.reason,
    )
    return record_result("sfx.register_approve_use", approval)


REGISTER_OPERATIONS: Final = (
    command_operation("sfx.register_read", "L0", RegisterQuery, _read, writes=False),
    command_operation("sfx.register_declare_owner", "L1", DeclareOwnerCommand, _declare_owner),
    command_operation("sfx.register_declare_use", "L1", DeclareUseCommand, _declare_use),
    command_operation("sfx.register_read_use", "L0", ReadUseCommand, _read_use, writes=False),
    command_operation("sfx.register_approve_use", "L2", ApproveUseCommand, _approve_use),
)
