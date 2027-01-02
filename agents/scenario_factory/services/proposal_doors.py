# © Artur Czarnecki. All rights reserved.

"""Doors of the proposal package: compose, read, approve and export it (SFP-S13-01 over SFP-S8-08)."""

from __future__ import annotations

from ..blueprint.errors import ApprovalError
from ..contracts import Identifier, SfxContractModel
from ..contracts.base import ArrayOf, Digest
from ..discovery.finding_service import DiagnosticFindingService
from ..persistence import SfxScope, sfx_artifact_id
from ..persistence.scope import PROPOSAL_PACKAGE_KIND
from ..proposal.approval import ProposalApprovalService
from ..proposal.contracts import ProposalApprovalRef, ProposalPackage
from ..proposal.export import ProposalExportService
from ..proposal.service import ProposalPackageService
from . import commands as c
from .approvals import recorded_approval_refs
from .case_inputs import ReleasedFixtures
from .errors import SfxError
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .reads import bindings_of
from .support import Operation, actor_of, command_operation, human_approver, record_result, scope_of, view_result


class ComposeProposalCommand(c.ScenarioCommand):
    work_item_id: Identifier
    #: The diagnostic run whose findings are shown; ``None``: the package says there are none.
    run_id: Identifier | None = None


class ApproveProposalCommand(c.ScenarioCommand):
    #: The digest of the package the person reviewed.
    reviewed_digest: Digest
    reason: c.Reason


class ExportProposalCommand(c.ScenarioCommand):
    approval: ProposalApprovalRef


class ExportedFile(SfxContractModel):
    name: str
    content: str


class ProposalView(SfxContractModel):
    schema_version: str = "sfx.proposal_view.v1"
    package: ProposalPackage
    #: The recorded approval of exactly this package; ``None``: none verifies in this host.
    approval: ProposalApprovalRef | None


class ProposalExportView(SfxContractModel):
    schema_version: str = "sfx.proposal_export_view.v1"
    package: ProposalPackage
    approval: ProposalApprovalRef
    files: ArrayOf[ExportedFile]


def _packages(ports: SfxPorts) -> ProposalPackageService:
    records = bound(ports.records, "records")
    inputs = ReleasedFixtures(records, bound(ports.content_store, "content store"))
    return ProposalPackageService(records=records, findings=DiagnosticFindingService(records=records, inputs=inputs))


def _exports(ports: SfxPorts, approvals: ProposalApprovalService) -> ProposalExportService:
    return ProposalExportService(
        records=bound(ports.records, "records"), packages=_packages(ports), approvals=approvals
    )


def _current(ports: SfxPorts, scope: SfxScope, scenario_id: str) -> ProposalPackage:
    artifact_id = sfx_artifact_id(scenario_id, PROPOSAL_PACKAGE_KIND)
    package = bound(ports.records, "records").current(scope, artifact_id, ProposalPackage)
    if package is None:
        raise SfxError("sfx.persistence.not_found", "the scenario has no proposal package; compose one first")
    return package


def _compose(ports: SfxPorts, command: ComposeProposalCommand, context: SfxRequestContext) -> SfxResult:
    package = _packages(ports).compose(
        scope_of(context, command.workspace_id),
        scenario_id=command.scenario_id,
        work_item_id=command.work_item_id,
        run_id=command.run_id,
        created_by=actor_of(context),
        created_at=ports.clock(),
    )
    return record_result("sfx.compose_proposal", package)


def _read(ports: SfxPorts, command: c.ScenarioCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    package = _current(ports, scope, command.scenario_id)
    view = ProposalView(package=package, approval=_recorded_approval(ports, scope, package))
    return view_result("sfx.read_proposal", view.schema_version, view)


def _recorded_approval(ports: SfxPorts, scope: SfxScope, package: ProposalPackage) -> ProposalApprovalRef | None:
    """Export checks the authors of the sources again; the binding exists only if they were checked."""
    approvals = ports.proposal_approvals
    if approvals is None or ports.decision_bindings is None:
        return None
    bindings = bindings_of(ports, scope, package.work_item_id)
    for approval in recorded_approval_refs(ProposalApprovalRef, "PROPOSAL_EXPORT", package, bindings):
        try:
            approvals.require_proposal_approval(approval, package, ())
        except ApprovalError:
            continue
        return approval
    return None


def _approve(ports: SfxPorts, command: ApproveProposalCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    exports = _exports(ports, bound(ports.proposal_approvals, "proposal approvals"))
    approval = exports.approve(
        scope,
        package=_current(ports, scope, command.scenario_id),
        reviewed_digest=command.reviewed_digest,
        approver=evidence,
        principal=principal,
        reason=command.reason,
    )
    return record_result("sfx.approve_proposal", approval)


def _export(ports: SfxPorts, command: ExportProposalCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    exports = _exports(ports, bound(ports.proposal_approvals, "proposal approvals"))
    exported = exports.export(scope, package=_current(ports, scope, command.scenario_id), approval=command.approval)
    view = ProposalExportView(
        package=exported.package,
        approval=exported.approval,
        files=tuple(ExportedFile(name=name, content=content.decode("utf-8")) for name, content in exported.files),
    )
    return view_result("sfx.export_proposal", view.schema_version, view)


PROPOSAL_OPERATIONS: tuple[Operation, ...] = (
    command_operation("sfx.compose_proposal", "L1", ComposeProposalCommand, _compose),
    command_operation("sfx.read_proposal", "L0", c.ScenarioCommand, _read, writes=False),
    command_operation("sfx.approve_proposal", "L2", ApproveProposalCommand, _approve),
    command_operation("sfx.export_proposal", "L2", ExportProposalCommand, _export, writes=False),
)
