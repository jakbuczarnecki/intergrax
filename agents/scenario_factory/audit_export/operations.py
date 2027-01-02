# © Artur Czarnecki. All rights reserved.

"""Doors of the audit export (SFP-S11-08).

Bound only where the host composes a write ledger: without one, writes with an unknown outcome
would be missing from the export without a word.
"""

from __future__ import annotations

import base64
from typing import Annotated, Final

from intergrax.contracts.collaborative_work import WorkspaceMembershipRole

from ..contracts import Digest, Identifier
from ..contracts.base import ArrayOf, SfxContractModel, bounded, sorted_set
from ..metering.contracts import MeteredPeriod
from ..services.access import require_in_every
from ..services.commands import Command, Reason
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.support import (
    Operation,
    actor_of,
    command_operation,
    human_approver,
    record_result,
    scope_of,
    view_result,
)
from .records import AuditExportApprovalRef, CustomerAuditManifest
from .service import AuditExportService

PACKAGE_SCHEMA: Final = "sfx.audit_export_package.v1"
#: An observer reads one workspace; an export that gathers several is for those who work in each.
_WORKERS: Final = frozenset({WorkspaceMembershipRole.ADMIN, WorkspaceMembershipRole.MEMBER})


class PrepareAuditExportCommand(Command):
    period: MeteredPeriod
    #: Further workspaces of the same customer; the one of the command is always covered.
    workspace_ids: Annotated[ArrayOf[Identifier], sorted_set()] = ()


class ApproveAuditExportCommand(Command):
    manifest: CustomerAuditManifest
    #: The digest of the manifest the person reviewed.
    reviewed_digest: Digest
    reason: Reason


class AuditExportPackageCommand(Command):
    manifest: CustomerAuditManifest
    approval: AuditExportApprovalRef


class AuditFileView(SfxContractModel):
    path: Annotated[str, bounded(256)]
    content_base64: str


class AuditExportPackageView(SfxContractModel):
    schema_version: str = PACKAGE_SCHEMA
    manifest: CustomerAuditManifest
    approval: AuditExportApprovalRef
    package_files: ArrayOf[AuditFileView]


def _service(ports: SfxPorts) -> AuditExportService:
    return bound(ports.audit_export, "audit export (it needs a durable write ledger)")


def _prepare(ports: SfxPorts, command: PrepareAuditExportCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    require_in_every(ports, context, command.workspace_ids, _WORKERS)
    manifest = _service(ports).prepare(
        scope, period=command.period, prepared_by=actor_of(context), workspace_ids=command.workspace_ids
    )
    return record_result("sfx.audit_export_prepare", manifest)


def _approve(ports: SfxPorts, command: ApproveAuditExportCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    require_in_every(ports, context, command.manifest.workspace_ids, _WORKERS)
    approval = _service(ports).approve(
        scope,
        manifest=command.manifest,
        reviewed_digest=command.reviewed_digest,
        approver=evidence,
        principal=principal,
        reason=command.reason,
    )
    return record_result("sfx.audit_export_approve", approval)


def _package(ports: SfxPorts, command: AuditExportPackageCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    require_in_every(ports, context, command.manifest.workspace_ids, _WORKERS)
    exported = _service(ports).export(scope, manifest=command.manifest, approval=command.approval)
    view = AuditExportPackageView(
        manifest=exported.manifest,
        approval=exported.approval,
        package_files=tuple(
            AuditFileView(path=path, content_base64=base64.b64encode(content).decode("ascii"))
            for path, content in exported.files
        ),
    )
    return view_result("sfx.audit_export_package", PACKAGE_SCHEMA, view)


AUDIT_EXPORT_OPERATIONS: Final[tuple[Operation, ...]] = (
    command_operation("sfx.audit_export_prepare", "L1", PrepareAuditExportCommand, _prepare),
    command_operation("sfx.audit_export_approve", "L2", ApproveAuditExportCommand, _approve),
    command_operation("sfx.audit_export_package", "L2", AuditExportPackageCommand, _package, writes=False),
)
