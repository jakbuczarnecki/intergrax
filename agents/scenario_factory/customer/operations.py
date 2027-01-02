# © Artur Czarnecki. All rights reserved.

"""Doors of opening and closing a customer (SFP-S13-08). Every command that changes anything is a person's act."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final, Literal

from intergrax.contracts.collaborative_work import WorkspaceMembershipRole

from ..audit_export.records import AuditExportApprovalRef, CustomerAuditManifest
from ..contracts import Digest, Identifier
from ..contracts.base import SfxContractModel
from ..persistence import SfxScope, sfx_artifact_id
from ..persistence.scope import CUSTOMER_CLOSURE_REQUEST_KIND
from ..services.access import require_in_every
from ..services.commands import Command, Reason
from ..services.errors import SfxError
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
from .contracts import CustomerClosureApprovalRef, CustomerClosureProof, CustomerClosureRequest, CustomerOrder
from .errors import CustomerRefused
from .records import CUSTOMER_SCENARIO

CLOSING_VIEW_SCHEMA: Final = "sfx.customer_closing_view.v1"
_ADMINS: Final = frozenset({WorkspaceMembershipRole.ADMIN})


class OpenCustomerCommand(Command):
    #: ``workspace_id`` is the first workspace of the order, which holds the records of the customer.
    order: CustomerOrder


class RequestClosureCommand(Command):
    reason_code: Identifier


class ApproveClosureCommand(Command):
    #: The digest of the closing request the person reviewed.
    reviewed_digest: Digest
    reason: Reason


class CloseCustomerCommand(Command):
    approval: CustomerClosureApprovalRef
    #: Absent on the first call, which answers with the manifest to approve.
    export_approval: AuditExportApprovalRef | None = None


class CustomerClosingView(SfxContractModel):
    schema_version: str = CLOSING_VIEW_SCHEMA
    status: Literal["AWAITING_EXPORT_APPROVAL", "CLOSED"]
    #: The directory below the export root of the host that holds the delivered export.
    export_directory: str | None = None
    manifest: CustomerAuditManifest | None = None
    #: The whole proof, with everything it does not prove.
    proof: CustomerClosureProof | None = None


def _open(ports: SfxPorts, command: OpenCustomerCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    if command.order.workspace_ids[0] != scope.workspace_id:
        raise CustomerRefused("sfx.customer.outside", "send the command in the first workspace of the order")
    # Opening hands out memberships and approval rights: only who administers every workspace named may do it.
    require_in_every(ports, context, command.order.workspace_ids, _ADMINS)
    opening = bound(ports.customer_opening, "customer opening")
    profile = opening.open(scope.tenant_id, command.order, opened_by=actor_of(context))
    return record_result("sfx.customer_open", profile)


def _request(ports: SfxPorts, command: RequestClosureCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    closing = bound(ports.customer_closing, "customer closing")
    request = closing.request(scope, reason_code=command.reason_code, requested_by=actor_of(context))
    return record_result("sfx.customer_request_closure", request)


def _approve(ports: SfxPorts, command: ApproveClosureCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    evidence, principal = human_approver(context, scope.tenant_id)
    approvals = bound(ports.closure_approvals, "customer closure approvals")
    request = bound(ports.records, "records").current(
        scope, sfx_artifact_id(CUSTOMER_SCENARIO, CUSTOMER_CLOSURE_REQUEST_KIND, "own"), CustomerClosureRequest
    )
    if request is None:
        raise SfxError("sfx.persistence.not_found", "no closing was asked for in this workspace")
    approval = approvals.approve_closure(
        request=request,
        reviewed_digest=command.reviewed_digest,
        approver=evidence,
        principal=principal,
        reason=command.reason,
    )
    return record_result("sfx.customer_approve_closure", approval)


def delivery_name(scope: SfxScope) -> str:
    """The server names the directory of a delivery; a caller never names a path."""
    return hashlib.sha256(f"{scope.tenant_id}\n{scope.workspace_id}".encode()).hexdigest()[:24]


def _close(ports: SfxPorts, command: CloseCustomerCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    closing = bound(ports.customer_closing, "customer closing")
    root: Path = bound(ports.customer_export_root, "customer export directory")
    name = delivery_name(scope)
    root.mkdir(parents=True, exist_ok=True)
    result = closing.close(
        scope, approval=command.approval, destination=root / name, export_approval=command.export_approval
    )
    view = CustomerClosingView(
        status=result.status,
        export_directory=name if result.status == "CLOSED" else None,
        manifest=result.manifest,
        proof=result.proof,
    )
    return view_result("sfx.customer_close", CLOSING_VIEW_SCHEMA, view)


CUSTOMER_OPERATIONS: Final[tuple[Operation, ...]] = (
    command_operation("sfx.customer_open", "L2", OpenCustomerCommand, _open),
    command_operation("sfx.customer_request_closure", "L2", RequestClosureCommand, _request),
    command_operation("sfx.customer_approve_closure", "L2", ApproveClosureCommand, _approve),
    command_operation("sfx.customer_close", "L2", CloseCustomerCommand, _close),
)
