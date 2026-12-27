# © Artur Czarnecki. All rights reserved.

"""What every operation handler shares: caller scope, attribution, results and exact reads."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import CollaborativePrincipal, PrincipalKind
from intergrax.contracts.human_approver import HumanApproverAuthMode, HumanApproverEvidence
from pydantic import BaseModel

from ..canonical import canonical_digest
from ..contracts import PrincipalRef
from ..contracts.base import ArtifactVersionRef, AuthorityLevel, SfxRecord
from ..persistence import SfxArtifactStore, SfxScope
from .catalog import SfxOperation
from .commands import Command, load_command
from .errors import SfxError, SfxPolicyError
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts


@dataclass(frozen=True)
class Operation:
    """One catalog operation: its descriptor, input type, loader and handler."""

    descriptor: SfxOperation
    input_type: type[BaseModel]
    load: Callable[[bytes], Any]
    handle: Callable[[SfxPorts, Any, SfxRequestContext], SfxResult]


def command_operation[CommandT: Command](
    operation_id: str,
    level: AuthorityLevel,
    command: type[CommandT],
    handle: Callable[[SfxPorts, CommandT, SfxRequestContext], SfxResult],
    *,
    writes: bool = True,
) -> Operation:
    """A shared-scope operation whose input is a command; never available offline."""
    descriptor = SfxOperation(
        operation_id=operation_id,
        level=level,
        modes=("ASSISTED", "MANUAL"),
        offline=False,
        writes_shared_state=writes,
    )
    return Operation(descriptor, command, partial(load_command, command), handle)


def workspace_of(context: SfxRequestContext) -> str:
    """The workspace of this request: named by the input or, when it has none, at the door."""
    if context.workspace_id is None:
        raise SfxPolicyError("sfx.policy.workspace_required", "name the workspace of this request")
    return context.workspace_id


def principal_of(context: SfxRequestContext) -> str:
    if context.principal_id is None:
        raise SfxPolicyError("sfx.policy.principal_required", "no authenticated principal")
    return context.principal_id


def actor_of(context: SfxRequestContext) -> PrincipalRef:
    return PrincipalRef(principal_id=principal_of(context), actor_kind=context.actor_kind)


def scope_of(context: SfxRequestContext, workspace_id: str) -> SfxScope:
    principal_of(context)
    if context.tenant_id is None:
        raise SfxPolicyError("sfx.policy.principal_required", "no authenticated tenant")
    return SfxScope(context.tenant_id, workspace_id)


def human_approver(context: SfxRequestContext, tenant_id: str) -> tuple[HumanApproverEvidence, CollaborativePrincipal]:
    """OD-SFX-17: only an identity-provider authenticated human; an API key never approves."""
    principal_id = principal_of(context)
    if context.credential != "IDP_BEARER" or context.actor_kind != "HUMAN":
        raise SfxPolicyError("sfx.policy.approver_not_attributable", "this door and credential record no approval")
    evidence = HumanApproverEvidence(
        tenant_id=tenant_id,
        user_id=principal_id,
        principal_type=PrincipalType.USER,
        auth_subject=principal_id,
        auth_mode=HumanApproverAuthMode.IDENTITY_PROVIDER,
    )
    principal = CollaborativePrincipal(
        principal_id=principal_id, principal_kind=PrincipalKind.HUMAN, tenant_id=tenant_id
    )
    return evidence, principal


def record_result(operation_id: str, record: SfxRecord) -> SfxResult:
    return SfxResult(operation_id, record.SCHEMA_ID, record.canonical_digest, record.model_dump(mode="json"), None)


def view_result(operation_id: str, schema_id: str, value: BaseModel) -> SfxResult:
    return SfxResult(operation_id, schema_id, canonical_digest(value), value.model_dump(mode="json"), None)


def stored_record[RecordT: SfxRecord](
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, ref: ArtifactVersionRef, record_type: type[RecordT]
) -> RecordT:
    """The exact referenced version of the caller's scenario, or a refusal."""
    if ref.schema_id != record_type.SCHEMA_ID:
        raise SfxError("sfx.validation.failed", f"the reference does not name a {record_type.SCHEMA_ID}")
    records.require_reference(scope, scenario_id, ref)
    record = records.get(scope, ref.artifact_id, ref.version, record_type)
    if record is None:
        raise SfxError("sfx.persistence.not_found", "referenced artifact version does not exist in the caller scope")
    return record
