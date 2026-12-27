# © Artur Czarnecki. All rights reserved.

"""Workspace access of the caller: every shared-scope operation is for members only."""

from __future__ import annotations

from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from .catalog import SfxOperation
from .errors import SfxPolicyError
from .policy import SfxRequestContext
from .ports import SfxPorts, bound


def require_member(ports: SfxPorts, operation: SfxOperation, context: SfxRequestContext) -> None:
    """Refuse a caller that is not an active member of the named workspace (fail closed)."""
    if context.tenant_id is None or context.principal_id is None:
        raise SfxPolicyError("sfx.policy.principal_required", "no authenticated principal and tenant")
    if context.workspace_id is None:
        raise SfxPolicyError("sfx.policy.workspace_required", "name the workspace of this request")
    membership = bound(ports.memberships, "workspace memberships").get_for_principal(
        tenant_id=context.tenant_id,
        workspace_id=context.workspace_id,
        principal_id=context.principal_id,
    )
    if membership is None or membership.status is not MembershipStatus.ACTIVE:
        raise SfxPolicyError("sfx.policy.not_a_workspace_member", "the caller is not a member of this workspace")
    if operation.writes_shared_state and membership.role is WorkspaceMembershipRole.OBSERVER:
        raise SfxPolicyError("sfx.policy.read_only_member", "an observer of this workspace only reads")
