# © Artur Czarnecki. All rights reserved.

"""Composition port: idempotent provisioning of one application principal's operation governance.

Tier-3 hosts must not import the Collaborative Work implementation. They describe the principal,
scope and operations; this module writes the rows through the Collaborative Work repositories.
"""

from __future__ import annotations

from collections.abc import Callable

from intergrax.collaborative_work.persistence import (
    CollaborativeWorkMaterializedRepositories,
    collaborative_work_core_repositories,
)
from intergrax.collaborative_work.repository import (
    CollaborativeOperationPolicyProfileAlreadyExists,
    CollaborativePolicyRuleAlreadyExists,
    CreateCollaborativeOperationPolicyProfileCommand,
    CreateCollaborativePolicyRuleCommand,
    CreatePrincipalAuthorityGrantCommand,
    CreateWorkspaceMembershipCommand,
    PrincipalAuthorityGrantAlreadyExists,
    WorkspaceMembershipAlreadyExists,
)
from intergrax.contracts.collaborative_work import (
    AuthorityGrantStatus,
    CollaborativeOperationPolicyProfile,
    CollaborativeOperationPolicyProfileStatus,
    CollaborativePolicyRule,
    CollaborativePolicyRuleStatus,
    MembershipStatus,
    OperationPolicyRequirement,
    PolicyCompositionLayer,
    PolicyLayerApplicability,
    PrincipalAuthorityGrant,
    WorkspaceMembership,
    WorkspaceMembershipRole,
)
from intergrax.contracts.runtime_policy import PolicyAction

_ALREADY_EXISTS = (
    WorkspaceMembershipAlreadyExists,
    PrincipalAuthorityGrantAlreadyExists,
    CollaborativePolicyRuleAlreadyExists,
    CollaborativeOperationPolicyProfileAlreadyExists,
)


class OperationGovernanceConflictError(RuntimeError):
    """A row with the provisioned identity exists but does not hold the expected content."""


def _membership_content(row: WorkspaceMembership | CreateWorkspaceMembershipCommand) -> dict[str, object]:
    return {"principal_id": row.principal_id, "role": row.role, "status": row.status}


def _grant_content(row: PrincipalAuthorityGrant | CreatePrincipalAuthorityGrantCommand) -> dict[str, object]:
    return {"principal_id": row.principal_id, "authority_scopes": row.authority_scopes, "status": row.status}


def _rule_content(row: CollaborativePolicyRule | CreateCollaborativePolicyRuleCommand) -> dict[str, object]:
    return {"layer": row.layer, "authority_scope": row.authority_scope, "action": row.action, "status": row.status}


def _profile_content(
    row: CollaborativeOperationPolicyProfile | CreateCollaborativeOperationPolicyProfileCommand,
) -> dict[str, object]:
    return {
        "authority_scope": row.authority_scope,
        "workspace_policy_applicability": row.workspace_policy_applicability,
        "resource_policy_applicability": row.resource_policy_applicability,
        "runtime_policy_applicability": row.runtime_policy_applicability,
        "resource_requirement": row.resource_requirement,
        "meaningful_side_effect_requirement": row.meaningful_side_effect_requirement,
        "status": row.status,
    }


def _ensure_row[RowT, CommandT](
    read: Callable[[], RowT | None],
    command: CommandT,
    create: Callable[[CommandT], object],
    content: Callable[[RowT | CommandT], dict[str, object]],
) -> None:
    """Create the row, or accept an existing one only if it holds exactly the expected content."""
    existing = read()
    if existing is None:
        try:
            create(command)
            return
        except _ALREADY_EXISTS:
            # A concurrent provisioner created the same identity between the read and the create;
            # its content is checked like any other existing row.
            existing = read()
            if existing is None:
                raise
    actual = content(existing)
    for name, expected in content(command).items():
        if actual[name] != expected:
            raise OperationGovernanceConflictError(
                f"existing {type(existing).__name__} differs from the expected indexing row in {name!r}"
            )


def provision_operation_governance(
    repositories: CollaborativeWorkMaterializedRepositories,
    *,
    tenant_id: str,
    workspace_id: str,
    principal_id: str,
    authority_scope: str,
    policy_rule_id: str,
    operation_ids: tuple[str, ...],
) -> None:
    """Provision membership, authority grant, workspace rule and the operation profiles.

    Each row is tolerant of its own existing row (and only of one with the expected content), so a
    provisioning interrupted after any create completes on retry.
    """
    core = collaborative_work_core_repositories(repositories)
    membership = CreateWorkspaceMembershipCommand(
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        membership_id=f"membership-{principal_id}",
        principal_id=principal_id,
        role=WorkspaceMembershipRole.MEMBER,
        status=MembershipStatus.ACTIVE,
    )
    _ensure_row(
        lambda: core.membership.get(
            tenant_id=tenant_id, workspace_id=workspace_id, membership_id=membership.membership_id
        ),
        membership,
        core.membership.create,
        _membership_content,
    )
    grant = CreatePrincipalAuthorityGrantCommand(
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        authority_grant_id=f"grant-{principal_id}",
        principal_id=principal_id,
        authority_scopes=(authority_scope,),
        status=AuthorityGrantStatus.ACTIVE,
    )
    _ensure_row(
        lambda: core.principal_authority.get(
            tenant_id=tenant_id, workspace_id=workspace_id, authority_grant_id=grant.authority_grant_id
        ),
        grant,
        core.principal_authority.create,
        _grant_content,
    )
    rule = CreateCollaborativePolicyRuleCommand(
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        policy_rule_id=policy_rule_id,
        layer=PolicyCompositionLayer.WORKSPACE_POLICY,
        authority_scope=authority_scope,
        action=PolicyAction.ALLOW,
        status=CollaborativePolicyRuleStatus.ACTIVE,
    )
    _ensure_row(
        lambda: core.policy.get(tenant_id=tenant_id, workspace_id=workspace_id, policy_rule_id=rule.policy_rule_id),
        rule,
        core.policy.create,
        _rule_content,
    )
    for operation_id in operation_ids:
        profile = CreateCollaborativeOperationPolicyProfileCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            operation_id=operation_id,
            authority_scope=authority_scope,
            workspace_policy_applicability=PolicyLayerApplicability.REQUIRED,
            resource_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
            runtime_policy_applicability=PolicyLayerApplicability.REQUIRED,
            resource_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
            meaningful_side_effect_requirement=OperationPolicyRequirement.REQUIRED,
            status=CollaborativeOperationPolicyProfileStatus.ACTIVE,
        )
        _ensure_row(
            lambda operation_id=operation_id: core.operation_profile.get_for_operation(
                tenant_id=tenant_id, workspace_id=workspace_id, operation_id=operation_id
            ),
            profile,
            core.operation_profile.create,
            _profile_content,
        )


__all__ = [
    "CollaborativeWorkMaterializedRepositories",
    "OperationGovernanceConflictError",
    "provision_operation_governance",
]
