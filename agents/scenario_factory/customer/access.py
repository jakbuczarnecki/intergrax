# © Artur Czarnecki. All rights reserved.

"""Memberships, approval rights and the decision operation profile of a customer, on the platform stores."""

from __future__ import annotations

from collections.abc import Sequence

from intergrax.collaborative_work.decision_binding_service import (
    TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
)
from intergrax.collaborative_work.repository import (
    CollaborativeOperationPolicyProfileRepository,
    CreateCollaborativeOperationPolicyProfileCommand,
    CreatePrincipalAuthorityGrantCommand,
    CreateWorkspaceMembershipCommand,
    PrincipalAuthorityGrantScopeKey,
    PrincipalAuthorityRepository,
    UpdatePrincipalAuthorityGrantCommand,
    UpdateWorkspaceMembershipCommand,
    WorkspaceMembershipRepository,
    WorkspaceMembershipScopeKey,
)
from intergrax.contracts.collaborative_work import (
    AuthorityGrantStatus,
    CollaborativeOperationPolicyProfileStatus,
    MembershipStatus,
    OperationPolicyRequirement,
    PolicyLayerApplicability,
    WorkspaceMembershipRole,
)

from ..canonical import canonical_digest
from ..persistence import SfxScope
from .contracts import CustomerMember
from .errors import CustomerRefused

DECISION_AUTHORITY = "sfx.customer.decision"
_NOT_APPLICABLE = PolicyLayerApplicability.NOT_APPLICABLE


def _own_id(principal_id: str) -> str:
    return "sfx-customer-" + canonical_digest({"principal_id": principal_id}).removeprefix("sha256:")[:32]


def _differs(what: str, principal_id: str) -> CustomerRefused:
    return CustomerRefused(
        "sfx.customer.differs", f"{principal_id} already has another {what}; change it or change the order"
    )


class CustomerAccess:
    def __init__(
        self,
        *,
        memberships: WorkspaceMembershipRepository,
        authority: PrincipalAuthorityRepository,
        profiles: CollaborativeOperationPolicyProfileRepository,
    ) -> None:
        self._memberships = memberships
        self._authority = authority
        self._profiles = profiles

    def is_admin(self, scope: SfxScope, principal_id: str) -> bool:
        found = self._memberships.get_for_principal(
            tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, principal_id=principal_id
        )
        return (
            found is not None
            and found.status is MembershipStatus.ACTIVE
            and found.role is WorkspaceMembershipRole.ADMIN
        )

    def ensure(self, scope: SfxScope, members: Sequence[CustomerMember]) -> None:
        """Create what is missing; something else already there is a refusal, never changed silently."""
        authority_scope = self._ensure_profile(scope)
        for member in members:
            self._ensure_membership(scope, member)
            if member.approves:
                self._ensure_grant(scope, member.principal_id, authority_scope)

    def revoke(self, scope: SfxScope, principal_ids: Sequence[str]) -> None:
        """Revoke every membership and grant of the members; may be repeated."""
        for principal_id in principal_ids:
            member = self._memberships.get_for_principal(
                tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, principal_id=principal_id
            )
            if member is not None and member.status is not MembershipStatus.REVOKED:
                self._memberships.update(
                    UpdateWorkspaceMembershipCommand(
                        scope=WorkspaceMembershipScopeKey(
                            tenant_id=scope.tenant_id,
                            workspace_id=scope.workspace_id,
                            membership_id=member.membership_id,
                        ),
                        expected_revision=member.revision,
                        role=member.role,
                        status=MembershipStatus.REVOKED,
                    )
                )
            grant = self._authority.get_for_principal(
                tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, principal_id=principal_id
            )
            if grant is not None and grant.status is not AuthorityGrantStatus.REVOKED:
                self._authority.update(
                    UpdatePrincipalAuthorityGrantCommand(
                        scope=PrincipalAuthorityGrantScopeKey(
                            tenant_id=scope.tenant_id,
                            workspace_id=scope.workspace_id,
                            authority_grant_id=grant.authority_grant_id,
                        ),
                        expected_revision=grant.revision,
                        authority_scopes=grant.authority_scopes,
                        status=AuthorityGrantStatus.REVOKED,
                    )
                )

    def revoked_counts(self, scopes: Sequence[SfxScope], principal_ids: Sequence[str]) -> tuple[int, int]:
        """Memberships and grants that are revoked; one that is still active is a refusal."""
        memberships = grants = 0
        for scope in scopes:
            for principal_id in principal_ids:
                keys = {"tenant_id": scope.tenant_id, "workspace_id": scope.workspace_id, "principal_id": principal_id}
                member = self._memberships.get_for_principal(**keys)
                grant = self._authority.get_for_principal(**keys)
                if (member is not None and member.status is not MembershipStatus.REVOKED) or (
                    grant is not None and grant.status is not AuthorityGrantStatus.REVOKED
                ):
                    raise CustomerRefused("sfx.customer.access_open", f"{principal_id} still has access; run again")
                memberships += member is not None
                grants += grant is not None
        return memberships, grants

    def _ensure_profile(self, scope: SfxScope) -> str:
        found = self._profiles.get_for_operation(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            operation_id=TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
        )
        if found is not None:
            if found.status is not CollaborativeOperationPolicyProfileStatus.ACTIVE:
                raise CustomerRefused("sfx.customer.differs", "the decision operation of this workspace is not active")
            return found.authority_scope
        self._profiles.create(
            CreateCollaborativeOperationPolicyProfileCommand(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                operation_id=TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
                authority_scope=DECISION_AUTHORITY,
                workspace_policy_applicability=_NOT_APPLICABLE,
                resource_policy_applicability=_NOT_APPLICABLE,
                runtime_policy_applicability=_NOT_APPLICABLE,
                resource_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
                meaningful_side_effect_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
                status=CollaborativeOperationPolicyProfileStatus.ACTIVE,
            )
        )
        return DECISION_AUTHORITY

    def _ensure_membership(self, scope: SfxScope, member: CustomerMember) -> None:
        role = WorkspaceMembershipRole(member.role)
        found = self._memberships.get_for_principal(
            tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, principal_id=member.principal_id
        )
        if found is None:
            self._memberships.create(
                CreateWorkspaceMembershipCommand(
                    tenant_id=scope.tenant_id,
                    workspace_id=scope.workspace_id,
                    membership_id=_own_id(member.principal_id),
                    principal_id=member.principal_id,
                    role=role,
                    status=MembershipStatus.ACTIVE,
                )
            )
        elif found.role is not role or found.status is not MembershipStatus.ACTIVE:
            raise _differs("membership", member.principal_id)

    def _ensure_grant(self, scope: SfxScope, principal_id: str, authority_scope: str) -> None:
        found = self._authority.get_for_principal(
            tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, principal_id=principal_id
        )
        if found is None:
            self._authority.create(
                CreatePrincipalAuthorityGrantCommand(
                    tenant_id=scope.tenant_id,
                    workspace_id=scope.workspace_id,
                    authority_grant_id=_own_id(principal_id),
                    principal_id=principal_id,
                    authority_scopes=(authority_scope,),
                )
            )
        elif found.status is not AuthorityGrantStatus.ACTIVE or authority_scope not in found.authority_scopes:
            raise _differs("authority grant", principal_id)
