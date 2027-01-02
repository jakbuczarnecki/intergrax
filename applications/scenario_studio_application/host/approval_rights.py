# © Artur Czarnecki. All rights reserved.

"""Local operator command: let a named workspace member approve (Operator consent 2026-12-27).

``python -m scenario_studio_application.host.approval_rights --tenant T --workspace W --principal P [--revoke]``

It writes the principal's authority grant, the workspace ALLOW rule of that scope and the
policy profile of the decision-binding operation, without a runtime policy layer. The
approval itself still refuses a principal that is not an identity-provider human
(OD-SFX-17) and an author of the approved record (OD-SFX-18). Granting again re-activates
a revoked grant of exactly this scope.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from intergrax.collaborative_work.decision_binding_service import (
    TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
)
from intergrax.collaborative_work.persistence import open_sqlite_collaborative_work_repositories
from intergrax.collaborative_work.repository import (
    CreateCollaborativeOperationPolicyProfileCommand,
    CreateCollaborativePolicyRuleCommand,
    CreatePrincipalAuthorityGrantCommand,
    PrincipalAuthorityGrantScopeKey,
    PrincipalAuthorityRepository,
    UpdatePrincipalAuthorityGrantCommand,
)
from intergrax.contracts.collaborative_work import (
    AuthorityGrantStatus,
    CollaborativeOperationPolicyProfileStatus,
    CollaborativePolicyRuleStatus,
    MembershipStatus,
    OperationPolicyRequirement,
    PolicyCompositionLayer,
    PolicyLayerApplicability,
    PrincipalAuthorityGrant,
)
from intergrax.contracts.policy_action import PolicyAction

from scenario_studio_application.host.resources import collaborative_work_db
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.store_access import open_data_dir

#: Opens the decision-binding operation and nothing else.
APPROVAL_SCOPE = "sfx.decision_binding.approve"
APPROVAL_RULE_ID = "sfx-approval-workspace-allow"


class ApprovalRightsError(RuntimeError):
    """Refused; nothing was written."""


def grant_approval_rights(data_dir: str, *, tenant_id: str, workspace_id: str, principal_id: str) -> str:
    """Create what is missing of grant, rule and profile and re-activate a revoked grant of this scope.

    Any other difference of an existing row is an error.
    """
    repositories = open_sqlite_collaborative_work_repositories(str(collaborative_work_db(data_dir)))
    try:
        core = repositories.core
        membership = core.membership.get_for_principal(
            tenant_id=tenant_id, workspace_id=workspace_id, principal_id=principal_id
        )
        if membership is None or membership.status is not MembershipStatus.ACTIVE:
            raise ApprovalRightsError(f"{principal_id} has no active membership of {workspace_id}")
        grant = core.principal_authority.get_for_principal(
            tenant_id=tenant_id, workspace_id=workspace_id, principal_id=principal_id
        )
        if grant is not None and (
            grant.authority_scopes != (APPROVAL_SCOPE,)
            or grant.status not in (AuthorityGrantStatus.ACTIVE, AuthorityGrantStatus.REVOKED)
        ):
            raise ApprovalRightsError(
                f"{principal_id} holds a different authority grant ({grant.status.value}); it is not overwritten"
            )
        rule = core.policy.get_effective_rule(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            layer=PolicyCompositionLayer.WORKSPACE_POLICY,
            authority_scope=APPROVAL_SCOPE,
        )
        if rule is not None and (rule.action, rule.status) != (
            PolicyAction.ALLOW,
            CollaborativePolicyRuleStatus.ACTIVE,
        ):
            raise ApprovalRightsError("a different workspace rule exists for approvals; it is not overwritten")
        wanted = CreateCollaborativeOperationPolicyProfileCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            operation_id=TRUSTED_OPERATION_COLLABORATIVE_DECISION_BINDING_CREATE,
            authority_scope=APPROVAL_SCOPE,
            workspace_policy_applicability=PolicyLayerApplicability.REQUIRED,
            resource_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
            runtime_policy_applicability=PolicyLayerApplicability.NOT_APPLICABLE,
            resource_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
            meaningful_side_effect_requirement=OperationPolicyRequirement.NOT_APPLICABLE,
            status=CollaborativeOperationPolicyProfileStatus.ACTIVE,
        )
        profile = core.operation_profile.get_for_operation(
            tenant_id=tenant_id, workspace_id=workspace_id, operation_id=wanted.operation_id
        )
        compared = set(type(wanted).model_fields) - {"idempotency_key"}
        if profile is not None and any(getattr(profile, name) != getattr(wanted, name) for name in compared):
            raise ApprovalRightsError("a different approval operation profile exists; it is not overwritten")

        # Every conflict is refused above, before the first write.
        if rule is None:
            core.policy.create(
                CreateCollaborativePolicyRuleCommand(
                    tenant_id=tenant_id,
                    workspace_id=workspace_id,
                    policy_rule_id=APPROVAL_RULE_ID,
                    layer=PolicyCompositionLayer.WORKSPACE_POLICY,
                    authority_scope=APPROVAL_SCOPE,
                    action=PolicyAction.ALLOW,
                    status=CollaborativePolicyRuleStatus.ACTIVE,
                )
            )
        if profile is None:
            core.operation_profile.create(wanted)
        if grant is not None:
            if grant.status is AuthorityGrantStatus.ACTIVE:
                return f"unchanged: {principal_id} already may approve in {workspace_id}"
            _set_grant_status(core.principal_authority, grant, AuthorityGrantStatus.ACTIVE)
            return f"granted: {principal_id} may approve in {workspace_id} again"
        core.principal_authority.create(
            CreatePrincipalAuthorityGrantCommand(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                authority_grant_id=f"grant-{principal_id}",
                principal_id=principal_id,
                authority_scopes=(APPROVAL_SCOPE,),
                status=AuthorityGrantStatus.ACTIVE,
            )
        )
        return f"granted: {principal_id} may approve in {workspace_id}"
    finally:
        repositories.close()


def revoke_approval_rights(data_dir: str, *, tenant_id: str, workspace_id: str, principal_id: str) -> str:
    """Revoke the grant this command wrote; the shared rule and profile stay."""
    repositories = open_sqlite_collaborative_work_repositories(str(collaborative_work_db(data_dir)))
    try:
        authority = repositories.core.principal_authority
        grant = authority.get_for_principal(tenant_id=tenant_id, workspace_id=workspace_id, principal_id=principal_id)
        if grant is None or grant.authority_scopes != (APPROVAL_SCOPE,):
            raise ApprovalRightsError(f"{principal_id} holds no approval grant of this command in {workspace_id}")
        if grant.status is AuthorityGrantStatus.REVOKED:
            return f"unchanged: the approval right of {principal_id} is already revoked"
        _set_grant_status(authority, grant, AuthorityGrantStatus.REVOKED)
        return f"revoked: {principal_id} no longer approves in {workspace_id}"
    finally:
        repositories.close()


def _set_grant_status(
    authority: PrincipalAuthorityRepository, grant: PrincipalAuthorityGrant, status: AuthorityGrantStatus
) -> None:
    authority.update(
        UpdatePrincipalAuthorityGrantCommand(
            scope=PrincipalAuthorityGrantScopeKey(
                tenant_id=grant.tenant_id,
                workspace_id=grant.workspace_id,
                authority_grant_id=grant.authority_grant_id,
            ),
            expected_revision=grant.revision,
            authority_scopes=grant.authority_scopes,
            status=status,
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scenario_studio_application.host.approval_rights")
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--principal", required=True)
    parser.add_argument("--revoke", action="store_true")
    args = parser.parse_args(argv)
    settings = ScenarioStudioApplicationSettings.from_env()
    try:
        host_tenant_id = settings.require_host_tenant()
    except RuntimeError as error:
        parser.error(str(error))
    if args.tenant != host_tenant_id:
        parser.error("--tenant must be the host tenant (SCENARIO_STUDIO_HOST_TENANT_ID)")
    data_dir = settings.data_dir
    if data_dir is None:
        parser.error("SCENARIO_STUDIO_DATA_DIR is not set")
    command = revoke_approval_rights if args.revoke else grant_approval_rights
    try:
        release = open_data_dir(data_dir)
    except OperationRefused as refused:
        parser.error(f"{refused.code}: {refused}")
    try:
        print(command(data_dir, tenant_id=args.tenant, workspace_id=args.workspace, principal_id=args.principal))
    except ApprovalRightsError as error:
        parser.error(str(error))
    finally:
        release()
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    raise SystemExit(main())
