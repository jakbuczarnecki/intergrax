# © Artur Czarnecki. All rights reserved.

"""Explicit, test-only Collaborative Work provisioning for strict LKW ingest proofs.

A strict LKW host fails closed on meaningful side effects until a deployment provisions membership,
an authority grant, a workspace policy rule and an operation policy profile. No shipped LKW
deployment provisions them, so a proof that ingests documents provisions them here, for exactly one
tenant, one workspace, one principal and an explicit list of operations (no wildcard). The gate,
the boundary and the evaluator are not touched; the seed uses the public repository commands.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from intergrax.applications._shared import harness_meaningful_side_effect_authorization_wiring as mse_wiring
from intergrax.collaborative_work.persistence import (
    CollaborativeWorkMaterializedRepositories,
    collaborative_work_core_repositories,
)
from intergrax.collaborative_work.repository import (
    CreateCollaborativeOperationPolicyProfileCommand,
    CreateCollaborativePolicyRuleCommand,
    CreatePrincipalAuthorityGrantCommand,
    CreateWorkspaceMembershipCommand,
)
from intergrax.contracts.collaborative_work import (
    AuthorityGrantStatus,
    CollaborativeOperationPolicyProfileStatus,
    CollaborativePolicyRuleStatus,
    MembershipStatus,
    OperationPolicyRequirement,
    PolicyCompositionLayer,
    PolicyLayerApplicability,
    WorkspaceMembershipRole,
)
from intergrax.contracts.runtime_policy import PolicyAction

from local_workspace_application.workspaces.service import ManagedWorkspaceService

# The principal the managed-workspace indexer acts as when the strict gate evaluates the ingest tool
# call, and the single operation that gate evaluates for a tool invocation (the tool itself,
# ``rag.ingest_document``, is the subject of that evaluation, not its operation id).
LKW_PROOF_PRINCIPAL_ID = "lkw.managed_workspace"
LKW_PROOF_INGEST_OPERATION = "orchestration.tool_invocation_authorization"
LKW_PROOF_INGEST_AUTHORITY_SCOPE = "lkw.proof.ingest"


def seed_lkw_ingest_governance(
    repositories: CollaborativeWorkMaterializedRepositories,
    *,
    tenant_id: str,
    workspace_id: str,
    principal_id: str = LKW_PROOF_PRINCIPAL_ID,
    operations: tuple[str, ...] = (LKW_PROOF_INGEST_OPERATION,),
    authority_scope: str = LKW_PROOF_INGEST_AUTHORITY_SCOPE,
) -> None:
    """Provision membership, grant, workspace policy and one operation profile per named operation."""
    core = collaborative_work_core_repositories(repositories)
    core.membership.create(
        CreateWorkspaceMembershipCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            membership_id=f"membership-{principal_id}",
            principal_id=principal_id,
            role=WorkspaceMembershipRole.MEMBER,
            status=MembershipStatus.ACTIVE,
        )
    )
    core.principal_authority.create(
        CreatePrincipalAuthorityGrantCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            authority_grant_id=f"grant-{principal_id}",
            principal_id=principal_id,
            authority_scopes=(authority_scope,),
            status=AuthorityGrantStatus.ACTIVE,
        )
    )
    core.policy.create(
        CreateCollaborativePolicyRuleCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            policy_rule_id="lkw-proof-workspace-allow",
            layer=PolicyCompositionLayer.WORKSPACE_POLICY,
            authority_scope=authority_scope,
            action=PolicyAction.ALLOW,
            status=CollaborativePolicyRuleStatus.ACTIVE,
        )
    )
    for operation_id in operations:
        core.operation_profile.create(
            CreateCollaborativeOperationPolicyProfileCommand(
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
        )


def use_lkw_ingest_governance_seed(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tenant_id: str,
    principal_id: str = LKW_PROOF_PRINCIPAL_ID,
    operations: tuple[str, ...] = (LKW_PROOF_INGEST_OPERATION,),
) -> None:
    """Seed the repositories the strict host resolves, for each workspace the test creates.

    The workspace id exists only once the managed workspace service creates it, so the seed runs right
    after that creation (before any ingest) and only for ``tenant_id``.
    """
    resolved: list[CollaborativeWorkMaterializedRepositories] = []
    original_resolve: Callable[..., CollaborativeWorkMaterializedRepositories] = (
        mse_wiring.resolve_collaborative_work_repositories
    )

    def _capture(*args: object, **kwargs: object) -> CollaborativeWorkMaterializedRepositories:
        bundle = original_resolve(*args, **kwargs)
        resolved.append(bundle)
        return bundle

    monkeypatch.setattr(mse_wiring, "resolve_collaborative_work_repositories", _capture)

    seeded_tenant_id = tenant_id
    original_create = ManagedWorkspaceService.create_workspace

    def _create_and_seed(self: ManagedWorkspaceService, *, tenant_id: str, **kwargs: object):  # noqa: ANN202
        workspace = original_create(self, tenant_id=tenant_id, **kwargs)  # type: ignore[arg-type]
        if tenant_id == seeded_tenant_id and resolved:
            seed_lkw_ingest_governance(
                resolved[-1],
                tenant_id=tenant_id,
                workspace_id=workspace.workspace_id,
                principal_id=principal_id,
                operations=operations,
            )
        return workspace

    monkeypatch.setattr(ManagedWorkspaceService, "create_workspace", _create_and_seed)
