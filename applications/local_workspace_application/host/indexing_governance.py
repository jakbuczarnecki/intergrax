# © Artur Czarnecki. All rights reserved.

"""Operation policy profile of the strict LKW host: managed-workspace indexing and nothing else.

The strict gate looks a profile up per (tenant, workspace, operation id), and the operation id of a
tool invocation is ``<canonical prefix>:<tool id>``, so one profile covers exactly one tool. The host
provisions the profile for ``rag.ingest_document`` only. Every other tool (``workspace.write_file``,
``workspace.delete_file``, ...) has no profile and the runtime policy bundle holds no rule for it, so
it keeps going through the canonical refusal or human approval route exactly as before.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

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
    CollaborativeOperationPolicyProfileStatus,
    CollaborativePolicyRuleStatus,
    MembershipStatus,
    OperationPolicyRequirement,
    PolicyCompositionLayer,
    PolicyLayerApplicability,
    WorkspaceMembershipRole,
)
from intergrax.contracts.orchestration_tool_invocation_mse_operation import (
    CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID,
)
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.contracts.runtime_policy_bundle import (
    PolicyBundleRule,
    build_immutable_runtime_policy_bundle,
)
from intergrax.runtime.policy.runtime_policy_bundle_evaluator import RuntimePolicyBundleEvaluator
from intergrax.tools.providers.rag.ingest_service import RAG_INGEST_TOOL_ID

_ALREADY_EXISTS = (
    WorkspaceMembershipAlreadyExists,
    PrincipalAuthorityGrantAlreadyExists,
    CollaborativePolicyRuleAlreadyExists,
    CollaborativeOperationPolicyProfileAlreadyExists,
)

LKW_INDEXING_PRINCIPAL_ID = "lkw.managed_workspace"
LKW_INDEXING_AUTHORITY_SCOPE = "lkw.indexing.ingest"
LKW_INDEXING_OPERATION_ID = f"{CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID}:{RAG_INGEST_TOOL_ID}"
# The complete, explicit allowlist (no wildcard): one operation id per allowed tool.
LKW_ALLOWED_OPERATION_IDS: tuple[str, ...] = (LKW_INDEXING_OPERATION_ID,)


def build_lkw_runtime_policy_evaluator() -> RuntimePolicyBundleEvaluator:
    """Runtime policy: one exact-match ALLOW rule per allowed operation; anything else stays DENY."""
    bundle = build_immutable_runtime_policy_bundle(
        bundle_id="lkw-host-runtime-policy",
        version="1",
        rules=[
            PolicyBundleRule(
                rule_id=f"lkw-host-allow:{operation_id}",
                effect="allow",
                match_action=operation_id,
            )
            for operation_id in LKW_ALLOWED_OPERATION_IDS
        ],
        issued_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    return RuntimePolicyBundleEvaluator(bundle)


class LkwIndexingGovernanceConflictError(RuntimeError):
    """A row with the provisioned identity exists but does not hold the expected content."""


def _ensure_row(
    read: Callable[[], object | None],
    command: object,
    create: Callable[[Any], object],
    fields: tuple[str, ...],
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
    for name in fields:
        if getattr(existing, name) != getattr(command, name):
            raise LkwIndexingGovernanceConflictError(
                f"existing {type(existing).__name__} differs from the expected indexing row in {name!r}"
            )


def provision_lkw_indexing_governance(
    repositories: CollaborativeWorkMaterializedRepositories,
    *,
    tenant_id: str,
    workspace_id: str,
) -> None:
    """Provision membership, authority grant, workspace rule and the indexing profile.

    Each row is tolerant of its own existing row (and only of one with the expected content), so a
    provisioning interrupted after any create completes on retry.
    """
    core = collaborative_work_core_repositories(repositories)
    principal_id = LKW_INDEXING_PRINCIPAL_ID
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
        ("principal_id", "role", "status"),
    )
    grant = CreatePrincipalAuthorityGrantCommand(
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        authority_grant_id=f"grant-{principal_id}",
        principal_id=principal_id,
        authority_scopes=(LKW_INDEXING_AUTHORITY_SCOPE,),
        status=AuthorityGrantStatus.ACTIVE,
    )
    _ensure_row(
        lambda: core.principal_authority.get(
            tenant_id=tenant_id, workspace_id=workspace_id, authority_grant_id=grant.authority_grant_id
        ),
        grant,
        core.principal_authority.create,
        ("principal_id", "authority_scopes", "status"),
    )
    rule = CreateCollaborativePolicyRuleCommand(
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        policy_rule_id="lkw-indexing-workspace-allow",
        layer=PolicyCompositionLayer.WORKSPACE_POLICY,
        authority_scope=LKW_INDEXING_AUTHORITY_SCOPE,
        action=PolicyAction.ALLOW,
        status=CollaborativePolicyRuleStatus.ACTIVE,
    )
    _ensure_row(
        lambda: core.policy.get(tenant_id=tenant_id, workspace_id=workspace_id, policy_rule_id=rule.policy_rule_id),
        rule,
        core.policy.create,
        ("layer", "authority_scope", "action", "status"),
    )
    for operation_id in LKW_ALLOWED_OPERATION_IDS:
        profile = CreateCollaborativeOperationPolicyProfileCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            operation_id=operation_id,
            authority_scope=LKW_INDEXING_AUTHORITY_SCOPE,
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
            (
                "authority_scope",
                "workspace_policy_applicability",
                "resource_policy_applicability",
                "runtime_policy_applicability",
                "resource_requirement",
                "meaningful_side_effect_requirement",
                "status",
            ),
        )


__all__ = [
    "LkwIndexingGovernanceConflictError",
    "LKW_ALLOWED_OPERATION_IDS",
    "LKW_INDEXING_AUTHORITY_SCOPE",
    "LKW_INDEXING_OPERATION_ID",
    "LKW_INDEXING_PRINCIPAL_ID",
    "build_lkw_runtime_policy_evaluator",
    "provision_lkw_indexing_governance",
]
