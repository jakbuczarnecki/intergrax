# © Artur Czarnecki. All rights reserved.

"""Operation policy profile of the strict LKW host: managed-workspace indexing and nothing else.

The strict gate looks a profile up per (tenant, workspace, operation id), and the operation id of a
tool invocation is ``<canonical prefix>:<tool id>``, so one profile covers exactly one tool. The host
provisions the profile for ``rag.ingest_document`` only. Every other tool (``workspace.write_file``,
``workspace.delete_file``, ...) has no profile and the runtime policy bundle holds no rule for it, so
it keeps going through the canonical refusal or human approval route exactly as before.
"""

from __future__ import annotations

from datetime import UTC, datetime

from intergrax.applications._shared.collaborative_operation_governance_provisioning import (
    CollaborativeWorkMaterializedRepositories,
    OperationGovernanceConflictError,
    provision_operation_governance,
)
from intergrax.contracts.orchestration_tool_invocation_mse_operation import (
    CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID,
)
from intergrax.contracts.runtime_policy_bundle import (
    PolicyBundleRule,
    build_immutable_runtime_policy_bundle,
)
from intergrax.runtime.policy.runtime_policy_bundle_evaluator import RuntimePolicyBundleEvaluator
from intergrax.tools.providers.rag.ingest_service import RAG_INGEST_TOOL_ID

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


# The conflict the platform provisioning raises, under the name the LKW host handles.
LkwIndexingGovernanceConflictError = OperationGovernanceConflictError


def provision_lkw_indexing_governance(
    repositories: CollaborativeWorkMaterializedRepositories,
    *,
    tenant_id: str,
    workspace_id: str,
) -> None:
    """Provision membership, authority grant, workspace rule and the indexing profile."""
    provision_operation_governance(
        repositories,
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        principal_id=LKW_INDEXING_PRINCIPAL_ID,
        authority_scope=LKW_INDEXING_AUTHORITY_SCOPE,
        policy_rule_id="lkw-indexing-workspace-allow",
        operation_ids=LKW_ALLOWED_OPERATION_IDS,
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
