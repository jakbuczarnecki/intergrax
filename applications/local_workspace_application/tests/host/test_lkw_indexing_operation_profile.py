# © Artur Czarnecki. All rights reserved.

"""ECS-S5-39-OPP: the strict LKW host allows exactly one tool operation, ``rag.ingest_document``."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from intergrax.collaborative_work.authority import CollaborativeWorkAuthorityResolver
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAuthorityDelegationRepository,
    InMemoryCollaborativeOperationPolicyProfileRepository,
    InMemoryCollaborativePolicyRepository,
    InMemoryPrincipalAuthorityRepository,
    InMemoryWorkspaceMembershipRepository,
)
from intergrax.collaborative_work.persistence import CollaborativeWorkRepositories
from intergrax.collaborative_work.policy_source import CollaborativePolicyEvaluator
from intergrax.contracts.collaborative_work import CollaborativeWorkEnforcementRequest
from intergrax.contracts.meaningful_side_effect import (
    MeaningfulSideEffectKind,
    MeaningfulSideEffectRequest,
)
from intergrax.contracts.orchestration_tool_invocation_mse_operation import (
    CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID,
)
from intergrax.contracts.runtime_policy import PolicyAction
from tests.unit.runtime.governance.gr3_test_support import default_gr3_identity_bundle

from local_workspace_application.host.host_runtime_composition import (
    LocalWorkspaceHarnessHostRuntimeComposition,
)
from local_workspace_application.host.indexing_governance import (
    LKW_ALLOWED_OPERATION_IDS,
    LKW_INDEXING_OPERATION_ID,
    LKW_INDEXING_PRINCIPAL_ID,
    LkwIndexingGovernanceConflictError,
    build_lkw_runtime_policy_evaluator,
    provision_lkw_indexing_governance,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.host.tool_wiring import build_local_workspace_tool_profile

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "tenant-opp"
_WORKSPACE = "workspace-opp"
_NOW = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
_EXPECTED_ALLOWED_TOOL_IDS = frozenset({"rag.ingest_document"})
_SIDE_EFFECTING_NEGATIVES = ("workspace.delete_file", "workspace.write_file", "memory.write", "cache.set")


class _NoopStore:
    def close(self) -> None:
        return None


def _repositories() -> CollaborativeWorkRepositories:
    return CollaborativeWorkRepositories(
        membership=InMemoryWorkspaceMembershipRepository(),
        delegation=InMemoryAuthorityDelegationRepository(),
        principal_authority=InMemoryPrincipalAuthorityRepository(),
        policy=InMemoryCollaborativePolicyRepository(),
        operation_profile=InMemoryCollaborativeOperationPolicyProfileRepository(),
        store=_NoopStore(),
    )


def _gate(
    repositories: CollaborativeWorkRepositories, runtime_policy_evaluator: object | None = None
) -> CollaborativeWorkEnforcementGate:
    return CollaborativeWorkEnforcementGate(
        profile_repository=repositories.operation_profile,
        authority_resolver=CollaborativeWorkAuthorityResolver(
            membership_repository=repositories.membership,
            delegation_repository=repositories.delegation,
            principal_authority_repository=repositories.principal_authority,
            clock=lambda: _NOW,
        ),
        policy_evaluator=CollaborativePolicyEvaluator(repositories.policy),
        runtime_policy_evaluator=(  # type: ignore[arg-type]
            runtime_policy_evaluator if runtime_policy_evaluator is not None else build_lkw_runtime_policy_evaluator()
        ),
    )


def _decide(
    gate: CollaborativeWorkEnforcementGate,
    operation_id: str,
    *,
    tool_id: str,
    workspace_id: str = _WORKSPACE,
    tenant_id: str = _TENANT,
) -> PolicyAction:
    task_id, run_id, attempt_id, execution_id = default_gr3_identity_bundle()
    request = CollaborativeWorkEnforcementRequest.model_validate(
        {
            "tenant_id": tenant_id,
            "workspace_id": workspace_id,
            "operation_id": operation_id,
            "acting_principal_id": LKW_INDEXING_PRINCIPAL_ID,
            "resource_scope": tool_id,
            "membership_resolution_mode": "canonical_principal",
            "meaningful_side_effect_request": MeaningfulSideEffectRequest.model_validate(
                {
                    "action": operation_id,
                    "kinds": (MeaningfulSideEffectKind.MUTATION,),
                    "side_effect_scope_id": f"{tool_id}:step",
                    "task_id": task_id,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "execution_id": execution_id,
                    "principal_id": LKW_INDEXING_PRINCIPAL_ID,
                    "tenant_id": tenant_id,
                    "resource": tool_id,
                }
            ),
        }
    )
    return gate.evaluate(request).composition.decision.action


def _lkw_tool_ids() -> list[str]:
    settings = LocalWorkspaceBackendSettings(enable_rag_ingest=True)
    return list(build_local_workspace_tool_profile(settings=settings).enabled)


def test_allowed_operation_ids_are_exactly_the_per_tool_ingest_id() -> None:
    assert LKW_ALLOWED_OPERATION_IDS == (f"{CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID}:rag.ingest_document",)
    assert LKW_INDEXING_OPERATION_ID == LKW_ALLOWED_OPERATION_IDS[0]


def test_enumerated_lkw_tools_allowed_set_is_exactly_the_expected_set() -> None:
    repositories = _repositories()
    provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    gate = _gate(repositories)
    tool_ids = _lkw_tool_ids()
    assert "rag.ingest_document" in tool_ids
    for negative in _SIDE_EFFECTING_NEGATIVES:
        assert negative in tool_ids
    allowed = {
        tool_id
        for tool_id in tool_ids
        if _decide(gate, f"{CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID}:{tool_id}", tool_id=tool_id)
        is PolicyAction.ALLOW
    }
    assert allowed == _EXPECTED_ALLOWED_TOOL_IDS


@pytest.mark.parametrize("tool_id", _SIDE_EFFECTING_NEGATIVES)
def test_other_side_effecting_tools_stay_denied_without_profile(tool_id: str) -> None:
    repositories = _repositories()
    provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    operation_id = f"{CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID}:{tool_id}"
    assert (
        repositories.operation_profile.get_for_operation(
            tenant_id=_TENANT, workspace_id=_WORKSPACE, operation_id=operation_id
        )
        is None
    )
    assert _decide(_gate(repositories), operation_id, tool_id=tool_id) is PolicyAction.DENY


def test_bare_shared_operation_id_has_no_profile_and_is_denied() -> None:
    repositories = _repositories()
    provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    bare = CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID
    assert _decide(_gate(repositories), bare, tool_id="rag.ingest_document") is PolicyAction.DENY


def test_profile_is_scoped_to_the_provisioned_workspace_and_tenant() -> None:
    repositories = _repositories()
    provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    gate = _gate(repositories)
    ingest = "rag.ingest_document"
    assert _decide(gate, LKW_INDEXING_OPERATION_ID, tool_id=ingest) is PolicyAction.ALLOW
    assert _decide(gate, LKW_INDEXING_OPERATION_ID, tool_id=ingest, workspace_id="other") is PolicyAction.DENY
    assert _decide(gate, LKW_INDEXING_OPERATION_ID, tool_id=ingest, tenant_id="other") is PolicyAction.DENY


def test_provisioning_is_idempotent() -> None:
    repositories = _repositories()
    provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    assert _decide(_gate(repositories), LKW_INDEXING_OPERATION_ID, tool_id="rag.ingest_document") is PolicyAction.ALLOW


def test_composition_provisions_per_workspace_only_when_it_owns_a_bundle() -> None:
    repositories = _repositories()
    strict = LocalWorkspaceHarnessHostRuntimeComposition(
        tenant_binding=SimpleNamespace(),  # type: ignore[arg-type]
        environment=SimpleNamespace(),  # type: ignore[arg-type]
        document_store=SimpleNamespace(),  # type: ignore[arg-type]
        runtime=SimpleNamespace(),  # type: ignore[arg-type]
        collaborative_work_repositories=repositories,
    )
    strict.provision_workspace_governance(_TENANT, _WORKSPACE)
    assert (
        repositories.operation_profile.get_for_operation(
            tenant_id=_TENANT, workspace_id=_WORKSPACE, operation_id=LKW_INDEXING_OPERATION_ID
        )
        is not None
    )
    lenient = LocalWorkspaceHarnessHostRuntimeComposition(
        tenant_binding=SimpleNamespace(),  # type: ignore[arg-type]
        environment=SimpleNamespace(),  # type: ignore[arg-type]
        document_store=SimpleNamespace(),  # type: ignore[arg-type]
        runtime=SimpleNamespace(),  # type: ignore[arg-type]
    )
    lenient.provision_workspace_governance(_TENANT, _WORKSPACE)


def test_provisioning_interrupted_after_the_first_create_completes_on_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    repositories = _repositories()

    def _interrupted(self: object, command: object) -> None:
        raise RuntimeError("process stopped after the membership create")

    with monkeypatch.context() as interrupt:
        interrupt.setattr(type(repositories.principal_authority), "create", _interrupted)
        with pytest.raises(RuntimeError, match="process stopped"):
            provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    # The membership row exists, the rest does not: the retry must not trip over its own row.
    assert (
        repositories.membership.get(
            tenant_id=_TENANT, workspace_id=_WORKSPACE, membership_id=f"membership-{LKW_INDEXING_PRINCIPAL_ID}"
        )
        is not None
    )
    assert (
        repositories.operation_profile.get_for_operation(
            tenant_id=_TENANT, workspace_id=_WORKSPACE, operation_id=LKW_INDEXING_OPERATION_ID
        )
        is None
    )
    provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    assert _decide(_gate(repositories), LKW_INDEXING_OPERATION_ID, tool_id="rag.ingest_document") is PolicyAction.ALLOW


def test_an_existing_row_with_other_content_is_refused_not_adopted() -> None:
    from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
    from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

    repositories = _repositories()
    repositories.membership.create(
        CreateWorkspaceMembershipCommand(
            tenant_id=_TENANT,
            workspace_id=_WORKSPACE,
            membership_id=f"membership-{LKW_INDEXING_PRINCIPAL_ID}",
            principal_id=LKW_INDEXING_PRINCIPAL_ID,
            role=WorkspaceMembershipRole.MEMBER,
            status=MembershipStatus.SUSPENDED,
        )
    )
    with pytest.raises(LkwIndexingGovernanceConflictError):
        provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)


def _membership_command(status: object) -> object:
    from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
    from intergrax.contracts.collaborative_work import WorkspaceMembershipRole

    return CreateWorkspaceMembershipCommand(
        tenant_id=_TENANT,
        workspace_id=_WORKSPACE,
        membership_id=f"membership-{LKW_INDEXING_PRINCIPAL_ID}",
        principal_id=LKW_INDEXING_PRINCIPAL_ID,
        role=WorkspaceMembershipRole.MEMBER,
        status=status,  # type: ignore[arg-type]
    )


def _hide_membership_from_the_first_read(repositories: CollaborativeWorkRepositories) -> None:
    """The row exists, but the provisioner's first read misses it: a concurrent create won the race."""
    real_get = repositories.membership.get
    reads: list[object] = []

    def _get(**kwargs: object) -> object:
        reads.append(kwargs)
        return None if len(reads) == 1 else real_get(**kwargs)  # type: ignore[arg-type]

    repositories.membership.get = _get  # type: ignore[method-assign]


def test_a_concurrently_created_row_with_other_content_is_refused_not_accepted() -> None:
    from intergrax.contracts.collaborative_work import MembershipStatus

    repositories = _repositories()
    repositories.membership.create(_membership_command(MembershipStatus.SUSPENDED))  # type: ignore[arg-type]
    _hide_membership_from_the_first_read(repositories)
    with pytest.raises(LkwIndexingGovernanceConflictError, match="status"):
        provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)


def test_a_concurrently_created_row_with_the_expected_content_is_accepted() -> None:
    from intergrax.contracts.collaborative_work import MembershipStatus

    repositories = _repositories()
    repositories.membership.create(_membership_command(MembershipStatus.ACTIVE))  # type: ignore[arg-type]
    _hide_membership_from_the_first_read(repositories)
    provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    assert _decide(_gate(repositories), LKW_INDEXING_OPERATION_ID, tool_id="rag.ingest_document") is PolicyAction.ALLOW


def test_creating_a_new_workspace_still_raises_on_a_conflicting_row() -> None:
    from intergrax.contracts.collaborative_work import MembershipStatus

    repositories = _repositories()
    repositories.membership.create(_membership_command(MembershipStatus.REVOKED))  # type: ignore[arg-type]
    strict = LocalWorkspaceHarnessHostRuntimeComposition(
        tenant_binding=SimpleNamespace(),  # type: ignore[arg-type]
        environment=SimpleNamespace(),  # type: ignore[arg-type]
        document_store=SimpleNamespace(),  # type: ignore[arg-type]
        runtime=SimpleNamespace(),  # type: ignore[arg-type]
        collaborative_work_repositories=repositories,
    )
    with pytest.raises(LkwIndexingGovernanceConflictError):
        strict.provision_workspace_governance(_TENANT, _WORKSPACE)


def test_background_worker_runtime_has_no_permission_source_and_ingest_stays_refused() -> None:
    """The worker keeps only ``.runtime`` (own_indexing_governance off) and passes no evaluator.

    The strict wiring then builds a default ``RuntimePolicyEngine`` (no rule), which denies a
    meaningful side effect by default: even with the profile provisioned by the API host in the shared
    store, the worker process refuses ``rag.ingest_document`` exactly as before this change.
    """
    from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine

    repositories = _repositories()
    provision_lkw_indexing_governance(repositories, tenant_id=_TENANT, workspace_id=_WORKSPACE)
    worker_gate = _gate(repositories, RuntimePolicyEngine())
    assert _decide(worker_gate, LKW_INDEXING_OPERATION_ID, tool_id="rag.ingest_document") is PolicyAction.DENY
