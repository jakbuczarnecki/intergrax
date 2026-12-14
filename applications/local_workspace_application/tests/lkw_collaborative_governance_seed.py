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
from datetime import UTC, datetime

import pytest
from intergrax.applications._shared import harness_meaningful_side_effect_authorization_wiring as mse_wiring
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

from local_workspace_application.host import host_runtime_composition
from local_workspace_application.workspaces.service import ManagedWorkspaceService

# The principal the managed-workspace indexer acts as when the strict gate evaluates the ingest tool
# call, and the per-tool operation id: the gate requires the side-effect action to equal the operation
# profile id, and a tool invocation action is "<canonical prefix>:<tool id>".
LKW_PROOF_PRINCIPAL_ID = "lkw.managed_workspace"
LKW_PROOF_INGEST_OPERATION = f"{CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID}:rag.ingest_document"
LKW_PROOF_INGEST_AUTHORITY_SCOPE = "lkw.proof.ingest"
# The shadow write of the synthesize step: a MEDIUM side-effecting tool the autonomy ASK parks behind
# the canonical human approval (AFS-W3-22-P23). Policy still has to ALLOW it afresh on every attempt.
LKW_PROOF_WRITE_OPERATION = f"{CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID}:workspace.write_file"


def _once(create: Callable[..., object], already_exists: type[Exception]) -> Callable[..., None]:
    """The product provisions the same rows at workspace creation; a seed row that exists stays."""

    def _call(command: object) -> None:
        try:
            create(command)
        except already_exists:
            return

    return _call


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
    _once(core.membership.create, WorkspaceMembershipAlreadyExists)(
        CreateWorkspaceMembershipCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            membership_id=f"membership-{principal_id}",
            principal_id=principal_id,
            role=WorkspaceMembershipRole.MEMBER,
            status=MembershipStatus.ACTIVE,
        )
    )
    _once(core.principal_authority.create, PrincipalAuthorityGrantAlreadyExists)(
        CreatePrincipalAuthorityGrantCommand(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            authority_grant_id=f"grant-{principal_id}",
            principal_id=principal_id,
            authority_scopes=(authority_scope,),
            status=AuthorityGrantStatus.ACTIVE,
        )
    )
    _once(core.policy.create, CollaborativePolicyRuleAlreadyExists)(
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
        _once(core.operation_profile.create, CollaborativeOperationPolicyProfileAlreadyExists)(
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


def lkw_ingest_runtime_policy_evaluator(
    operations: tuple[str, ...] = (LKW_PROOF_INGEST_OPERATION,),
) -> RuntimePolicyBundleEvaluator:
    """Bundle-backed runtime policy: one exact-match ALLOW rule per provisioned action.

    The evaluator stamps the real bundle id, version and digest on every decision; an unmatched
    action stays DENY (``no_matching_rule``). No wildcard.
    """
    bundle = build_immutable_runtime_policy_bundle(
        bundle_id="lkw-proof-runtime-policy",
        version="1",
        rules=[
            PolicyBundleRule(
                rule_id=f"lkw-proof-allow:{operation_id}",
                effect="allow",
                match_action=operation_id,
            )
            for operation_id in operations
        ],
        issued_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    return RuntimePolicyBundleEvaluator(bundle)


def use_lkw_ingest_governance_seed(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tenant_id: str,
    principal_id: str = LKW_PROOF_PRINCIPAL_ID,
    operations: tuple[str, ...] = (LKW_PROOF_INGEST_OPERATION,),
    workspace_ids: tuple[str, ...] = (),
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
        for known_workspace_id in workspace_ids:
            seed_lkw_ingest_governance(
                bundle,
                tenant_id=tenant_id,
                workspace_id=known_workspace_id,
                principal_id=principal_id,
                operations=operations,
            )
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

    # The runtime policy layer is REQUIRED by the profile and denies without a rule: hand the host's
    # public ``runtime_policy_evaluator`` parameter one ALLOW rule per provisioned action, scoped to
    # that exact action (no wildcard).
    evaluator = lkw_ingest_runtime_policy_evaluator(operations)
    original_build = host_runtime_composition.build_harness_host_runtime

    def _build_with_evaluator(*args: object, **kwargs: object):  # noqa: ANN202
        kwargs["runtime_policy_evaluator"] = evaluator
        return original_build(*args, **kwargs)  # type: ignore[arg-type]

    if operations != (LKW_PROOF_INGEST_OPERATION,):
        # Ingest-only runs keep the product evaluator; only extra operations need the seed's own.
        monkeypatch.setattr(host_runtime_composition, "build_harness_host_runtime", _build_with_evaluator)


def use_offline_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the embedding provider call with a deterministic offline vector (test double).

    Once governance admits ingest, the real ``rag.ingest_document`` handler embeds the chunks; no
    embedding server runs in a unit/integration environment. Only the provider call is replaced:
    selection, batching, normalization, the vector store and every assertion stay real, except
    that the provider's retry handling is skipped too (the patched method is the retry wrapper)
    and the vectors are a hash of the text: they carry no semantic meaning, so nothing here
    proves retrieval quality.
    """
    import hashlib

    import numpy as np
    from intergrax.rag.embedding.engine.embedding_engine import EmbeddingEngine

    def _offline_embed(self: object, provider: object, texts: list[str]) -> object:
        rows = [np.frombuffer(hashlib.sha256(t.encode()).digest()[:16], dtype=np.uint8) for t in texts]
        return np.asarray(rows, dtype=np.float32) + 1.0

    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setattr(EmbeddingEngine, "_embed_with_retry", _offline_embed)


def use_offline_lexical_embedding(monkeypatch: pytest.MonkeyPatch, *, dimensions: int = 256) -> None:
    """Replace the embedding provider call with a deterministic hashed bag-of-words and word-pair vector (test double).

    Like ``use_offline_embedding`` only the provider call is replaced, but the vector is built from the
    lowercase word tokens of the text, so texts that share words are close and texts that do not are
    not. That is enough for a proof that a stored chunk is retrievable by words it contains; it is a
    lexical stand-in, not a semantic model, so nothing here proves semantic retrieval quality.
    """
    import hashlib
    import re

    import numpy as np
    from intergrax.rag.embedding.engine.embedding_engine import EmbeddingEngine

    def _vector(text: str) -> object:
        vector = np.zeros(dimensions, dtype=np.float32)
        words = re.findall(r"[a-z0-9_]+", text.lower())
        # Unigrams plus adjacent word pairs: a verbatim phrase then outranks a text that only shares words.
        for token in [*words, *(f"{a} {b}" for a, b in zip(words, words[1:], strict=False))]:
            bucket = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") % dimensions
            vector[bucket] += 1.0
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def _offline_embed(self: object, provider: object, texts: list[str]) -> object:
        return np.asarray([_vector(t) for t in texts], dtype=np.float32)

    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setattr(EmbeddingEngine, "_embed_with_retry", _offline_embed)
