# © Artur Czarnecki. All rights reserved.

"""AHS-XP-06: the governed AHI path passes operation identity; composition reconciles on SQLite."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from intergrax.applications._shared.adaptive_wiring import wire_adaptive_profile
from intergrax.applications.contracts.environment_profile import AdaptiveProfile, ApplicationEnvironmentProfile
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.control_plane_mutation import ControlPlaneMutationRequest
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.adaptive.activation_consistency import (
    ActivationOperation,
    ActivationOperationKind,
    ActivationOperationState,
)
from intergrax.runtime.adaptive.adaptation_executor import AdaptationExecutor
from intergrax.runtime.adaptive.adaptation_models import (
    AdaptationProposalCandidate,
    AdaptationProposalPackage,
)
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft
from intergrax.runtime.adaptive.policy_learning_approval import InMemoryPolicyLearningApprovalStore
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import (
    InMemoryAdaptiveProfileMutationStore,
    SQLiteAdaptiveProfileMutationStore,
)
from intergrax.runtime.adaptive.profile_pointer_store import InMemoryProfileActivePointerStore
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.architecture.adaptive_governance import (
    AdaptiveAuthorityLevel,
    AdaptiveLoopEnvelope,
    AdaptiveLoopGateResult,
    AdaptiveLoopKind,
    AdaptiveLoopProposal,
)
from intergrax.runtime.architecture.runtime_governance_bridge import RuntimeArchitectureGovernanceBridge
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from tests.unit.runtime.adaptive.promotion_support import EVIDENCE, LEDGER

# Not in CI: SQLite and threading are excluded from the CI gate selection (`no_ci` policy,
# scripts/ci/check_ci_gate_test_purity.py); the rest of the AHI executor tests carry the same marker.
pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

_TENANT = "tenant-a"
_TASK_CLASS = "echo.basic"
_RAG = ProfileArtifactType.RAG


@dataclass
class _Allow:
    calls: list[ControlPlaneMutationRequest] = field(default_factory=list)

    def evaluate(self, request: ControlPlaneMutationRequest) -> PolicyDecision:
        self.calls.append(request)
        return PolicyDecision(action=PolicyAction.ALLOW, reason="ok")


def _package(version_id: str, proposal_id: str) -> AdaptationProposalPackage:
    envelope = AdaptiveLoopEnvelope(
        loop_id="routing-tuning-echo.basic",
        kind=AdaptiveLoopKind.ROUTING_TUNING,
        max_iterations=5,
        max_delta_percent=10.0,
        authority=AdaptiveAuthorityLevel.RECOMMEND,
        requires_human_approval=False,
        cooldown_seconds=3600,
    )
    return LEDGER.register(
        AdaptationProposalPackage(
            proposal_id=proposal_id,
            candidate=AdaptationProposalCandidate(
                loop_id=envelope.loop_id,
                source_engine="routing_tuning",
                proposal=AdaptiveLoopProposal(envelope=envelope, proposed_change_summary="shift"),
                profile_draft=ProfileVersionDraft(
                    version_id=version_id, artifact_type=_RAG, artifact_payload={"arm": version_id}
                ),
            ),
            envelope_gate=AdaptiveLoopGateResult(loop_id=envelope.loop_id, passed=True),
            passed_all_gates=True,
            capability_gate_passed=True,
            golden_scenario_gate_passed=True,
        )
    )


def _principal() -> RequestIdentity:
    return RequestIdentity(
        tenant_id=_TENANT,
        user_id="operator-1",
        principal_type=PrincipalType.USER,
        auth_subject="operator-1",
    )


def _stack():
    versions = InMemoryProfileVersionStore()
    pointers = InMemoryProfileActivePointerStore()
    executor = AdaptationExecutor(
        profile_store=versions,
        pointer_store=pointers,
        lifecycle_manager=ProfileVersionLifecycleManager(versions),
        mutation_store=InMemoryAdaptiveProfileMutationStore(version_store=versions, pointer_store=pointers),
        approval_store=InMemoryPolicyLearningApprovalStore(),
        issued_ledger=LEDGER,
        evidence_store=EVIDENCE,
    )
    bridge = RuntimeArchitectureGovernanceBridge(
        mutation_authorization_boundary=ControlPlaneMutationAuthorizationBoundary(evaluator=_Allow())
    )
    return bridge, executor, pointers


def _apply(bridge, executor, pointers, package, mutation_id):
    return bridge.apply_approved(
        package,
        executor=executor,
        pointer_store=pointers,
        principal=_principal(),
        mutation_id=mutation_id,
        tenant_id=_TENANT,
        task_class=_TASK_CLASS,
        version_id=package.candidate.profile_draft.version_id,
    )


def test_governed_apply_records_operation_and_replays_by_mutation_id() -> None:
    bridge, executor, pointers = _stack()
    p1 = _package("v1", "p1")
    executor.shadow(p1, tenant_id=_TENANT, task_class=_TASK_CLASS)

    first = _apply(bridge, executor, pointers, p1, "mut-1")
    operation = executor.get_activation(f"{_TENANT}/apply/mut-1")
    assert operation is not None and operation.state == ActivationOperationState.COMMITTED

    again = _apply(bridge, executor, pointers, p1, "mut-1")
    assert again.apply_result == first.apply_result


def test_governed_rollback_records_operation_and_replays_by_mutation_id() -> None:
    bridge, executor, pointers = _stack()
    p1, p2 = _package("v1", "p1"), _package("v2", "p2")
    for package in (p1, p2):
        executor.shadow(package, tenant_id=_TENANT, task_class=_TASK_CLASS)
    _apply(bridge, executor, pointers, p1, "mut-1")
    _apply(bridge, executor, pointers, p2, "mut-2")

    def rollback():
        return bridge.rollback_profile(
            executor=executor,
            pointer_store=pointers,
            principal=_principal(),
            mutation_id="mut-rb",
            tenant_id=_TENANT,
            task_class=_TASK_CLASS,
            artifact_type=_RAG,
        )

    first = rollback()
    operation = executor.get_activation(f"{_TENANT}/rollback/mut-rb")
    assert operation is not None
    assert operation.state == ActivationOperationState.COMMITTED
    assert operation.target_version_id == "v1"
    assert first.rollback_result.restored_version_id == "v1"
    assert rollback().rollback_result == first.rollback_result


def test_wiring_uses_sqlite_store_and_reconciles_pending_operations_on_start(tmp_path: Path) -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="lab.adaptive").model_copy(
        update={
            "adaptive_profile": AdaptiveProfile(
                enabled=True,
                mode="shadow",
                adaptive_profile_db_path=tmp_path / "adaptive_harness.db",
                signal_store_path=tmp_path / "signals.db",
            )
        }
    )
    first = wire_adaptive_profile(env, tenant_id=_TENANT).adaptation_executor
    assert first is not None
    assert isinstance(first._mutation_store, SQLiteAdaptiveProfileMutationStore)
    first._mutation_store.begin_activation(
        ActivationOperation(
            operation_id="crashed-op",
            kind=ActivationOperationKind.APPLY,
            tenant_id=_TENANT,
            task_class=_TASK_CLASS,
            artifact_type=_RAG,
            target_version_id="v1",
            expected_active_version_id=None,
        )
    )
    assert first.get_activation("crashed-op").state == ActivationOperationState.PENDING

    restarted = wire_adaptive_profile(env, tenant_id=_TENANT).adaptation_executor

    assert restarted is not None
    assert restarted.get_activation("crashed-op").state == ActivationOperationState.ABORTED
