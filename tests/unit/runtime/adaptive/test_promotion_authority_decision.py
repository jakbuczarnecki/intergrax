# © Artur Czarnecki. All rights reserved.

"""AHS-XP-04: scope-bound promotion decision, forged gates, artifact type and human decision fail closed."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.adaptation_executor import AdaptationExecutor
from intergrax.runtime.adaptive.adaptation_models import (
    AdaptationProposalCandidate,
    AdaptationProposalPackage,
)
from intergrax.runtime.adaptive.contracts import (
    ProfileArtifactType,
    ProfileVersionDraft,
    ProfileVersionStatus,
)
from intergrax.runtime.adaptive.policy_learning_approval import (
    InMemoryPolicyLearningApprovalStore,
    PolicyLearningApprovalRequiredError,
)
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import InMemoryAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import InMemoryProfileActivePointerStore
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.adaptive.promotion_authority import (
    issue_promotion_decision,
    package_digest,
    verify_promotion_decision,
)
from intergrax.runtime.architecture.adaptive_governance import (
    AdaptiveAuthorityLevel,
    AdaptiveLoopEnvelope,
    AdaptiveLoopGateResult,
    AdaptiveLoopKind,
    AdaptiveLoopProposal,
)
from tests.unit.runtime.adaptive.promotion_support import EVIDENCE, LEDGER

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

_T = "tenant_a"
_TC = "echo.basic"
_V = "draft-v1"
_P = "prop_01"


def _package(
    *,
    human: bool = False,
    kind: AdaptiveLoopKind = AdaptiveLoopKind.ROUTING_TUNING,
    artifact_type: ProfileArtifactType = ProfileArtifactType.RAG,
    envelope_passed: bool = True,
    passed_all_gates: bool = True,
    version_id: str = _V,
) -> AdaptationProposalPackage:
    envelope = AdaptiveLoopEnvelope(
        loop_id="loop-1",
        kind=kind,
        max_iterations=5,
        max_delta_percent=10.0,
        authority=AdaptiveAuthorityLevel.RECOMMEND,
        requires_human_approval=human,
        cooldown_seconds=3600,
    )
    return LEDGER.register(
        AdaptationProposalPackage(
            proposal_id=_P,
            candidate=AdaptationProposalCandidate(
                loop_id=envelope.loop_id,
                source_engine="e",
                proposal=AdaptiveLoopProposal(
                    envelope=envelope,
                    proposed_change_summary="s",
                    human_approver_id="h" if human else None,
                ),
                profile_draft=ProfileVersionDraft(
                    version_id=version_id,
                    artifact_type=artifact_type,
                    artifact_payload={"a": 1},
                ),
            ),
            envelope_gate=AdaptiveLoopGateResult(loop_id=envelope.loop_id, passed=envelope_passed),
            passed_all_gates=passed_all_gates,
            capability_gate_passed=True,
            golden_scenario_gate_passed=True,
        )
    )


def _build(*, with_approval_store: bool = True):
    store = InMemoryProfileVersionStore()
    pointers = InMemoryProfileActivePointerStore()
    approvals = InMemoryPolicyLearningApprovalStore() if with_approval_store else None
    executor = AdaptationExecutor(
        issued_ledger=LEDGER,
        evidence_store=EVIDENCE,
        profile_store=store,
        pointer_store=pointers,
        lifecycle_manager=ProfileVersionLifecycleManager(store),
        mutation_store=InMemoryAdaptiveProfileMutationStore(version_store=store, pointer_store=pointers),
        approval_store=approvals,
    )
    return executor, store, pointers, approvals


def _assert_untouched(store, pointers, version_id=_V, artifact_type=ProfileArtifactType.RAG) -> None:
    assert store.get(version_id).status == ProfileVersionStatus.SHADOW
    assert pointers.get_pointer(tenant_id=_T, task_class=_TC, artifact_type=artifact_type) is None


def _apply(executor, package, **kw):
    args = {"tenant_id": _T, "task_class": _TC, "version_id": _V, "expected_active_version_id": None}
    args.update(kw)
    return executor.apply(package, **args)


def test_forged_gate_flag_is_refused() -> None:
    executor, store, pointers, _ = _build()
    executor.shadow(_package(), tenant_id=_T, task_class=_TC)
    forged = _package(envelope_passed=False, passed_all_gates=True)
    with pytest.raises(ValueError, match="failed governance gates"):
        _apply(executor, forged)
    _assert_untouched(store, pointers)


def test_forged_gate_flag_is_refused_in_shadow() -> None:
    executor, store, _pointers, _ = _build()
    forged = _package(envelope_passed=False, passed_all_gates=True)
    with pytest.raises(ValueError, match="failed governance gates"):
        executor.shadow(forged, tenant_id=_T, task_class=_TC)
    assert store.get(_V) is None


def test_canary_refuses_artifact_type_mismatch() -> None:
    executor, store, _pointers, _ = _build()
    executor.shadow(_package(), tenant_id=_T, task_class=_TC)
    with pytest.raises(ValueError, match="artifact_type mismatch"):
        executor.canary(
            tenant_id=_T,
            task_class=_TC,
            version_id=_V,
            artifact_type=ProfileArtifactType.LLM_ROUTING,
        )
    assert store.get(_V).status == ProfileVersionStatus.SHADOW


def test_unpassed_gates_refused_without_decision() -> None:
    executor, store, pointers, _ = _build()
    executor.shadow(_package(), tenant_id=_T, task_class=_TC)
    with pytest.raises(ValueError, match="failed governance gates"):
        _apply(executor, _package(passed_all_gates=False))
    _assert_untouched(store, pointers)


def test_artifact_type_mismatch_refused() -> None:
    executor, store, pointers, _ = _build()
    executor.shadow(_package(), tenant_id=_T, task_class=_TC)
    with pytest.raises(ValueError, match="artifact_type mismatch"):
        _apply(executor, _package(artifact_type=ProfileArtifactType.LLM_ROUTING))
    _assert_untouched(store, pointers)


def test_decision_is_bound_to_exact_version_tenant_task_and_package() -> None:
    executor, store, pointers, _ = _build()
    package = _package()
    executor.shadow(package, tenant_id=_T, task_class=_TC)
    decision = executor.decide_promotion(package, tenant_id=_T, task_class=_TC, version_id=_V)

    other = _package(version_id="draft-v2")
    executor.shadow(other, tenant_id=_T, task_class=_TC)
    with pytest.raises(ValueError, match="mismatch|does not match"):
        _apply(executor, other, version_id="draft-v2", decision=decision)
    LEDGER.register(package)
    with pytest.raises(ValueError, match="tenant mismatch"):
        _apply(executor, package, tenant_id="tenant_b", decision=decision)
    with pytest.raises(ValueError, match="task_class mismatch"):
        _apply(executor, package, task_class="echo.other", decision=decision)
    tampered = package.model_copy(update={"gate_reasons": ["changed after decision"]})
    with pytest.raises(ValueError, match="does not match the proposal package|differs from the package issued"):
        _apply(executor, tampered, decision=decision)
    _assert_untouched(store, pointers)

    result = _apply(executor, package, decision=decision)
    assert result.applied_version_id == _V


def test_decide_promotion_refuses_failed_gates() -> None:
    executor, _store, _pointers, _ = _build()
    executor.shadow(_package(), tenant_id=_T, task_class=_TC)
    with pytest.raises(ValueError, match="failed governance gates"):
        executor.decide_promotion(_package(passed_all_gates=False), tenant_id=_T, task_class=_TC, version_id=_V)


def test_required_human_decision_fails_closed_when_not_recorded() -> None:
    executor, store, pointers, _ = _build()
    package = _package(human=True)
    executor.shadow(package, tenant_id=_T, task_class=_TC)
    with pytest.raises(PolicyLearningApprovalRequiredError):
        executor.decide_promotion(package, tenant_id=_T, task_class=_TC, version_id=_V)
    with pytest.raises(PolicyLearningApprovalRequiredError):
        _apply(executor, package)
    _assert_untouched(store, pointers)


def test_required_human_decision_fails_closed_without_approval_store() -> None:
    executor, store, pointers, _ = _build(with_approval_store=False)
    package = _package(kind=AdaptiveLoopKind.POLICY_LEARNING, human=True)
    executor.shadow(package, tenant_id=_T, task_class=_TC)
    with pytest.raises(PolicyLearningApprovalRequiredError):
        _apply(executor, package)
    _assert_untouched(store, pointers)


def test_human_approval_from_another_tenant_grants_nothing() -> None:
    executor, store, pointers, approvals = _build()
    package = _package(human=True)
    executor.shadow(package, tenant_id=_T, task_class=_TC)
    approvals.record_approval(_P, tenant_id="tenant_b", approver_id="h")
    with pytest.raises(PolicyLearningApprovalRequiredError):
        _apply(executor, package)
    _assert_untouched(store, pointers)


def test_recorded_human_decision_allows_apply() -> None:
    executor, _store, _pointers, approvals = _build()
    package = _package(human=True)
    executor.shadow(package, tenant_id=_T, task_class=_TC)
    approvals.record_approval(_P, tenant_id=_T, approver_id="h")
    decision = executor.decide_promotion(package, tenant_id=_T, task_class=_TC, version_id=_V)
    assert decision.human_decision_required and decision.human_decision_recorded
    assert _apply(executor, package, decision=decision).applied_version_id == _V


def test_rollback_checks_scope_of_expected_version() -> None:
    executor, store, _pointers, _ = _build()
    package = _package()
    executor.shadow(package, tenant_id=_T, task_class=_TC)
    _apply(executor, package)
    with pytest.raises(ValueError, match="tenant mismatch"):
        executor.rollback(
            tenant_id="tenant_b",
            task_class=_TC,
            artifact_type=ProfileArtifactType.RAG,
            expected_active_version_id=_V,
        )
    with pytest.raises(ValueError, match="artifact_type mismatch"):
        executor.rollback(
            tenant_id=_T,
            task_class=_TC,
            artifact_type=ProfileArtifactType.LLM_ROUTING,
            expected_active_version_id=_V,
        )
    assert store.get(_V).status == ProfileVersionStatus.ACTIVE


def test_digest_mismatch_is_refused_by_the_decision_verifier() -> None:
    package = _package()
    decision = issue_promotion_decision(
        package,
        tenant_id=_T,
        task_class=_TC,
        artifact_type=ProfileArtifactType.RAG,
        version_id=_V,
        approval_store=None,
    )
    tampered = package.model_copy(update={"gate_reasons": ["changed after decision"]})
    assert package_digest(tampered) != decision.package_digest
    with pytest.raises(ValueError, match="does not match the proposal package"):
        verify_promotion_decision(
            decision,
            tampered,
            tenant_id=_T,
            task_class=_TC,
            artifact_type=ProfileArtifactType.RAG,
            version_id=_V,
            approval_store=None,
        )
    verify_promotion_decision(
        decision,
        package,
        tenant_id=_T,
        task_class=_TC,
        artifact_type=ProfileArtifactType.RAG,
        version_id=_V,
        approval_store=None,
    )


def test_digest_mismatch_promotes_nothing_even_when_the_changed_package_is_issued() -> None:
    executor, store, pointers, _ = _build()
    package = _package()
    executor.shadow(package, tenant_id=_T, task_class=_TC)
    decision = executor.decide_promotion(package, tenant_id=_T, task_class=_TC, version_id=_V)
    tampered = LEDGER.register(package.model_copy(update={"gate_reasons": ["changed after decision"]}))
    with pytest.raises(ValueError, match="does not match the proposal package"):
        _apply(executor, tampered, decision=decision)
    _assert_untouched(store, pointers)
