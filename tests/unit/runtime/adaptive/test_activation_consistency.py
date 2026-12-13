# © Artur Czarnecki. All rights reserved.

"""AHS-XP-06 AHI-ACTIVATION-CONSISTENCY-INTEGRITY: CAS, idempotency, reconciliation, rollback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.activation_consistency import (
    ActivationOperation,
    ActivationOperationConflictError,
    ActivationOperationKind,
    ActivationOperationState,
)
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
from intergrax.runtime.adaptive.policy_learning_approval import InMemoryPolicyLearningApprovalStore
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import (
    InMemoryAdaptiveProfileMutationStore,
    SQLiteAdaptiveProfileMutationStore,
)
from intergrax.runtime.adaptive.profile_pointer_store import (
    InMemoryProfileActivePointerStore,
    ProfileActivePointerConflictError,
    SQLiteProfileActivePointerStore,
)
from intergrax.runtime.adaptive.profile_version_store import (
    InMemoryProfileVersionStore,
    SQLiteProfileVersionStore,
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

_TENANT = "tenant_a"
_TASK_CLASS = "echo.basic"
_RAG = ProfileArtifactType.RAG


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
                    version_id=version_id,
                    artifact_type=_RAG,
                    artifact_payload={"selected_arm": version_id},
                ),
            ),
            envelope_gate=AdaptiveLoopGateResult(loop_id=envelope.loop_id, passed=True),
            passed_all_gates=True,
            capability_gate_passed=True,
            golden_scenario_gate_passed=True,
        )
    )


@dataclass
class _Harness:
    executor: AdaptationExecutor
    restart: Callable[[], AdaptationExecutor]
    version_store: InMemoryProfileVersionStore | SQLiteProfileVersionStore
    pointer_store: InMemoryProfileActivePointerStore | SQLiteProfileActivePointerStore
    atomic: bool = False

    def active(self) -> str | None:
        pointer = self.pointer_store.get_pointer(tenant_id=_TENANT, task_class=_TASK_CLASS, artifact_type=_RAG)
        return None if pointer is None else pointer.active_version_id

    def status(self, version_id: str) -> ProfileVersionStatus:
        record = self.version_store.get(version_id)
        assert record is not None
        return record.status


def _memory_harness() -> _Harness:
    versions = InMemoryProfileVersionStore()
    pointers = InMemoryProfileActivePointerStore()
    mutation = InMemoryAdaptiveProfileMutationStore(version_store=versions, pointer_store=pointers)
    executor = AdaptationExecutor(
        issued_ledger=LEDGER,
        evidence_store=EVIDENCE,
        profile_store=versions,
        pointer_store=pointers,
        lifecycle_manager=ProfileVersionLifecycleManager(versions),
        mutation_store=mutation,
        approval_store=InMemoryPolicyLearningApprovalStore(),
    )
    return _Harness(executor, lambda: executor, versions, pointers)


def _sqlite_harness(db_path: Path) -> _Harness:
    def build() -> _Harness:
        versions = SQLiteProfileVersionStore(db_path=db_path)
        pointers = SQLiteProfileActivePointerStore(db_path=db_path)
        executor = AdaptationExecutor(
            issued_ledger=LEDGER,
            evidence_store=EVIDENCE,
            profile_store=versions,
            pointer_store=pointers,
            lifecycle_manager=ProfileVersionLifecycleManager(versions),
            mutation_store=SQLiteAdaptiveProfileMutationStore(db_path=db_path),
            approval_store=InMemoryPolicyLearningApprovalStore(),
        )
        return _Harness(executor, lambda: build().executor, versions, pointers, atomic=True)

    return build()


@pytest.fixture(params=["memory", "sqlite"])
def harness(request: pytest.FixtureRequest, tmp_path: Path) -> _Harness:
    return _memory_harness() if request.param == "memory" else _sqlite_harness(tmp_path / "ahi.db")


def _shadow(h: _Harness, version_id: str, proposal_id: str) -> AdaptationProposalPackage:
    package = _package(version_id, proposal_id)
    h.executor.shadow(package, tenant_id=_TENANT, task_class=_TASK_CLASS)
    return package


def _apply(
    h: _Harness,
    package: AdaptationProposalPackage,
    *,
    expected: str | None,
    operation_id: str | None,
    executor: AdaptationExecutor | None = None,
):
    return (executor or h.executor).apply(
        package,
        tenant_id=_TENANT,
        task_class=_TASK_CLASS,
        version_id=package.candidate.profile_draft.version_id,
        expected_active_version_id=expected,
        operation_id=operation_id,
    )


def _two_versions(h: _Harness) -> tuple[AdaptationProposalPackage, AdaptationProposalPackage]:
    return _shadow(h, "v1", "p1"), _shadow(h, "v2", "p2")


def test_stale_expected_version_is_refused_and_recorded(harness: _Harness) -> None:
    p1, p2 = _two_versions(harness)
    _apply(harness, p1, expected=None, operation_id="op-1")

    with pytest.raises(ProfileActivePointerConflictError):
        _apply(harness, p2, expected=None, operation_id="op-2")

    assert harness.active() == "v1"
    assert harness.status("v2") == ProfileVersionStatus.SHADOW
    operation = harness.executor._mutation_store.get_activation("op-2")
    assert operation is not None and operation.state == ActivationOperationState.ABORTED


def test_repeated_operation_identity_is_idempotent(harness: _Harness) -> None:
    p1, p2 = _two_versions(harness)
    _apply(harness, p1, expected=None, operation_id="op-1")
    first = _apply(harness, p2, expected="v1", operation_id="op-2")

    again = _apply(harness, p2, expected="v1", operation_id="op-2")

    assert again == first
    assert harness.active() == "v2"
    assert harness.status("v2") == ProfileVersionStatus.ACTIVE
    assert harness.status("v1") == ProfileVersionStatus.RETIRED
    pointer = harness.pointer_store.get_pointer(tenant_id=_TENANT, task_class=_TASK_CLASS, artifact_type=_RAG)
    assert pointer is not None and pointer.previous_version_id == "v1"


def test_operation_identity_reused_with_other_parameters_is_refused(harness: _Harness) -> None:
    p1, p2 = _two_versions(harness)
    _apply(harness, p1, expected=None, operation_id="op-1")

    with pytest.raises(ActivationOperationConflictError, match="different parameters"):
        _apply(harness, p2, expected="v1", operation_id="op-1")

    assert harness.active() == "v1"
    assert harness.status("v2") == ProfileVersionStatus.SHADOW


def test_commit_without_begun_operation_is_refused(harness: _Harness) -> None:
    p1, _ = _two_versions(harness)

    with pytest.raises(ActivationOperationConflictError, match="Unknown activation operation"):
        harness.executor._mutation_store.commit_apply(
            tenant_id=_TENANT,
            task_class=_TASK_CLASS,
            artifact_type=_RAG,
            target_version_id="v1",
            expected_active_version_id=None,
            operation_id="never-begun",
        )

    assert harness.active() is None
    assert harness.status("v1") == ProfileVersionStatus.SHADOW


def test_crash_before_swap_reconciles_and_retry_succeeds(harness: _Harness) -> None:
    p1, p2 = _two_versions(harness)
    _apply(harness, p1, expected=None, operation_id="op-1")
    # Stage 1 recorded, process dies before the swap.
    harness.executor._mutation_store.begin_activation(
        ActivationOperation(
            operation_id="op-2",
            kind=ActivationOperationKind.APPLY,
            tenant_id=_TENANT,
            task_class=_TASK_CLASS,
            artifact_type=_RAG,
            target_version_id="v2",
            expected_active_version_id="v1",
        )
    )

    restarted = harness.restart()
    reports = restarted.reconcile_activations()

    assert [(r.operation_id, r.outcome, r.consistent) for r in reports] == [
        ("op-2", ActivationOperationState.ABORTED, True)
    ]
    assert harness.active() == "v1"
    assert harness.status("v1") == ProfileVersionStatus.ACTIVE
    _apply(harness, p2, expected="v1", operation_id="op-2", executor=restarted)
    assert harness.active() == "v2"


def test_crash_after_swap_reconciles_to_committed(harness: _Harness) -> None:
    p1, p2 = _two_versions(harness)
    _apply(harness, p1, expected=None, operation_id="op-1")
    store = harness.executor._mutation_store
    store.begin_activation(
        ActivationOperation(
            operation_id="op-2",
            kind=ActivationOperationKind.APPLY,
            tenant_id=_TENANT,
            task_class=_TASK_CLASS,
            artifact_type=_RAG,
            target_version_id="v2",
            expected_active_version_id="v1",
        )
    )
    # The swap landed but its completion record was lost.
    store.commit_apply(
        tenant_id=_TENANT,
        task_class=_TASK_CLASS,
        artifact_type=_RAG,
        target_version_id="v2",
        expected_active_version_id="v1",
    )

    reports = harness.restart().reconcile_activations()

    # SQLite commits the swap and the record together, so a pending record never means a swap: superseded.
    expected_outcome = ActivationOperationState.ABORTED if harness.atomic else ActivationOperationState.COMMITTED
    assert [(r.outcome, r.consistent) for r in reports] == [(expected_outcome, True)]
    assert harness.active() == "v2"
    assert harness.status("v2") == ProfileVersionStatus.ACTIVE


def test_rollback_restores_recorded_previous_version_idempotently(harness: _Harness) -> None:
    p1, p2 = _two_versions(harness)
    _apply(harness, p1, expected=None, operation_id="op-1")
    _apply(harness, p2, expected="v1", operation_id="op-2")

    def rollback() -> object:
        return harness.executor.rollback(
            tenant_id=_TENANT,
            task_class=_TASK_CLASS,
            artifact_type=_RAG,
            expected_active_version_id="v2",
            operation_id="rb-1",
        )

    restored = rollback()
    assert restored.restored_version_id == "v1"
    assert harness.active() == "v1"
    assert harness.status("v1") == ProfileVersionStatus.ACTIVE
    assert rollback() == restored

    with pytest.raises(ProfileActivePointerConflictError):
        harness.executor.rollback(
            tenant_id=_TENANT,
            task_class=_TASK_CLASS,
            artifact_type=_RAG,
            expected_active_version_id="v2",
            operation_id="rb-stale",
        )
    assert harness.active() == "v1"


def _begin_rollback(h: _Harness, op_id: str, *, target: str, expected: str) -> None:
    h.executor._mutation_store.begin_activation(
        ActivationOperation(
            operation_id=op_id,
            kind=ActivationOperationKind.ROLLBACK,
            tenant_id=_TENANT,
            task_class=_TASK_CLASS,
            artifact_type=_RAG,
            target_version_id=target,
            expected_active_version_id=expected,
        )
    )


def test_crashed_rollback_reconciles_aborted_and_retry_restores_previous(harness: _Harness) -> None:
    p1, p2 = _two_versions(harness)
    _apply(harness, p1, expected=None, operation_id="op-1")
    _apply(harness, p2, expected="v1", operation_id="op-2")
    _begin_rollback(harness, "rb-1", target="v1", expected="v2")

    reports = harness.restart().reconcile_activations()

    assert [(r.outcome, r.consistent) for r in reports] == [(ActivationOperationState.ABORTED, True)]
    assert harness.active() == "v2"
    restored = harness.restart().rollback(
        tenant_id=_TENANT,
        task_class=_TASK_CLASS,
        artifact_type=_RAG,
        expected_active_version_id="v2",
        operation_id="rb-1",
    )
    assert restored.restored_version_id == "v1"


def test_crashed_rollback_superseded_by_apply_is_not_committed(harness: _Harness) -> None:
    p1, p2 = _two_versions(harness)
    p3 = _shadow(harness, "v3", "p3")
    _apply(harness, p1, expected=None, operation_id="op-1")
    _apply(harness, p2, expected="v1", operation_id="op-2")
    _begin_rollback(harness, "rb-1", target="v1", expected="v2")
    # Rollback R (v2 -> v1) crashed; a later apply v2 -> v3 moved the pointer with previous == v2.
    _apply(harness, p3, expected="v2", operation_id="op-3")

    reports = harness.restart().reconcile_activations()

    assert [(r.operation_id, r.outcome) for r in reports] == [("rb-1", ActivationOperationState.ABORTED)]
    assert harness.active() == "v3"
    assert harness.status("v3") == ProfileVersionStatus.ACTIVE


def test_rollback_with_changed_recorded_target_is_refused(harness: _Harness) -> None:
    p1, p2 = _two_versions(harness)
    _apply(harness, p1, expected=None, operation_id="op-1")
    _apply(harness, p2, expected="v1", operation_id="op-2")
    _begin_rollback(harness, "rb-1", target="not-the-previous", expected="v2")

    with pytest.raises(ProfileActivePointerConflictError, match="rollback target"):
        harness.executor.rollback(
            tenant_id=_TENANT,
            task_class=_TASK_CLASS,
            artifact_type=_RAG,
            expected_active_version_id="v2",
            operation_id="rb-1",
        )
    assert harness.active() == "v2"


def test_replay_of_committed_apply_does_not_redecide_promotion(harness: _Harness) -> None:
    p1, _ = _two_versions(harness)
    first = _apply(harness, p1, expected=None, operation_id="op-1")
    forged = p1.model_copy(update={"passed_all_gates": False})

    # A pure replay returns the record; a fresh decision on the forged package would be refused.
    assert _apply(harness, forged, expected=None, operation_id="op-1") == first


def test_concurrent_activations_with_same_expected_version_one_wins(tmp_path: Path) -> None:
    import threading

    h = _sqlite_harness(tmp_path / "race.db")
    p1, p2 = _two_versions(h)
    p3 = _shadow(h, "v3", "p3")
    _apply(h, p1, expected=None, operation_id="op-1")
    barrier = threading.Barrier(2)
    outcomes: dict[str, object] = {}

    def run(name: str, package: AdaptationProposalPackage) -> None:
        executor = h.restart()
        barrier.wait()
        try:
            outcomes[name] = _apply(h, package, expected="v1", operation_id=f"op-{name}", executor=executor)
        except Exception as exc:
            outcomes[name] = exc

    threads = [threading.Thread(target=run, args=("a", p2)), threading.Thread(target=run, args=("b", p3))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    failures = [o for o in outcomes.values() if isinstance(o, Exception)]
    assert len(failures) == 1
    assert isinstance(failures[0], ProfileActivePointerConflictError)
    winner = "v2" if not isinstance(outcomes["a"], Exception) else "v3"
    assert h.active() == winner
    states = {name: h.executor._mutation_store.get_activation(f"op-{name}").state for name in ("a", "b")}
    assert sorted(s.value for s in states.values()) == ["aborted", "committed"]
