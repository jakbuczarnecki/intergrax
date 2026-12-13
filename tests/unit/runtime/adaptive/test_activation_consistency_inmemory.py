# © Artur Czarnecki. All rights reserved.

"""AHS-XP-06 activation consistency invariants on the in-memory store (CI-runnable: no SQLite, no threads)."""

from __future__ import annotations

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
from intergrax.runtime.adaptive.profile_mutation_store import InMemoryAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import (
    InMemoryProfileActivePointerStore,
    ProfileActivePointerConflictError,
)
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.architecture.adaptive_governance import (
    AdaptiveAuthorityLevel,
    AdaptiveLoopEnvelope,
    AdaptiveLoopGateResult,
    AdaptiveLoopKind,
    AdaptiveLoopProposal,
)
from tests.unit.runtime.adaptive.promotion_support import EVIDENCE, LEDGER

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "tenant_a"
_TASK = "echo.basic"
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
                    version_id=version_id, artifact_type=_RAG, artifact_payload={"arm": version_id}
                ),
            ),
            envelope_gate=AdaptiveLoopGateResult(loop_id=envelope.loop_id, passed=True),
            passed_all_gates=True,
            capability_gate_passed=True,
            golden_scenario_gate_passed=True,
        )
    )


class _Stack:
    def __init__(self) -> None:
        self.versions = InMemoryProfileVersionStore()
        self.pointers = InMemoryProfileActivePointerStore()
        self.store = InMemoryAdaptiveProfileMutationStore(version_store=self.versions, pointer_store=self.pointers)
        self.executor = AdaptationExecutor(
            profile_store=self.versions,
            pointer_store=self.pointers,
            lifecycle_manager=ProfileVersionLifecycleManager(self.versions),
            mutation_store=self.store,
            approval_store=InMemoryPolicyLearningApprovalStore(),
            issued_ledger=LEDGER,
            evidence_store=EVIDENCE,
        )
        self.packages = {}
        for vid, pid in (("v1", "p1"), ("v2", "p2"), ("v3", "p3")):
            self.packages[vid] = _package(vid, pid)
            self.executor.shadow(self.packages[vid], tenant_id=_TENANT, task_class=_TASK)

    def apply(self, vid: str, *, expected: str | None, op: str | None):
        return self.executor.apply(
            self.packages[vid],
            tenant_id=_TENANT,
            task_class=_TASK,
            version_id=vid,
            expected_active_version_id=expected,
            operation_id=op,
        )

    def rollback(self, *, expected: str, op: str | None):
        return self.executor.rollback(
            tenant_id=_TENANT,
            task_class=_TASK,
            artifact_type=_RAG,
            expected_active_version_id=expected,
            operation_id=op,
        )

    def active(self) -> str | None:
        pointer = self.pointers.get_pointer(tenant_id=_TENANT, task_class=_TASK, artifact_type=_RAG)
        return None if pointer is None else pointer.active_version_id

    def begin(self, op: str, kind: ActivationOperationKind, *, target: str, expected: str) -> None:
        self.store.begin_activation(
            ActivationOperation(
                operation_id=op,
                kind=kind,
                tenant_id=_TENANT,
                task_class=_TASK,
                artifact_type=_RAG,
                target_version_id=target,
                expected_active_version_id=expected,
            )
        )


def test_stale_expected_version_is_refused_and_recorded() -> None:
    s = _Stack()
    s.apply("v1", expected=None, op="op-1")
    with pytest.raises(ProfileActivePointerConflictError):
        s.apply("v2", expected=None, op="op-2")
    assert s.active() == "v1"
    assert s.store.get_activation("op-2").state == ActivationOperationState.ABORTED


def test_repeated_identity_is_idempotent_and_changed_identity_refused() -> None:
    s = _Stack()
    s.apply("v1", expected=None, op="op-1")
    first = s.apply("v2", expected="v1", op="op-2")
    assert s.apply("v2", expected="v1", op="op-2") == first
    with pytest.raises(ActivationOperationConflictError, match="different parameters"):
        s.apply("v3", expected="v2", op="op-2")
    assert s.active() == "v2"


def test_commit_without_begun_operation_is_refused() -> None:
    s = _Stack()
    with pytest.raises(ActivationOperationConflictError, match="Unknown activation operation"):
        s.store.commit_apply(
            tenant_id=_TENANT,
            task_class=_TASK,
            artifact_type=_RAG,
            target_version_id="v1",
            expected_active_version_id=None,
            operation_id="never-begun",
        )
    assert s.active() is None


def test_crash_before_swap_reconciles_aborted_and_retry_succeeds() -> None:
    s = _Stack()
    s.apply("v1", expected=None, op="op-1")
    s.begin("op-2", ActivationOperationKind.APPLY, target="v2", expected="v1")
    reports = s.executor.reconcile_activations()
    assert [(r.outcome, r.consistent) for r in reports] == [(ActivationOperationState.ABORTED, True)]
    s.apply("v2", expected="v1", op="op-2")
    assert s.active() == "v2"


def test_rollback_restores_previous_idempotently_and_stale_rollback_refused() -> None:
    s = _Stack()
    s.apply("v1", expected=None, op="op-1")
    s.apply("v2", expected="v1", op="op-2")
    restored = s.rollback(expected="v2", op="rb-1")
    assert restored.restored_version_id == "v1"
    assert s.rollback(expected="v2", op="rb-1") == restored
    with pytest.raises(ProfileActivePointerConflictError):
        s.rollback(expected="v2", op="rb-stale")


def test_rollback_superseded_by_apply_is_not_committed() -> None:
    s = _Stack()
    s.apply("v1", expected=None, op="op-1")
    s.apply("v2", expected="v1", op="op-2")
    s.begin("rb-1", ActivationOperationKind.ROLLBACK, target="v1", expected="v2")
    s.apply("v3", expected="v2", op="op-3")
    reports = s.executor.reconcile_activations()
    assert [(r.operation_id, r.outcome) for r in reports] == [("rb-1", ActivationOperationState.ABORTED)]
    assert s.active() == "v3"


def test_rollback_with_changed_target_is_refused() -> None:
    s = _Stack()
    s.apply("v1", expected=None, op="op-1")
    s.apply("v2", expected="v1", op="op-2")
    s.begin("rb-1", ActivationOperationKind.ROLLBACK, target="other", expected="v2")
    with pytest.raises(ProfileActivePointerConflictError, match="rollback target"):
        s.rollback(expected="v2", op="rb-1")
    assert s.active() == "v2"


def test_committed_replay_does_not_redecide_promotion() -> None:
    s = _Stack()
    first = s.apply("v1", expected=None, op="op-1")
    s.packages["v1"] = s.packages["v1"].model_copy(update={"passed_all_gates": False})
    assert s.apply("v1", expected=None, op="op-1") == first


def test_aborted_reconciliation_reports_inconsistent_active_version() -> None:
    s = _Stack()
    s.apply("v1", expected=None, op="op-1")
    s.begin("op-2", ActivationOperationKind.APPLY, target="v2", expected="v1")
    active = s.versions.get("v1")
    s.versions.save_status(active.model_copy(update={"status": ProfileVersionStatus.RETIRED}))

    reports = s.executor.reconcile_activations()

    assert [(r.outcome, r.consistent) for r in reports] == [(ActivationOperationState.ABORTED, False)]


def _crashed_op(s: _Stack, *, reconcile: bool) -> None:
    s.begin("op-1", ActivationOperationKind.APPLY, target="v1", expected=None)
    if reconcile:
        reports = s.executor.reconcile_activations()
        assert [r.outcome for r in reports] == [ActivationOperationState.ABORTED]


@pytest.mark.parametrize("reconcile", [True, False], ids=["aborted", "pending"])
@pytest.mark.parametrize("kind", ["forged", "unissued"])
def test_retry_of_uncommitted_operation_with_bad_package_is_refused_not_replayed(reconcile: bool, kind: str) -> None:
    s = _Stack()
    _crashed_op(s, reconcile=reconcile)
    good = s.packages["v1"]
    if kind == "forged":
        s.packages["v1"] = good.model_copy(update={"passed_all_gates": False})
    else:
        # Same draft, but a proposal the ledger never issued.
        s.packages["v1"] = good.model_copy(update={"proposal_id": "never-issued"})

    with pytest.raises(ValueError):
        s.apply("v1", expected=None, op="op-1")

    assert s.active() is None
    assert s.store.get_activation("op-1").state != ActivationOperationState.COMMITTED
    # The legitimate package still completes the same operation identity.
    s.packages["v1"] = good
    assert s.apply("v1", expected=None, op="op-1").applied_version_id == "v1"
    assert s.store.get_activation("op-1").state == ActivationOperationState.COMMITTED
