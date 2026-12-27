# © Artur Czarnecki. All rights reserved.

"""Lifecycle compare-and-swap, chain, approval binding and replay (SFX-P5-05)."""

from __future__ import annotations

import pytest
from agents.scenario_factory.contracts import ScenarioLifecycleRecord
from agents.scenario_factory.persistence import (
    ApprovalSubject,
    LifecycleStore,
    SfxConflict,
    SfxScope,
    SfxScopeViolation,
    SfxTransitionRejected,
)
from agents.scenario_factory.tests.persistence.support import (
    FOREIGN_SCOPES,
    SCOPE,
    WORK_ITEM,
    Backend,
    Platform,
    at,
    blueprint,
    lifecycle,
)
from intergrax.collaborative_work.repository import CreateCollaborativeDecisionBindingCommand
from intergrax.contracts.collaborative_work import WorkArtifactVersionRef
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    DecisionScope,
    initial_decision_version,
    mint_decision_id,
)
from intergrax.contracts.decision_record import (
    DecisionProposalRef,
    decision_lineage_ref,
    decision_proposal_ref,
    validate_decision_branch_id,
)
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)

pytestmark = pytest.mark.unit


class _Approvals:
    """Test double of the decision owner's read side."""

    def __init__(self, approved: bool) -> None:
        self.approved = approved

    def is_approved(
        self,
        scope: SfxScope,
        proposal: DecisionProposalRef,
        *,
        subject: ApprovalSubject,
        approver_principal_id: str,
    ) -> bool:
        return self.approved


def _proposal() -> DecisionProposalRef:
    identity = DecisionIdentity(
        decision_id=mint_decision_id(),
        version=initial_decision_version(),
        scope=DecisionScope(namespace="sfx", subject="ref1"),
        tenant_id=SCOPE.tenant_id,
        execution=DecisionExecutionLineage(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
    )
    lineage = decision_lineage_ref(identity.version, validate_decision_branch_id("main"))
    return decision_proposal_ref(identity=identity, lineage_ref=lineage)


def _seed_binding(backend: Backend, artifact_id: str) -> None:
    """Fixture data only; the product writes bindings through ``ScenarioApprovalService``."""
    backend.bindings.create(
        CreateCollaborativeDecisionBindingCommand(
            tenant_id=SCOPE.tenant_id,
            workspace_id=SCOPE.workspace_id,
            binding_id="binding-1",
            work_item_id=WORK_ITEM,
            work_artifact_version=WorkArtifactVersionRef(
                tenant_id=SCOPE.tenant_id,
                workspace_id=SCOPE.workspace_id,
                work_item_id=WORK_ITEM,
                work_artifact_id=artifact_id,
                work_artifact_version_id=f"{artifact_id}:v1",
            ),
            decision_proposal=_proposal(),
            created_by_principal_id="user-1",
            created_at=at(10),
        )
    )


def _to_blueprinted(store: LifecycleStore) -> ScenarioLifecycleRecord:
    head: ScenarioLifecycleRecord | None = None
    for state in ("DRAFT", "DISCOVERED", "SPECIFIED", "BLUEPRINTED"):
        head = lifecycle(head, state)
        store.append(SCOPE, head)
    assert head is not None
    return head


def test_history_replays_the_state_after_restart(platform: Platform, backend: Backend) -> None:
    head = _to_blueprinted(LifecycleStore(backend.records))

    reopened = LifecycleStore(platform.open().records)

    events = reopened.history(SCOPE, "ref1")
    assert [event.to for event in events] == ["DRAFT", "DISCOVERED", "SPECIFIED", "BLUEPRINTED"]
    assert reopened.current(SCOPE, "ref1") == head == events[-1]


def test_stale_writer_gets_a_conflict_and_changes_nothing(backend: Backend) -> None:
    store = LifecycleStore(backend.records)
    draft = lifecycle(None, "DRAFT")
    store.append(SCOPE, draft)
    winner = lifecycle(draft, "DISCOVERED", reason="first")
    store.append(SCOPE, winner)

    with pytest.raises(SfxConflict):
        store.append(SCOPE, lifecycle(draft, "DISCOVERED", reason="second"))
    with pytest.raises(SfxConflict):
        store.append(SCOPE, draft)
    assert store.history(SCOPE, "ref1") == (draft, winner)


def test_event_must_start_from_the_current_state(backend: Backend) -> None:
    store = LifecycleStore(backend.records)
    draft = lifecycle(None, "DRAFT")
    store.append(SCOPE, draft)

    with pytest.raises(SfxTransitionRejected):
        store.append(SCOPE, lifecycle(draft, "SPECIFIED", from_state="DISCOVERED"))


@pytest.mark.parametrize("approved", [True, False, None])
def test_approval_needs_a_binding_of_the_exact_version(backend: Backend, approved: bool | None) -> None:
    reader = None if approved is None else _Approvals(approved)
    store = LifecycleStore(backend.records, approvals=reader)
    head = _to_blueprinted(store)
    subject = blueprint(1)
    backend.records.append(SCOPE, subject)
    _seed_binding(backend, subject.artifact_id)
    event = lifecycle(head, "APPROVED", subject_artifact_ref=subject.artifact_ref(), decision_binding_ref="binding-1")

    if approved:
        store.append(SCOPE, event)
        assert store.current(SCOPE, "ref1") == event
    else:
        with pytest.raises(SfxTransitionRejected):
            store.append(SCOPE, event)
        assert store.current(SCOPE, "ref1") == head


def test_binding_of_another_version_is_refused(backend: Backend) -> None:
    store = LifecycleStore(backend.records, approvals=_Approvals(True))
    head = _to_blueprinted(store)
    backend.records.append(SCOPE, blueprint(1))
    _seed_binding(backend, "sfx:ref1:blueprint")
    newer = blueprint(2)
    backend.records.append(SCOPE, newer)

    with pytest.raises(SfxTransitionRejected):
        store.append(
            SCOPE,
            lifecycle(head, "APPROVED", subject_artifact_ref=newer.artifact_ref(), decision_binding_ref="binding-1"),
        )


@pytest.mark.parametrize("foreign", FOREIGN_SCOPES)
def test_lifecycle_is_isolated(backend: Backend, foreign: SfxScope) -> None:
    store = LifecycleStore(backend.records)
    draft = lifecycle(None, "DRAFT")
    store.append(SCOPE, draft)

    assert store.current(foreign, "ref1") is None
    assert store.history(foreign, "ref1") == ()
    with pytest.raises(SfxScopeViolation):
        store.append(foreign, lifecycle(draft, "DISCOVERED"))
