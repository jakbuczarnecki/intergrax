# © Artur Czarnecki. All rights reserved.

"""IIS-W2-06: durable accepted-goal revisions before the first run."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalChange,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
    revise_accepted_goal,
)
from intergrax.contracts.actor_identity import ActorIdentity, ActorKind
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.runtime.long_running.accepted_goal_store import (
    AcceptedGoalStoreError,
    AcceptedGoalStoreRefusal,
    DocumentAcceptedGoalStore,
)

pytestmark = pytest.mark.unit

_TENANT = "tenant-a"
_HUMAN = ActorIdentity(kind=ActorKind.USER, actor_id="user-1", tenant_id=_TENANT)


def _goal() -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=_TENANT,
        revision=1,
        parent=None,
        objective="find the note",
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=GoalCriterionId("note-found"),
                statement="the note is found",
                mandatory=True,
                verification_stage_kind=VerificationStageKind("receipt"),
                verification_ref="check:note",
                evidence_expectation="cited receipt",
            ),
        ),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:1",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=datetime(2026, 12, 31, tzinfo=UTC),
    )


def _next(goal: AcceptedGoal, objective: str) -> AcceptedGoal:
    return revise_accepted_goal(
        goal,
        GoalChange(
            goal_id=goal.goal_id,
            tenant_id=goal.tenant_id,
            expected_revision=goal.revision,
            accepted_by_kind=ActorKind.USER,
            accepted_by_actor_id="user-1",
            accepted_at=goal.accepted_at,
            objective=objective,
        ),
    )


def _accept(store: DocumentAcceptedGoalStore, goal: AcceptedGoal, actor: ActorIdentity = _HUMAN) -> None:
    store.accept(goal, actor=actor, human_submission_ref="submission:1")


def _refused(reason: AcceptedGoalStoreRefusal, action) -> None:
    with pytest.raises(AcceptedGoalStoreError) as refused:
        action()
    assert refused.value.reason is reason


def _load(store: DocumentAcceptedGoalStore, goal: AcceptedGoal, tenant_id: str = _TENANT):
    return store.load_current_accepted_goal(tenant_id=tenant_id, goal_id=goal.goal_id)


def _record(documents: InMemoryDocumentStore, goal: AcceptedGoal) -> DocumentRecord:
    ((partition, row),) = [key for key in documents._rows if key[1] == goal.goal_id]
    found = documents.get(partition, row)
    assert found is not None
    return found


def test_revisions_survive_a_reopened_store_and_the_latest_is_current() -> None:
    documents = InMemoryDocumentStore()
    first = _goal()
    second = _next(first, "find the other note")
    _accept(DocumentAcceptedGoalStore(documents), first)
    _accept(DocumentAcceptedGoalStore(documents), second)

    assert _load(DocumentAcceptedGoalStore(documents), first) == second
    assert len(_record(documents, first).data["revisions"]) == 2


def test_reaccepting_a_recorded_digest_changes_nothing() -> None:
    documents = InMemoryDocumentStore()
    store = DocumentAcceptedGoalStore(documents)
    first = _goal()
    _accept(store, first)
    _accept(store, _next(first, "other"))
    before = _record(documents, first).data

    _accept(store, first)

    assert _record(documents, first).data == before


def test_stale_skipped_and_competing_revisions_are_refused() -> None:
    store = DocumentAcceptedGoalStore(InMemoryDocumentStore())
    first = _goal()
    second = _next(first, "second")
    _refused(AcceptedGoalStoreRefusal.CONFLICTING_REVISION, lambda: _accept(store, second))
    _accept(store, first)
    _accept(store, second)

    _refused(AcceptedGoalStoreRefusal.STALE_REVISION, lambda: _accept(store, _next(first, "competing")))
    _refused(AcceptedGoalStoreRefusal.STALE_REVISION, lambda: _accept(store, replace(first, objective="altered")))


def test_only_a_human_of_the_tenant_records_a_revision() -> None:
    store = DocumentAcceptedGoalStore(InMemoryDocumentStore())
    goal = _goal()
    human = AcceptedGoalStoreRefusal.HUMAN_SUBMISSION_REQUIRED
    service = ActorIdentity(kind=ActorKind.SERVICE, actor_id="user-1", tenant_id=_TENANT)
    other = ActorIdentity(kind=ActorKind.USER, actor_id="user-2", tenant_id=_TENANT)
    foreign = ActorIdentity(kind=ActorKind.USER, actor_id="user-1", tenant_id="tenant-b")

    _refused(human, lambda: _accept(store, goal, service))
    _refused(human, lambda: _accept(store, goal, other))
    _refused(human, lambda: store.accept(goal, actor=_HUMAN, human_submission_ref=None))
    _refused(AcceptedGoalStoreRefusal.FOREIGN_TENANT, lambda: _accept(store, goal, foreign))
    assert _load(store, goal) is None


def test_another_tenant_sees_nothing() -> None:
    documents = InMemoryDocumentStore()
    goal = _goal()
    _accept(DocumentAcceptedGoalStore(documents), goal)

    assert _load(DocumentAcceptedGoalStore(documents), goal, "tenant-b") is None
    bound = DocumentAcceptedGoalStore(documents, serving_tenant_id="tenant-b")
    assert _load(bound, goal) is None
    _refused(AcceptedGoalStoreRefusal.FOREIGN_TENANT, lambda: _accept(bound, goal))


@pytest.mark.parametrize(
    "tamper",
    [
        lambda data: {**data, "tenant_id": "tenant-b"},
        lambda data: {**data, "revisions": []},
        lambda data: {**data, "revisions": data["revisions"][1:]},
        lambda data: {**data, "schema_version": "unknown"},
        lambda data: {**data, "revisions": [{"goal": {**data["revisions"][0]["goal"], "objective": "altered"}}]},
    ],
)
def test_a_tampered_record_fails_closed(tamper) -> None:
    documents = InMemoryDocumentStore()
    store = DocumentAcceptedGoalStore(documents)
    first = _goal()
    _accept(store, first)
    _accept(store, _next(first, "second"))
    record = _record(documents, first)
    documents.put(record.model_copy(update={"data": tamper(dict(record.data))}))

    _refused(AcceptedGoalStoreRefusal.CORRUPT_RECORD, lambda: _load(store, first))
