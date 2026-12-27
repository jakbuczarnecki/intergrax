# © Artur Czarnecki. All rights reserved.

"""Mission and iteration streams and their replayed views (R2-W3-04)."""

from __future__ import annotations

import pytest
from agents.scenario_factory.persistence import (
    CandidateIteration,
    MissionStore,
    MissionViews,
    SfxConflict,
    SfxNotFound,
    SfxScope,
    SfxScopeViolation,
)
from agents.scenario_factory.tests.persistence.support import (
    FOREIGN_SCOPES,
    SCOPE,
    WORK_ITEM,
    Backend,
    Platform,
    at,
    iteration,
    mission,
)
from pydantic import ValidationError

pytestmark = pytest.mark.unit


def _append(store: MissionStore, record: CandidateIteration, scope: SfxScope = SCOPE) -> None:
    store.append_iteration(
        scope,
        record,
        scenario_id="ref1",
        work_item_id=WORK_ITEM,
        principal_id="user-1",
        at=at(record.candidate_revision + 1),
    )


def _seed(store: MissionStore) -> None:
    store.append_mission(SCOPE, mission(), work_item_id=WORK_ITEM, expected_version=0)
    _append(store, iteration("cand-a", 1))
    _append(store, iteration("cand-a", 2, "EVALUATED"))
    _append(store, iteration("cand-b", 1))
    store.append_mission(SCOPE, mission(champion="cand-a", minute=5), work_item_id=WORK_ITEM, expected_version=1)


def test_views_are_replayed_from_records_after_restart(platform: Platform, backend: Backend) -> None:
    _seed(MissionStore(backend.records))

    views = MissionViews(MissionStore(platform.open().records))

    current = views.mission(SCOPE, "ref1", "mission-1")
    assert [item.champion_candidate_id for item in current.history] == [None, "cand-a"]
    iterations = views.iterations(SCOPE, "ref1", "mission-1", work_item_id=WORK_ITEM)
    assert [(view.candidate_id, len(view.revisions)) for view in iterations] == [("cand-a", 2), ("cand-b", 1)]
    evaluations = views.evaluations(SCOPE, "ref1", "mission-1", work_item_id=WORK_ITEM)
    assert [(item.candidate_id, item.candidate_revision) for item in evaluations] == [("cand-a", 2)]
    rows = views.comparison(SCOPE, "ref1", "mission-1", work_item_id=WORK_ITEM)
    assert [(row.latest.candidate_id, row.is_champion) for row in rows] == [("cand-a", True), ("cand-b", False)]
    assert rows[1].latest_evaluation is None


def test_revisions_are_append_only(backend: Backend) -> None:
    store = MissionStore(backend.records)
    _seed(store)
    before = store.candidate_history(SCOPE, "ref1", "mission-1", "cand-a")

    with pytest.raises(SfxConflict):
        _append(store, iteration("cand-a", 2, "ARCHIVED"))
    with pytest.raises(SfxConflict):
        _append(store, iteration("cand-a", 4))
    with pytest.raises(SfxConflict):
        store.append_mission(SCOPE, mission(minute=9), work_item_id=WORK_ITEM, expected_version=1)
    assert store.candidate_history(SCOPE, "ref1", "mission-1", "cand-a") == before


def test_iteration_needs_its_mission(backend: Backend) -> None:
    with pytest.raises(SfxNotFound):
        _append(MissionStore(backend.records), iteration("cand-a", 1))


def test_contract_conditions() -> None:
    with pytest.raises(ValidationError):
        CandidateIteration.sealed(
            mission_id="mission-1",
            candidate_id="cand-a",
            candidate_revision=1,
            phase="EVALUATED",
            goal_digest="sha256:" + "a" * 64,
        )
    record = mission()
    assert record.verify_digest() == record
    assert "champion_candidate_id" not in record.model_dump(mode="json")


@pytest.mark.parametrize("foreign", FOREIGN_SCOPES)
def test_missions_are_isolated(backend: Backend, foreign: SfxScope) -> None:
    store = MissionStore(backend.records)
    _seed(store)
    views = MissionViews(store)

    assert store.mission(foreign, "ref1", "mission-1") is None
    assert store.mission_history(foreign, "ref1", "mission-1") == ()
    assert store.candidate_history(foreign, "ref1", "mission-1", "cand-a") == ()
    assert store.candidate_ids(foreign, "ref1", "mission-1", work_item_id=WORK_ITEM) == ()
    with pytest.raises(SfxNotFound):
        views.comparison(foreign, "ref1", "mission-1", work_item_id=WORK_ITEM)
    with pytest.raises(SfxScopeViolation):
        store.append_mission(foreign, mission(), work_item_id=WORK_ITEM, expected_version=2)
    with pytest.raises(SfxNotFound):
        _append(store, iteration("cand-a", 3), scope=foreign)
