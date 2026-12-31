# © Artur Czarnecki. All rights reserved.

"""Interruption and resume from ``SfxSessionState`` (SFX-P6-03)."""

from __future__ import annotations

import pytest
from agents.scenario_factory.persistence import (
    ScenarioSessionStore,
    SfxConflict,
    SfxNotFound,
    SfxScope,
    SfxScopeViolation,
)
from agents.scenario_factory.persistence.scope import CATALOG_WORK_ITEM
from agents.scenario_factory.tests.persistence.support import (
    FOREIGN_SCOPES,
    SCOPE,
    WORK_ITEM,
    Backend,
    Platform,
    blueprint,
    session_state,
)

pytestmark = pytest.mark.unit


async def _open(store: ScenarioSessionStore) -> None:
    await store.open(
        SCOPE,
        session_id="chat-1",
        scenario_id="ref1",
        work_item_id=WORK_ITEM,
        user_id="user-1",
    )


async def test_resume_after_interruption_returns_the_latest_state(platform: Platform, backend: Backend) -> None:
    store = ScenarioSessionStore(backend.sessions, backend.records)
    await _open(store)
    record = blueprint(1)
    backend.records.append(SCOPE, record)
    await store.save_state(SCOPE, session_state(1))
    latest = session_state(2, refs=(record.artifact_ref(),))
    await store.save_state(SCOPE, latest)

    reopened = platform.open()
    resumed = await ScenarioSessionStore(reopened.sessions, reopened.records).resume(SCOPE, "ref1")

    assert resumed.state == latest
    assert resumed.session.id == "chat-1"


async def test_stale_state_and_duplicate_session_conflict(backend: Backend) -> None:
    store = ScenarioSessionStore(backend.sessions, backend.records)
    await _open(store)
    await store.save_state(SCOPE, session_state(1))

    with pytest.raises(SfxConflict):
        await store.save_state(SCOPE, session_state(1))
    with pytest.raises(SfxConflict):
        await _open(store)


async def test_dangling_reference_and_unknown_session_are_refused(backend: Backend) -> None:
    store = ScenarioSessionStore(backend.sessions, backend.records)
    await _open(store)

    with pytest.raises(SfxNotFound):
        await store.save_state(SCOPE, session_state(1, refs=(blueprint(1).artifact_ref(),)))
    with pytest.raises(SfxNotFound):
        await store.save_state(SCOPE, session_state(1, session_id="chat-2"))


@pytest.mark.parametrize("foreign", FOREIGN_SCOPES)
async def test_sessions_are_isolated(backend: Backend, foreign: SfxScope) -> None:
    store = ScenarioSessionStore(backend.sessions, backend.records)
    await _open(store)
    await store.save_state(SCOPE, session_state(1))

    with pytest.raises(SfxNotFound):
        await store.resume(foreign, "ref1")
    with pytest.raises(SfxScopeViolation):
        await store.save_state(foreign, session_state(2))
    with pytest.raises(SfxNotFound):
        await store.open(foreign, session_id="chat-9", scenario_id="ref1", work_item_id=WORK_ITEM, user_id="user-1")


async def test_a_session_does_not_open_in_the_work_item_of_the_catalog(backend: Backend) -> None:
    store = ScenarioSessionStore(backend.sessions, backend.records)

    with pytest.raises(SfxScopeViolation, match="reserved"):
        await store.open(
            SCOPE, session_id="chat-1", scenario_id="ref1", work_item_id=CATALOG_WORK_ITEM, user_id="user-1"
        )
