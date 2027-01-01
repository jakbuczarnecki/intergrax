# © Artur Czarnecki. All rights reserved.

"""IIS-W7-02 N1: secret-like conditions are refused; patterns live in the Memory port only."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest
from intergrax.applications._shared.strategy_pattern_wiring import PatternRefusal, strategy_id
from intergrax.contracts.persisted_run_trace import PersistedRun
from tests.unit.applications.test_iis_w7_02_strategy_patterns import (
    _CONDITIONS,
    _RETENTION,
    _SCOPE,
    _TOOLS,
    _signal,
    _World,
)

pytestmark = pytest.mark.unit

_SECRET = "api_key=sk-live-123456"


@pytest.mark.parametrize("field", ["agent_id", "task_class", "last_llm_model"])
def test_secret_like_condition_value_is_not_stored(field: str) -> None:
    world = _World()
    for run_id in ("r1", "r2"):
        world.traces.add(run_id)
        world.signals.append(_signal(run_id).model_copy(update={field: _SECRET}))

    published, refused = world.publish()

    assert published == ()
    assert refused == ((strategy_id(_TOOLS), PatternRefusal.UNSAFE_CONTENT),)


def test_raw_run_content_does_not_reach_the_stored_pattern() -> None:
    world = _World()
    for run_id in ("r1", "r2"):
        world.run(run_id)
        run = world.traces.runs[run_id]
        events = [
            replace(event, message=_SECRET, tags={**(event.tags or {}), "input": _SECRET}) for event in run.events
        ]
        world.traces.runs[run_id] = PersistedRun(metadata=run.metadata, events=events)

    published, _ = world.publish()

    assert len(published) == 1
    (reference,) = world.applicable(*_CONDITIONS)
    assert _SECRET not in str(reference)


def test_publisher_keeps_no_pattern_store_of_its_own() -> None:
    first, other = _World(), _World()
    first.run("r1")
    first.run("r2")
    first.publish()

    # A publisher composed over the same Memory port reads the pattern; over another one, nothing.
    same_memory = _World()
    same_memory.memory = first.memory
    same_memory.publisher = type(first.publisher)(
        signals=same_memory.signals,
        traces=same_memory.traces,
        experience=first.memory,
        scope=_SCOPE,
        application_id="app",
        publisher_id="miner",
        domain="documents",
    )

    assert len(same_memory.applicable(*_CONDITIONS)) == 1
    assert other.applicable(*_CONDITIONS) == ()
    first.publisher.withdraw_revoked(
        task_class="research",
        revoked_signal_ids=frozenset({"sig_verified_r1"}),
        max_age=_RETENTION,
        limit=10,
        at=datetime.now(UTC),
    )
    assert same_memory.applicable(*_CONDITIONS) == ()
