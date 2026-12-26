# © Artur Czarnecki. All rights reserved.

"""IIS-W7-02: strategy patterns from verified outcomes, stored by the Memory experience owner."""

from datetime import UTC, datetime, timedelta

import pytest
from intergrax.applications._shared.strategy_pattern_wiring import (
    PatternRefusal,
    StrategyPatternPublisher,
    strategy_id,
)
from intergrax.contracts.persisted_run_trace import (
    PersistedRun,
    PersistedRunErrorCode,
    PersistedTraceEvent,
    RunError,
    RunMetadata,
    RunStats,
    RunSummary,
)
from intergrax.contracts.run_trace_store import RunTraceReader
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.memory.contracts.trusted_experience import ExperienceScope
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from intergrax.runtime.adaptive.contracts import HarnessOutcomeSignal
from intergrax.runtime.adaptive.signal_store import InMemorySignalStore

pytestmark = pytest.mark.unit

_NOW = datetime.now(UTC)
_SCOPE = ExperienceScope("tenant-a", "workspace")
_RETENTION = timedelta(days=7)
_TOOLS = ("search", "summarize")


class _Traces(RunTraceReader):
    def __init__(self) -> None:
        self.runs: dict[str, PersistedRun] = {}

    def add(self, run_id: str, *, tools: tuple[str, ...] = _TOOLS, failed: bool = False) -> None:
        error = RunError(error_type=PersistedRunErrorCode.QUALITY_ERROR, message="raw detail") if failed else None
        events = [
            PersistedTraceEvent(
                event_id=f"{run_id}-{seq}",
                run_id=run_id,
                seq=seq,
                ts_utc=_NOW.isoformat(),
                level="info",
                component="tool_runtime",
                step="tool",
                message="raw content",
                tags={"tool_id": tool, "agent_id": "agent", "task_class": "research"},
            )
            for seq, tool in enumerate(tools)
        ]
        metadata = RunMetadata(
            run_id=run_id,
            session_id="session",
            user_id="user",
            tenant_id="tenant-a",
            started_at_utc=_NOW.isoformat(),
            stats=RunStats(duration_ms=1, llm_usage={}),
            error=error,
        )
        self.runs[run_id] = PersistedRun(metadata=metadata, events=events)

    def read_run(self, run_id: str, tenant_id: str) -> PersistedRun:
        return self.runs[run_id]

    def list_runs(self, tenant_id: str, *, limit: int = 50) -> list[RunSummary]:
        return [
            RunSummary(
                run_id=run_id,
                tenant_id=tenant_id,
                user_id="user",
                session_id="session",
                started_at_utc=_NOW.isoformat(),
                duration_ms=1,
                event_count=len(run.events),
            )
            for run_id, run in self.runs.items()
        ][:limit]


def _signal(run_id: str, *, verified: bool = True, tenant_id: str = "tenant-a") -> HarnessOutcomeSignal:
    return HarnessOutcomeSignal(
        signal_id=f"{'sig_verified_' if verified else 'sig_'}{run_id}",
        run_id=run_id,
        tenant_id=tenant_id,
        application_id="app",
        agent_id="agent",
        task_class="research",
        timestamp=_NOW,
    )


class _World:
    def __init__(self) -> None:
        self.signals = InMemorySignalStore()
        self.traces = _Traces()
        self.memory = InMemoryTrustedExperienceService(
            authorized_publishers={_SCOPE: frozenset({"miner"})},
            environment=lambda: ExperienceEnvironment.LAB,
        )
        self.publisher = StrategyPatternPublisher(
            signals=self.signals,
            traces=self.traces,
            experience=self.memory,
            scope=_SCOPE,
            application_id="app",
            publisher_id="miner",
            domain="documents",
        )

    def run(self, run_id: str, *, failed: bool = False, **signal: object) -> None:
        self.traces.add(run_id, failed=failed)
        if not failed:
            self.signals.append(_signal(run_id, **signal))

    def publish(self, **changes: object):
        arguments: dict[str, object] = {
            "min_support": 2,
            "max_contradictions": 0,
            "ngram_size": 2,
            "retention": _RETENTION,
            "scan_limit": 100,
            "revoked_signal_ids": frozenset(),
            "at": datetime.now(UTC),
        }
        return self.publisher.publish(**{**arguments, **changes})

    def applicable(self, *conditions: str):
        return self.publisher.applicable(
            task_class="research",
            conditions=frozenset(conditions),
            max_age=_RETENTION,
            min_confidence=0.0,
            limit=10,
            at=datetime.now(UTC),
        )


_CONDITIONS = ("application=app", "task_class=research", "agent=agent", "hitl=false")


def test_pattern_predicts_the_strategy_only_within_its_conditions() -> None:
    world = _World()
    world.run("r1")
    world.run("r2")

    published, refused = world.publish()

    assert len(published) == 1
    assert refused == ()
    (reference,) = world.applicable(*_CONDITIONS)
    assert strategy_id(_TOOLS) in reference.experience_id
    assert reference.evaluation_refs == ("sig_verified_r1", "sig_verified_r2")
    assert world.applicable("application=app", "task_class=research", "agent=other", "hitl=false") == ()


@pytest.mark.parametrize("second", [{"verified": False}, {"tenant_id": "tenant-b"}])
def test_unverified_and_foreign_outcomes_are_no_support(second: dict[str, object]) -> None:
    world = _World()
    world.run("r1")
    world.run("r2", **second)

    published, refused = world.publish()

    assert published == ()
    assert refused == ((strategy_id(_TOOLS), PatternRefusal.INSUFFICIENT_SUPPORT),)


def test_revoked_outcome_is_no_support_and_withdraws_the_pattern() -> None:
    world = _World()
    world.run("r1")
    world.run("r2")
    world.publish()
    revoked = frozenset({"sig_verified_r2"})

    published, _ = world.publish(revoked_signal_ids=revoked)
    withdrawn = world.publisher.withdraw_revoked(
        task_class="research", revoked_signal_ids=revoked, max_age=_RETENTION, limit=10, at=datetime.now(UTC)
    )

    assert published == ()
    assert len(withdrawn) == 1
    assert world.applicable(*_CONDITIONS) == ()


def test_contradicted_strategy_is_refused_and_its_earlier_pattern_withdrawn() -> None:
    world = _World()
    world.run("r1")
    world.run("r2")
    world.publish()
    world.run("r3", failed=True)

    published, refused = world.publish()

    assert published == ()
    assert refused == ((strategy_id(_TOOLS), PatternRefusal.CONTRADICTED),)
    assert world.applicable(*_CONDITIONS) == ()


def test_tolerated_failure_is_recorded_as_a_failure_mode_by_code_only() -> None:
    world = _World()
    world.run("r1")
    world.run("r2")
    world.run("r3", failed=True)

    published, _ = world.publish(max_contradictions=1)

    assert len(published) == 1
    (reference,) = world.applicable(*_CONDITIONS)
    assert reference.confidence == pytest.approx(2 / 3)


def test_secret_like_tool_identifier_is_not_stored() -> None:
    world = _World()
    for run_id in ("r1", "r2"):
        world.traces.add(run_id, tools=("search", "password=hunter2"))
        world.signals.append(_signal(run_id))

    published, refused = world.publish()

    assert published == ()
    assert [reason for _, reason in refused] == [PatternRefusal.UNSAFE_CONTENT]


def test_full_history_window_publishes_nothing() -> None:
    world = _World()
    world.run("r1")
    world.run("r2")

    assert world.publish(scan_limit=2) == ((), (("", PatternRefusal.HISTORY_TRUNCATED),))


def test_unauthorized_publisher_stores_nothing() -> None:
    world = _World()
    world.memory = InMemoryTrustedExperienceService(environment=lambda: ExperienceEnvironment.LAB)
    world.publisher = StrategyPatternPublisher(
        signals=world.signals,
        traces=world.traces,
        experience=world.memory,
        scope=_SCOPE,
        application_id="app",
        publisher_id="miner",
        domain="documents",
    )
    world.run("r1")
    world.run("r2")

    assert world.publish() == ((), ((strategy_id(_TOOLS), PatternRefusal.PUBLISHER_DENIED),))
