# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""IIS-W8-03: recovery after process loss against the existing store contracts.

A "lost worker" is a module-level function that takes a database path, stops at a named point and
never releases or settles anything. Here it runs in this process, so only durable state is shared
with the recovering worker. Phase B can call the same functions from separate real processes that
exit hard afterwards. Nothing here claims anything about several processes or hosts (DEC-07).
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.task_control import governed_resume_checkpoint_task
from intergrax.contracts.idempotency_store import ClaimOutcome, InvocationClaim
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.runtime.execution.execution_terminal.persistence import InMemoryExecutionTerminalStore
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.long_running.checkpoint_resume_validation import (
    CheckpointResumeEligibility,
    CheckpointResumeValidationError,
)
from intergrax.runtime.long_running.resume_planner import (
    RESUME_CHECKPOINT_MISSING,
    RESUME_CHECKPOINT_UNREADABLE,
    build_checkpoint_resume_task,
    load_resume_checkpoint,
)
from intergrax.runtime.long_running.scheduler import LongRunningScheduler
from intergrax.runtime.long_running.scheduler_claim import ScheduledResumeClaim
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.long_running.uncertain_reconciler import ExecutionTerminalEvidence, UncertainReconciler
from intergrax.runtime.long_running.wiring import started_marker_attempt_counter
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from tests.qualification.pdc_x.d7_repair._support import RecordingExecutor, save_paused, schedule_one_shot

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "t-w8-03"
_KEY = "effect:send-report"
_LEASE_SECONDS = 300


class _Out(BaseModel):
    receipt: str


# ---------------------------------------------------------------- lost workers (phase B entry points)


def claim_schedules_and_die(db_path: str, *, owner_id: str, mark_started: bool) -> list[ScheduledResumeClaim]:
    """Claim every due schedule, optionally write the started marker, then stop for good."""
    store = SQLiteTaskCheckpointStore(db_path=Path(db_path))
    claims = store.claim_due(
        before_utc_iso=datetime.now(UTC).isoformat(), owner_id=owner_id, lease_seconds=_LEASE_SECONDS
    )
    if mark_started:
        for claim in claims:
            store.mark_execution_started(claim)
    return claims


def claim_effect_and_die(db_path: str, *, owner_id: str) -> InvocationClaim:
    """Take the idempotency claim of one external effect and never settle it."""
    result = SQLiteIdempotencyStore(db_path).claim(_TENANT, _KEY, owner_id, _LEASE_SECONDS)
    assert result.outcome is ClaimOutcome.ACQUIRED and result.claim is not None
    return result.claim


def expire_leases(db_path: str) -> None:
    """Stand-in for elapsed time; phase B may wait out a short lease instead."""
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    with sqlite3.connect(db_path) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "scheduled_resumes" in tables:
            conn.execute("UPDATE scheduled_resumes SET lease_expires_at_utc = ? WHERE status = 'running'", (past,))
        if "idempotency_ledger" in tables:
            conn.execute("UPDATE idempotency_ledger SET lease_expires_at = ? WHERE status = 'started'", (past,))


# ---------------------------------------------------------------- recovering worker


def _recovering_scheduler(db_path: str, executor: RecordingExecutor) -> LongRunningScheduler:
    store = SQLiteTaskCheckpointStore(db_path=Path(db_path))
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    reconciler = UncertainReconciler(
        store,
        ExecutionTerminalEvidence(terminal, schedule_attempt_counter=started_marker_attempt_counter(store)),
    )
    return LongRunningScheduler(
        store,
        executor,
        schedule_store=store,
        ledger=store,
        owner_id="survivor",
        execution_terminal=terminal,
        uncertain_reconciler=reconciler,
    )


def _due_schedule(db_path: str) -> str:
    store = SQLiteTaskCheckpointStore(db_path=Path(db_path))
    checkpoint = save_paused(store, tenant_id=_TENANT)
    return schedule_one_shot(store, checkpoint, run_at=datetime.now(UTC) - timedelta(seconds=5)).schedule_id


def _status(db_path: str, schedule_id: str) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT status FROM scheduled_resumes WHERE schedule_id = ?", (schedule_id,)).fetchone()
    return str(row[0])


# ---------------------------------------------------------------- claim loss and worker loss


@pytest.mark.asyncio
async def test_worker_lost_before_the_effect_resumes_once_and_the_stale_owner_is_refused(tmp_path: Path) -> None:
    db = str(tmp_path / "w.db")
    lost_schedule = _due_schedule(db)
    stale_claim = claim_schedules_and_die(db, owner_id="lost", mark_started=False)[0]
    independent_schedule = _due_schedule(db)
    expire_leases(db)

    executor = RecordingExecutor()
    scheduler = _recovering_scheduler(db, executor)
    # First tick: the expired claim becomes UNCERTAIN (no blind redrive), the independent work runs,
    # then reconciliation proves the lost row never started. Second tick: it is taken over.
    for _ in range(3):
        await scheduler.tick(now=datetime.now(UTC))

    assert executor.fired == [independent_schedule, lost_schedule]
    store = SQLiteTaskCheckpointStore(db_path=Path(db))
    with pytest.raises(StaleClaimError):
        store.mark_execution_started(stale_claim)


@pytest.mark.asyncio
async def test_worker_lost_with_an_unknown_effect_stops_only_that_branch(tmp_path: Path) -> None:
    db = str(tmp_path / "w.db")
    lost_schedule = _due_schedule(db)
    claim_schedules_and_die(db, owner_id="lost", mark_started=True)
    independent_schedule = _due_schedule(db)
    expire_leases(db)

    executor = RecordingExecutor()
    scheduler = _recovering_scheduler(db, executor)
    for _ in range(3):
        await scheduler.tick(now=datetime.now(UTC))

    assert executor.fired == [independent_schedule]
    assert _status(db, lost_schedule) == "uncertain"


def test_an_unexpired_claim_of_a_silent_worker_is_not_taken(tmp_path: Path) -> None:
    db = str(tmp_path / "w.db")
    _due_schedule(db)
    claim_schedules_and_die(db, owner_id="silent", mark_started=False)

    assert claim_schedules_and_die(db, owner_id="other", mark_started=False) == []


# ---------------------------------------------------------------- duplicate delivery and uncertain effect


def test_duplicate_delivery_returns_the_first_result(tmp_path: Path) -> None:
    db = str(tmp_path / "i.db")
    store = SQLiteIdempotencyStore(db)
    claim = claim_effect_and_die(db, owner_id="first")
    store.complete_with_claim(_TENANT, _KEY, claim, ToolExecutionResult.ok(_Out(receipt="r-1")))

    duplicate = SQLiteIdempotencyStore(db).claim(_TENANT, _KEY, "second", _LEASE_SECONDS)

    assert duplicate.outcome is ClaimOutcome.REPLAY_COMPLETED
    assert duplicate.claim is None
    assert duplicate.completed_result is not None and duplicate.completed_result.output == _Out(receipt="r-1")


def test_lost_effect_owner_leaves_an_uncertain_effect_nobody_repeats(tmp_path: Path) -> None:
    db = str(tmp_path / "i.db")
    SQLiteIdempotencyStore(db)
    stale_claim = claim_effect_and_die(db, owner_id="lost")
    expire_leases(db)
    store = SQLiteIdempotencyStore(db)

    assert store.claim(_TENANT, _KEY, "survivor", _LEASE_SECONDS).outcome is ClaimOutcome.UNCERTAIN
    with pytest.raises(StaleClaimError):
        store.complete_with_claim(_TENANT, _KEY, stale_claim, ToolExecutionResult.ok(_Out(receipt="late")))
    assert store.claim(_TENANT, "effect:independent", "survivor", _LEASE_SECONDS).outcome is ClaimOutcome.ACQUIRED


# ---------------------------------------------------------------- resume plan


def test_missing_checkpoint_is_a_typed_refusal(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "w.db")
    checkpoint = save_paused(store, tenant_id=_TENANT)

    with pytest.raises(CheckpointResumeValidationError) as refused:
        load_resume_checkpoint(store, task_id=checkpoint.task_id, tenant_id=_TENANT, resume_token="no-such-token")

    assert refused.value.result.reason == RESUME_CHECKPOINT_MISSING


def test_unreadable_checkpoint_is_a_typed_refusal(tmp_path: Path) -> None:
    db = tmp_path / "w.db"
    store = SQLiteTaskCheckpointStore(db_path=db)
    checkpoint = save_paused(store, tenant_id=_TENANT)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE task_checkpoints SET task_snapshot_json = '{'")

    with pytest.raises(CheckpointResumeValidationError) as refused:
        load_resume_checkpoint(
            store, task_id=checkpoint.task_id, tenant_id=_TENANT, resume_token=checkpoint.resume_token
        )

    assert refused.value.result.reason == RESUME_CHECKPOINT_UNREADABLE


def test_loaded_checkpoint_keeps_the_latest_for_the_stale_check(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "w.db")
    first = save_paused(store, tenant_id=_TENANT)
    newer = store.save(
        first.model_copy(update={"checkpoint_id": f"{first.checkpoint_id}-n", "resume_token": "newer"}),
        expected_revision=first.revision,
    )

    named, latest = load_resume_checkpoint(
        store, task_id=first.task_id, tenant_id=_TENANT, resume_token=first.resume_token
    )

    assert latest.revision == newer.revision
    with pytest.raises(CheckpointResumeValidationError) as refused:
        build_checkpoint_resume_task(
            named,
            target_task_id=first.task_id,
            target_tenant_id=_TENANT,
            latest_checkpoint=latest,
        )
    assert refused.value.result.eligibility is CheckpointResumeEligibility.REJECT_STALE


# ---------------------------------------------------------------- wired refusals


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing", "unreadable"])
async def test_scheduler_skips_an_unloadable_target_once_and_runs_the_others(tmp_path: Path, damage: str) -> None:
    db = str(tmp_path / "w.db")
    broken_schedule = _due_schedule(db)
    with sqlite3.connect(db) as conn:
        if damage == "missing":
            conn.execute("UPDATE scheduled_resumes SET resume_token = 'no-such-token'")
        else:
            conn.execute("UPDATE task_checkpoints SET task_snapshot_json = '{'")
    healthy_schedule = _due_schedule(db)

    executor = RecordingExecutor()
    scheduler = _recovering_scheduler(db, executor)
    await scheduler.tick(now=datetime.now(UTC))
    expire_leases(db)
    await scheduler.tick(now=datetime.now(UTC))

    assert executor.fired == [healthy_schedule]
    assert _status(db, broken_schedule) == "skipped"


@pytest.mark.asyncio
async def test_unavailable_checkpoint_store_stays_retryable(tmp_path: Path) -> None:
    class _UnavailableOnce(SQLiteTaskCheckpointStore):
        failed = False

        def get_by_token(self, task_id: str, tenant_id: str, resume_token: str):  # type: ignore[no-untyped-def]
            if not type(self).failed:
                type(self).failed = True
                raise sqlite3.OperationalError("database is locked")
            return super().get_by_token(task_id, tenant_id, resume_token)

    db = str(tmp_path / "w.db")
    schedule_id = _due_schedule(db)
    executor = RecordingExecutor()
    terminal = ExecutionTerminalService(InMemoryExecutionTerminalStore())
    store = _UnavailableOnce(db_path=Path(db))
    reconciler = UncertainReconciler(
        store,
        ExecutionTerminalEvidence(terminal, schedule_attempt_counter=started_marker_attempt_counter(store)),
    )
    scheduler = LongRunningScheduler(
        store,
        executor,
        schedule_store=store,
        ledger=store,
        owner_id="survivor",
        execution_terminal=terminal,
        uncertain_reconciler=reconciler,
    )

    with pytest.raises(sqlite3.OperationalError):
        await scheduler.tick(now=datetime.now(UTC))
    expire_leases(db)
    for _ in range(2):
        await scheduler.tick(now=datetime.now(UTC))

    assert executor.fired == [schedule_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("damage", "detail"),
    [("missing", "invalid_resume_token"), ("unreadable", RESUME_CHECKPOINT_UNREADABLE)],
)
async def test_operator_resume_refuses_an_unloadable_checkpoint(tmp_path: Path, damage: str, detail: str) -> None:
    db = tmp_path / "w.db"
    store = SQLiteTaskCheckpointStore(db_path=db)
    checkpoint = save_paused(store, tenant_id=_TENANT)
    token = checkpoint.resume_token
    if damage == "missing":
        token = "no-such-token"
    else:
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE task_checkpoints SET task_snapshot_json = '{'")
    runner = MagicMock()

    outcome = await governed_resume_checkpoint_task(
        runner,
        task_id=checkpoint.task_id,
        tenant_id=_TENANT,
        resume_token=token,
        mutation_id="m-1",
        principal=MagicMock(),
        mutation_boundary=None,
        checkpoint_store=store,
    )

    assert outcome.accepted is False
    assert outcome.blocked is not None and outcome.blocked.detail == detail
    assert runner.mock_calls == []
