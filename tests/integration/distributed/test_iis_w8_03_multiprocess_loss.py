# © Artur Czarnecki. All rights reserved.

"""IIS-W8-03: a worker process is killed hard; successors over the same durable state (one host).

Leases are real. The worker's row lease is a fixed 300 s constant, so only the process that is to lose
its lease shortens it; the workers that carry on keep the product value. No clock is faked.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from intergrax.contracts.idempotency_store import ClaimOutcome, InvocationStatus
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskStatus
from tests.integration.distributed._w8_journal import wait_for
from tests.integration.distributed._w8_runner import Topology
from tests.integration.distributed._w8_worker import EFFECT_TASK, PURE_TASK
from tests.qualification.pdc_x.d7_repair._support import RecordingExecutor
from tests.unit.runtime.long_running import test_iis_w8_03_process_loss as process_loss

pytestmark = [pytest.mark.integration, pytest.mark.network]

_TENANT = "t-loss"
_LEASE_SECONDS = 10


def _wait_until_lease_ended(topology: Topology, handle: TaskHandle) -> None:
    wait_for(
        lambda: topology.queue.seconds_until_wake_claimable(handle) is None,
        "the dead worker's row lease ended",
        seconds=4 * _LEASE_SECONDS,
    )


@pytest.mark.parametrize(
    ("task_name", "hang_at", "expected", "effects"),
    [
        # Killed after claim, before any effect: a handler without external effects runs again.
        (PURE_TASK, "before_effect", TaskStatus.SUCCEEDED, 0),
        # Same point, declared effects: the ledger cannot tell, so the effect is not attempted.
        (EFFECT_TASK, "before_effect", TaskStatus.FAILED, 0),
        # Killed between the effect and its settlement: never repeated.
        (EFFECT_TASK, "after_effect", TaskStatus.FAILED, 1),
    ],
)
def test_a_killed_worker_loses_no_task_and_repeats_no_effect(
    topology: Topology,
    record_property: Callable[[str, object], None],
    task_name: str,
    hang_at: str,
    expected: TaskStatus,
    effects: int,
) -> None:
    lost = topology.enqueue(_TENANT, task_name, "lost")
    config = topology.config(max_retries=2)
    victim = topology.spawn("worker", config.model_copy(update={"hang_at": hang_at, "lease_seconds": _LEASE_SECONDS}))
    topology.wait_events("hanging", 1)
    victim_pid = topology.pid_of_event("hanging")
    # A second worker starts while the victim's lease is live: its start-up sweep leaves the row alone.
    topology.spawn("worker", config)
    # The successor is composed now and starts its consumer only after the lease has ended.
    go = topology.directory / "go"
    topology.spawn("worker", config.model_copy(update={"start_file": str(go)}))
    topology.wait_events("ready", 2)
    topology.wait_events("standby", 1)
    assert topology.status(lost) is TaskStatus.RUNNING

    killed_at = time.monotonic()
    topology.kill_hard(victim, victim_pid)
    _wait_until_lease_ended(topology, lost)

    # Independent work continues. The live worker polled after the lease ended, yet the lost row
    # stays RUNNING: the sweep runs only when a worker starts.
    independent = topology.enqueue(_TENANT, PURE_TASK, "independent")
    topology.wait_terminal([independent])
    assert topology.status(independent) is TaskStatus.SUCCEEDED
    assert topology.status(lost) is TaskStatus.RUNNING

    go.touch()
    topology.wait_terminal([lost])
    recovery_seconds = round(time.monotonic() - killed_at, 2)
    record_property("recovery_seconds", recovery_seconds)
    print(f"IIS-W8-03 recovery_seconds={recovery_seconds} lease_seconds={_LEASE_SECONDS} point={hang_at}:{task_name}")

    assert topology.status(lost) is expected
    assert Counter(event.label for event in topology.journal.events("effect"))["lost"] == effects
    entry = topology.ledger.claim(_TENANT, f"{task_name}:key-lost", "inspector", 60)
    assert entry.outcome is ClaimOutcome.UNCERTAIN
    result = topology.queue.get_result(lost)
    assert result is not None and result.attempts == 2
    if expected is TaskStatus.FAILED:
        assert "uncertain" in (result.error_message or "").lower()


def test_a_live_worker_that_outlives_its_lease_before_the_handler_strands_the_task(topology: Topology) -> None:
    """Known limit: the heartbeat starts with the handler, and a stale claim is dropped until a restart."""
    config = topology.config(max_retries=2)
    topology.spawn(
        "worker",
        config.model_copy(
            update={"lease_seconds": _LEASE_SECONDS, "stall_after_claim_seconds": float(_LEASE_SECONDS + 2)}
        ),
    )
    topology.wait_events("ready", 1)
    stranded = topology.enqueue(_TENANT, PURE_TASK, "stranded")
    topology.wait_events("stalled", 1)

    # The same worker is alive and serves later work, but never returns to the row it dropped.
    later = topology.enqueue(_TENANT, PURE_TASK, "later")
    topology.wait_terminal([later])
    assert topology.status(later) is TaskStatus.SUCCEEDED
    assert topology.status(stranded) is TaskStatus.RUNNING
    assert topology.queue.seconds_until_wake_claimable(stranded) is None
    assert "stranded" not in {event.label for event in topology.journal.events("start")}

    topology.spawn("worker", config)
    topology.wait_terminal([stranded])
    assert topology.status(stranded) is TaskStatus.SUCCEEDED
    assert Counter(event.label for event in topology.journal.events("start"))["stranded"] == 1


@pytest.mark.asyncio
async def test_claims_of_a_dead_process_are_held_until_the_real_lease_ends(topology: Topology) -> None:
    schedules_db = str(topology.directory / "journal.sqlite") + ".schedules"
    schedule = process_loss._due_schedule(schedules_db)
    topology.run_to_end([topology.spawn("lost_claims", topology.config(lease_seconds=_LEASE_SECONDS))])
    [claimed] = topology.journal.events("claimed")
    assert claimed.detail == "1"

    assert process_loss.claim_schedules_and_die(schedules_db, owner_id="other", mark_started=False) == []
    live = topology.ledger.claim("t-w8-03", "effect:send-report", "other", _LEASE_SECONDS)
    assert live.outcome is ClaimOutcome.BLOCKED_ACTIVE

    wait_for(
        lambda: topology.ledger.claim("t-w8-03", "effect:send-report", "other", 60).outcome is ClaimOutcome.UNCERTAIN,
        "the ledger claim expired into UNCERTAIN",
        seconds=4 * _LEASE_SECONDS,
    )
    assert topology.ledger.get_status("t-w8-03", "effect:send-report") is InvocationStatus.UNCERTAIN

    executor = RecordingExecutor()
    scheduler = process_loss._recovering_scheduler(schedules_db, executor)
    for _ in range(3):
        await scheduler.tick(now=datetime.now(UTC))

    assert executor.fired == []
    assert process_loss._status(schedules_db, schedule) == "uncertain"
