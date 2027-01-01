# © Artur Czarnecki. All rights reserved.

"""Unit tests for the P2 dimension C load generator (fake queue, fake clock, no Docker)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.queueing.contracts.task_queue import TaskStatus
from tests.qualification.dist_scale_x import p2_dim_c_overload as overload_module

pytestmark = [pytest.mark.unit, pytest.mark.qualification]

_SUSTAINABLE_PER_SEC = 5.322
_DURATION_S = 60.0


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _FakeQueue:
    """Queue and document store whose calls cost fake time; no task ever completes."""

    def __init__(self, clock: _FakeClock, *, enqueue_s: float, count_s: float) -> None:
        self.clock = clock
        self.enqueue_s = enqueue_s
        self.count_s = count_s
        self.stall_at_enqueue: int | None = None
        self.stall_s = 0.0
        self.enqueued = 0
        self.document_store = self

    def enqueue(self, request: object) -> int:
        self.enqueued += 1
        self.clock.now += self.enqueue_s
        if self.enqueued == self.stall_at_enqueue:
            self.clock.now += self.stall_s
        return self.enqueued

    def get_status(self, handle: object) -> TaskStatus:
        return TaskStatus.PENDING

    def query(self, partition: str, *, limit: int, cursor: str | None) -> SimpleNamespace:
        self.clock.now += self.count_s
        documents = [SimpleNamespace(data={"task_name": "t", "status": TaskStatus.PENDING.value})]
        return SimpleNamespace(documents=documents, next_cursor=None)


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    enqueue_s: float,
    count_s: float,
    stall_at_enqueue: int | None = None,
    stall_s: float = 0.0,
) -> overload_module.OverloadStepAccounting:
    clock = _FakeClock()
    monkeypatch.setattr(overload_module, "time", clock)
    queue = _FakeQueue(clock, enqueue_s=enqueue_s, count_s=count_s)
    queue.stall_at_enqueue = stall_at_enqueue
    queue.stall_s = stall_s
    return overload_module.run_rate_controlled_overload_step(
        queue,
        sustainable_completed_per_sec=_SUSTAINABLE_PER_SEC,
        duration_s=_DURATION_S,
        task_name="t",
    )


def test_slow_ticks_still_reach_the_target_band(monkeypatch: pytest.MonkeyPatch) -> None:
    # 100 ms sleep + 10 ms enqueue + 60 ms count: about 170 ms a tick, target 7.983/s.
    accounting = _run(monkeypatch, enqueue_s=0.01, count_s=0.06)

    overload_module.assert_overload_acceptance(accounting)


def test_fast_queue_does_not_exceed_the_band(monkeypatch: pytest.MonkeyPatch) -> None:
    accounting = _run(monkeypatch, enqueue_s=0.0, count_s=0.0)

    overload_module.assert_overload_acceptance(accounting)
    assert accounting.actual_offered_per_sec <= accounting.target_offered_per_sec
    assert accounting.submitted <= round(accounting.target_offered_per_sec * _DURATION_S)
    assert accounting.max_tick_batch == 1


def test_queue_too_slow_for_the_rate_fails_acceptance(monkeypatch: pytest.MonkeyPatch) -> None:
    # 200 ms an enqueue is at most 5/s against a target of 7.983/s.
    accounting = _run(monkeypatch, enqueue_s=0.2, count_s=0.01)

    with pytest.raises(AssertionError, match="offered rate outside"):
        overload_module.assert_overload_acceptance(accounting)
    assert accounting.offering_elapsed_seconds < _DURATION_S + 1.0


def test_long_stall_does_not_hide_behind_nominal_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    accounting = _run(monkeypatch, enqueue_s=0.01, count_s=0.01, stall_at_enqueue=450, stall_s=30.0)

    assert accounting.offering_elapsed_seconds > _DURATION_S + 20.0
    assert accounting.actual_offered_per_sec == pytest.approx(
        accounting.submitted / accounting.offering_elapsed_seconds
    )
    with pytest.raises(AssertionError, match="offered rate outside"):
        overload_module.assert_overload_acceptance(accounting)


def test_mid_step_stall_catch_up_is_visible_in_the_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    accounting = _run(monkeypatch, enqueue_s=0.01, count_s=0.01, stall_at_enqueue=80, stall_s=10.0)

    assert accounting.max_tick_batch >= 70
    assert accounting.offering_elapsed_seconds == pytest.approx(_DURATION_S, abs=0.5)
