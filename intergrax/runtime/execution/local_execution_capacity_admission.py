# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Process-local root execution capacity admission (W1-A)."""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from intergrax.contracts.execution_capacity_admission import (
    ExecutionCapacityAdmissionPort,
    ExecutionCapacityAdmissionRequest,
    ExecutionCapacityAdmissionTimeoutError,
    ExecutionCapacityExceededError,
    ExecutionCapacityOverloadMode,
    ExecutionCapacityPermit,
    ExecutionCapacityPolicy,
)


class ExecutionCapacityQueueFullError(ExecutionCapacityExceededError):
    """Overload refusal: the bounded waiting line is full. Not a budget or policy denial."""


class ExecutionCapacitySelfDeadlockError(
    ExecutionCapacityAdmissionTimeoutError,
    ExecutionCapacityExceededError,
):
    """Refusal of a wait that only the waiting task itself could end.

    Subclasses the timeout error because waiting would end in that timeout.
    """


# Queue waits kept for the latency percentiles; older ones are dropped.
WAIT_SAMPLE_LIMIT = 256


@dataclass(frozen=True, slots=True)
class LocalExecutionCapacitySnapshot:
    """Load and degradation of one process-local admission since it was composed.

    ``queued_total``, ``refused_total`` and ``timed_out_total`` count every admission that was not
    served at once. Wait figures cover the last ``WAIT_SAMPLE_LIMIT`` queued admissions that were
    granted or timed out; they are ``None`` while nothing was measured.
    """

    capacity: int
    active: int
    waiting: int
    admitted_total: int
    queued_total: int
    refused_total: int
    timed_out_total: int
    wait_seconds_p50: float | None
    wait_seconds_p95: float | None
    wait_seconds_max: float | None


def _nearest_rank(ordered: list[float], percent: int) -> float | None:
    if not ordered:
        return None
    return ordered[math.ceil(len(ordered) * percent / 100) - 1]


class _LocalRootCapacityState:
    """Shared acquire/release ledger for admission and permits (module-internal).

    Process-local: one instance on one event loop. It is not distributed admission.

    Fairness: waiters are grouped by tenant; a freed slot goes to the tenants in
    round-robin order, first-in first-out inside a tenant. The k-th waiter of a tenant is
    granted within ``k * T`` freed slots, ``T`` being the number of tenants waiting.
    """

    __slots__ = (
        "_active",
        "_capacity",
        "_holders",
        "_max_waiting",
        "_max_waiting_per_tenant",
        "_waiting",
    )

    def __init__(
        self,
        capacity: int,
        *,
        max_waiting: int | None = None,
        max_waiting_per_tenant: int | None = None,
    ) -> None:
        self._capacity = capacity
        self._max_waiting = max_waiting
        self._max_waiting_per_tenant = max_waiting_per_tenant
        self._active = 0
        self._holders: dict[asyncio.Task[object], int] = {}
        self._waiting: dict[str | None, deque[asyncio.Future[None]]] = {}

    @property
    def active_count(self) -> int:
        return self._active

    @property
    def waiting_count(self) -> int:
        return sum(len(line) for line in self._waiting.values())

    def _record_holder(self) -> asyncio.Task[object] | None:
        task = asyncio.current_task()
        if task is not None:
            self._holders[task] = self._holders.get(task, 0) + 1
        return task

    def _forget_holder(self, task: asyncio.Task[object] | None) -> None:
        if task is None:
            return
        remaining = self._holders.get(task, 0) - 1
        if remaining > 0:
            self._holders[task] = remaining
        else:
            self._holders.pop(task, None)

    def _grant_next(self) -> None:
        while self._active < self._capacity and self._waiting:
            tenant = next(iter(self._waiting))
            line = self._waiting.pop(tenant)
            waiter = line.popleft()
            if line:
                self._waiting[tenant] = line
            if waiter.done():
                continue
            self._active += 1
            waiter.set_result(None)

    def _discard_waiter(self, tenant: str | None, waiter: asyncio.Future[None]) -> None:
        line = self._waiting.get(tenant)
        if line is None or waiter not in line:
            return
        line.remove(waiter)
        if not line:
            del self._waiting[tenant]

    async def release_one(self, holder: asyncio.Task[object] | None = None) -> None:
        if self._active <= 0:
            raise RuntimeError("root execution capacity release without matching acquisition")
        self._active -= 1
        self._forget_holder(holder)
        self._grant_next()

    async def acquire_reject(self) -> asyncio.Task[object] | None:
        if self._active >= self._capacity or self._waiting:
            raise ExecutionCapacityExceededError("root execution capacity saturated")
        self._active += 1
        return self._record_holder()

    def check_may_wait(self, tenant: str | None) -> bool:
        """Return True when the caller has to queue; raise when it may not."""
        if self._active < self._capacity and not self._waiting:
            return False
        task = asyncio.current_task()
        if task is not None and self._holders.get(task, 0) >= self._capacity:
            raise ExecutionCapacitySelfDeadlockError(
                "nested root admission: every root slot is held by the waiting task"
            )
        if self._max_waiting is not None and self.waiting_count >= self._max_waiting:
            raise ExecutionCapacityQueueFullError("root execution admission queue is full")
        if (
            self._max_waiting_per_tenant is not None
            and len(self._waiting.get(tenant, ())) >= self._max_waiting_per_tenant
        ):
            raise ExecutionCapacityQueueFullError("root execution admission queue share of the tenant is full")
        return True

    async def wait_for_slot(self, tenant: str | None) -> None:
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiting.setdefault(tenant, deque()).append(waiter)
        try:
            await waiter
        except asyncio.CancelledError:
            if waiter.done() and not waiter.cancelled():
                # Granted, then cancelled before resuming: hand the slot on.
                self._active -= 1
                self._grant_next()
            else:
                self._discard_waiter(tenant, waiter)
            raise

    def take_free_slot(self) -> None:
        self._active += 1

    def hold_slot(self) -> asyncio.Task[object] | None:
        return self._record_holder()


class _LocalExecutionCapacityPermit:
    __slots__ = ("_capacity_state", "_holder", "_released", "_release_guard")

    def __init__(
        self,
        capacity_state: _LocalRootCapacityState,
        holder: asyncio.Task[object] | None,
    ) -> None:
        self._capacity_state = capacity_state
        self._holder = holder
        self._released = False
        self._release_guard = asyncio.Lock()

    async def _await_release_task(self, release_task: asyncio.Task[None]) -> None:
        while not release_task.done():
            try:
                await asyncio.shield(release_task)
            except asyncio.CancelledError:
                continue
        if release_task.cancelled():
            raise RuntimeError("invariant: capacity release task cancelled")
        exc = release_task.exception()
        if exc is not None:
            raise exc

    async def release(self) -> None:
        async with self._release_guard:
            if self._released:
                return
            release_task = asyncio.create_task(
                self._capacity_state.release_one(self._holder),
            )
            cancelled = False
            try:
                await asyncio.shield(release_task)
            except asyncio.CancelledError:
                cancelled = True
            await self._await_release_task(release_task)
            self._released = True
            if cancelled:
                raise asyncio.CancelledError()


class LocalExecutionCapacityAdmission(ExecutionCapacityAdmissionPort):
    """Bounded process-local root execution slots (single capacity state for all overload modes).

    Process-local only, never evidence of distributed admission. ``max_waiting`` and
    ``max_waiting_per_tenant`` bound the line in WAIT mode; ``None`` leaves it unbounded,
    so host composition passes both. ``on_backpressure`` is called once for every
    admission that was queued or refused.
    """

    __slots__ = (
        "_admitted_total",
        "_capacity_state",
        "_clock",
        "_on_backpressure",
        "_policy",
        "_queued_total",
        "_refused_total",
        "_timed_out_total",
        "_wait_samples",
    )

    def __init__(
        self,
        policy: ExecutionCapacityPolicy,
        *,
        max_waiting: int | None = None,
        max_waiting_per_tenant: int | None = None,
        on_backpressure: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if type(policy) is not ExecutionCapacityPolicy:
            raise TypeError("policy must be ExecutionCapacityPolicy")
        for bound in (max_waiting, max_waiting_per_tenant):
            if bound is not None and bound < 0:
                raise ValueError("admission queue bounds must not be negative")
        self._policy = policy
        self._on_backpressure = on_backpressure
        self._clock = clock
        self._admitted_total = 0
        self._queued_total = 0
        self._refused_total = 0
        self._timed_out_total = 0
        self._wait_samples: deque[float] = deque(maxlen=WAIT_SAMPLE_LIMIT)
        self._capacity_state = _LocalRootCapacityState(
            policy.max_concurrent_root_executions,
            max_waiting=max_waiting,
            max_waiting_per_tenant=max_waiting_per_tenant,
        )

    @property
    def active_count(self) -> int:
        """Root slots held in this process."""
        return self._capacity_state.active_count

    @property
    def waiting_count(self) -> int:
        """Admissions queued in this process."""
        return self._capacity_state.waiting_count

    def snapshot(self) -> LocalExecutionCapacitySnapshot:
        """Current load, degradation counters and measured queue wait of this process."""
        ordered = sorted(self._wait_samples)
        return LocalExecutionCapacitySnapshot(
            capacity=self._policy.max_concurrent_root_executions,
            active=self.active_count,
            waiting=self.waiting_count,
            admitted_total=self._admitted_total,
            queued_total=self._queued_total,
            refused_total=self._refused_total,
            timed_out_total=self._timed_out_total,
            wait_seconds_p50=_nearest_rank(ordered, 50),
            wait_seconds_p95=_nearest_rank(ordered, 95),
            wait_seconds_max=ordered[-1] if ordered else None,
        )

    def _signal_backpressure(self) -> None:
        if self._on_backpressure is not None:
            self._on_backpressure()

    async def acquire(
        self,
        request: ExecutionCapacityAdmissionRequest,
    ) -> ExecutionCapacityPermit:
        if type(request) is not ExecutionCapacityAdmissionRequest:
            raise TypeError("request must be ExecutionCapacityAdmissionRequest")
        state = self._capacity_state
        if self._policy.overload_mode is ExecutionCapacityOverloadMode.REJECT:
            try:
                holder = await state.acquire_reject()
            except ExecutionCapacityExceededError:
                self._refused_total += 1
                self._signal_backpressure()
                raise
            self._admitted_total += 1
            return _LocalExecutionCapacityPermit(state, holder)
        assert self._policy.wait_timeout_seconds is not None
        try:
            must_wait = state.check_may_wait(request.tenant_id)
        except (ExecutionCapacityExceededError, ExecutionCapacityAdmissionTimeoutError):
            self._refused_total += 1
            self._signal_backpressure()
            raise
        if must_wait:
            self._queued_total += 1
            self._signal_backpressure()
            queued_at = self._clock()
            try:
                await asyncio.wait_for(
                    state.wait_for_slot(request.tenant_id),
                    timeout=self._policy.wait_timeout_seconds,
                )
            except TimeoutError as exc:
                self._timed_out_total += 1
                self._wait_samples.append(self._clock() - queued_at)
                raise ExecutionCapacityAdmissionTimeoutError("timed out waiting for root execution capacity") from exc
            self._wait_samples.append(self._clock() - queued_at)
        else:
            state.take_free_slot()
        self._admitted_total += 1
        return _LocalExecutionCapacityPermit(state, state.hold_slot())
