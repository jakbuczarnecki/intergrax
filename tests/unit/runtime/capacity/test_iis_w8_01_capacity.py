# © Artur Czarnecki. All rights reserved.

"""IIS-W8-01 phase A: process-local capacity, fan-out, queue and fairness.

Nothing here proves a distributed topology (open decision DEC-07).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest
from intergrax.applications._shared.host_execution_capacity_policy import (
    HostExecutionCapacityPolicyError,
    compose_host_execution_capacity_admission,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.sub_profiles import OrchestrationProfile
from intergrax.contracts.concurrent_execution_work import ConcurrentExecutionWorkPolicy
from intergrax.contracts.execution_capacity_admission import (
    ExecutionCapacityAdmissionRequest,
    ExecutionCapacityAdmissionTimeoutError,
    ExecutionCapacityOverloadMode,
    ExecutionCapacityPermit,
    ExecutionCapacityPolicy,
)
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.runtime.capacity.collector import CapacitySignalCollector
from intergrax.runtime.capacity.queue_depth import make_process_local_admission_depth_provider
from intergrax.runtime.execution.concurrent_execution_work import (
    execute_concurrent_execution_work,
    execute_concurrent_execution_work_resilient,
)
from intergrax.runtime.execution.execution_work_port import ExecutionWorkPort
from intergrax.runtime.execution.local_execution_capacity_admission import (
    ExecutionCapacityQueueFullError,
    ExecutionCapacitySelfDeadlockError,
    LocalExecutionCapacityAdmission,
)
from intergrax.runtime.execution.request import ExecutionRequest

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _request(tenant_id: str = "a") -> ExecutionCapacityAdmissionRequest:
    return ExecutionCapacityAdmissionRequest(
        tenant_id=tenant_id,
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


def _waiting_admission(
    slots: int,
    *,
    max_waiting: int = 16,
    max_waiting_per_tenant: int | None = None,
) -> LocalExecutionCapacityAdmission:
    return LocalExecutionCapacityAdmission(
        ExecutionCapacityPolicy(
            max_concurrent_root_executions=slots,
            overload_mode=ExecutionCapacityOverloadMode.WAIT_WITH_TIMEOUT,
            wait_timeout_seconds=600.0,
        ),
        max_waiting=max_waiting,
        max_waiting_per_tenant=max_waiting_per_tenant,
    )


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


def _acquire_task(
    admission: LocalExecutionCapacityAdmission,
    tenant_id: str = "a",
) -> asyncio.Task[ExecutionCapacityPermit]:
    return asyncio.create_task(admission.acquire(_request(tenant_id)))


@pytest.mark.asyncio
async def test_limit_holds_under_parallel_load() -> None:
    admission = _waiting_admission(3, max_waiting=32)
    active = 0
    peak = 0

    async def run() -> None:
        nonlocal active, peak
        permit = await admission.acquire(_request())
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        await permit.release()

    await asyncio.gather(*(run() for _ in range(30)))

    assert peak == 3
    assert admission.active_count == 0
    assert admission.waiting_count == 0


@pytest.mark.asyncio
async def test_nested_admission_on_own_permit_is_refused_not_awaited() -> None:
    admission = _waiting_admission(1)
    permit = await admission.acquire(_request())

    with pytest.raises(ExecutionCapacitySelfDeadlockError):
        await admission.acquire(_request())

    await permit.release()
    assert admission.active_count == 0


@pytest.mark.asyncio
async def test_cancelled_waiter_and_cancelled_holder_return_the_slot_once() -> None:
    admission = _waiting_admission(1)
    held = await admission.acquire(_request())
    queued = _acquire_task(admission)
    behind = _acquire_task(admission)
    await _settle()

    queued.cancel()
    await held.release()
    await held.release()
    granted = await behind

    with pytest.raises(asyncio.CancelledError):
        await queued
    assert admission.active_count == 1
    await granted.release()
    assert admission.active_count == 0


@pytest.mark.asyncio
async def test_permit_is_released_when_the_work_raises() -> None:
    admission = _waiting_admission(1)

    async def run() -> None:
        permit = await admission.acquire(_request())
        try:
            raise RuntimeError("boom")
        finally:
            await permit.release()

    with pytest.raises(RuntimeError, match="boom"):
        await run()
    assert admission.active_count == 0


@pytest.mark.asyncio
async def test_full_queue_is_refused_with_a_typed_overload() -> None:
    collector = CapacitySignalCollector()
    admission = LocalExecutionCapacityAdmission(
        ExecutionCapacityPolicy(
            max_concurrent_root_executions=1,
            overload_mode=ExecutionCapacityOverloadMode.WAIT_WITH_TIMEOUT,
            wait_timeout_seconds=600.0,
        ),
        max_waiting=1,
        on_backpressure=collector.record_backpressure,
    )
    depth = make_process_local_admission_depth_provider(admission)
    held = await admission.acquire(_request())
    queued = _acquire_task(admission)
    await _settle()
    assert depth() == 1.0

    with pytest.raises(ExecutionCapacityQueueFullError):
        await _acquire_task(admission)

    assert depth() == 1.0
    assert collector.collect()[0].value == 2.0
    await held.release()
    await (await queued).release()


@pytest.mark.asyncio
async def test_two_consumers_are_served_in_turn() -> None:
    admission = _waiting_admission(1, max_waiting=8, max_waiting_per_tenant=4)
    order: list[str] = []
    held = await admission.acquire(_request("a"))

    async def run(tenant_id: str) -> None:
        permit = await admission.acquire(_request(tenant_id))
        order.append(tenant_id)
        await permit.release()

    tasks = [asyncio.create_task(run("a")) for _ in range(4)]
    await _settle()
    tasks.append(asyncio.create_task(run("b")))
    await _settle()
    await held.release()
    await asyncio.gather(*tasks)

    assert order == ["a", "b", "a", "a", "a"]


@pytest.mark.asyncio
async def test_one_tenant_cannot_take_the_whole_queue() -> None:
    admission = _waiting_admission(1, max_waiting=2, max_waiting_per_tenant=1)
    held = await admission.acquire(_request("a"))
    first = _acquire_task(admission, "a")
    await _settle()

    with pytest.raises(ExecutionCapacityQueueFullError):
        await _acquire_task(admission, "a")
    other = _acquire_task(admission, "b")
    await _settle()
    assert admission.waiting_count == 2

    await held.release()
    await (await first).release()
    await (await other).release()


@dataclass(frozen=True, slots=True)
class _Result:
    value: str


class _TreeWorkPort(ExecutionWorkPort[int, _Result, _Result]):
    """Each unit above depth 0 fans out again; leaves record their concurrency."""

    def __init__(self, policy: ConcurrentExecutionWorkPolicy, *, fail: bool = False) -> None:
        self._policy = policy
        self._fail = fail
        self.active = 0
        self.peak = 0

    async def execute(self, request: ExecutionRequest[int, _Result]) -> _Result:
        if request.input > 0:
            await execute_concurrent_execution_work(
                self,
                _requests(request.input - 1, 4),
                policy=self._policy,
            )
            return _Result(value="node")
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0)
            if self._fail:
                raise RuntimeError("leaf failed")
        finally:
            self.active -= 1
        return _Result(value="leaf")


def _requests(depth: int, count: int) -> tuple[ExecutionRequest[int, _Result], ...]:
    return tuple(ExecutionRequest(input=depth, output_type=_Result) for _ in range(count))


@pytest.mark.asyncio
@pytest.mark.parametrize("outer_count", [1, 3, 9])
async def test_nested_fan_out_stays_within_the_outer_limit(outer_count: int) -> None:
    policy = ConcurrentExecutionWorkPolicy(max_concurrency=4)
    port = _TreeWorkPort(policy)

    await execute_concurrent_execution_work(port, _requests(2, outer_count), policy=policy)

    assert 0 < port.peak <= 4
    assert port.active == 0


@pytest.mark.asyncio
async def test_failed_nested_fan_out_leaves_no_work_and_no_narrowed_limit() -> None:
    policy = ConcurrentExecutionWorkPolicy(max_concurrency=4)
    failing = _TreeWorkPort(policy, fail=True)
    outcomes = await execute_concurrent_execution_work_resilient(
        failing,
        _requests(1, 4),
        policy=policy,
    )
    assert all(outcome.error is not None for outcome in outcomes)
    assert failing.active == 0

    flat = _TreeWorkPort(policy)
    await execute_concurrent_execution_work(flat, _requests(0, 8), policy=policy)
    assert flat.peak == 4


def test_host_composition_has_no_silent_limit() -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="iis.w8.01")
    env.orchestration_profile = OrchestrationProfile()
    assert compose_host_execution_capacity_admission(env, max_waiting_root_executions=0) is None

    env.orchestration_profile = OrchestrationProfile(max_inflight_nodes=2)
    assert compose_host_execution_capacity_admission(env, max_waiting_root_executions=0) is not None
    with pytest.raises(HostExecutionCapacityPolicyError):
        compose_host_execution_capacity_admission(env, max_waiting_root_executions=4)


async def test_queued_refused_and_timed_out_admissions_are_reported_with_measured_waits() -> None:
    now = [0.0]
    admission = LocalExecutionCapacityAdmission(
        ExecutionCapacityPolicy(
            max_concurrent_root_executions=1,
            overload_mode=ExecutionCapacityOverloadMode.WAIT_WITH_TIMEOUT,
            wait_timeout_seconds=5.0,
        ),
        max_waiting=1,
        max_waiting_per_tenant=1,
        clock=lambda: now[0],
    )
    held = await admission.acquire(_request("a"))
    assert admission.snapshot().wait_seconds_p95 is None

    async def queued() -> None:
        await (await admission.acquire(_request("b"))).release()

    waiter = asyncio.create_task(queued())
    await asyncio.sleep(0)
    with pytest.raises(ExecutionCapacityQueueFullError):
        await asyncio.create_task(admission.acquire(_request("c")))
    loaded = admission.snapshot()
    now[0] = 2.0
    await held.release()
    await waiter

    served = admission.snapshot()
    assert (loaded.active, loaded.waiting, loaded.queued_total, loaded.refused_total) == (1, 1, 1, 1)
    assert (served.active, served.waiting, served.admitted_total, served.timed_out_total) == (0, 0, 2, 0)
    assert (served.wait_seconds_p50, served.wait_seconds_p95, served.wait_seconds_max) == (2.0, 2.0, 2.0)


async def test_a_wait_timeout_is_counted() -> None:
    admission = LocalExecutionCapacityAdmission(
        ExecutionCapacityPolicy(
            max_concurrent_root_executions=1,
            overload_mode=ExecutionCapacityOverloadMode.WAIT_WITH_TIMEOUT,
            wait_timeout_seconds=0.01,
        ),
        max_waiting=1,
        max_waiting_per_tenant=1,
    )
    held = await admission.acquire(_request("a"))

    with pytest.raises(ExecutionCapacityAdmissionTimeoutError):
        await asyncio.create_task(admission.acquire(_request("b")))
    await held.release()

    report = admission.snapshot()
    assert (report.queued_total, report.timed_out_total, report.admitted_total, report.waiting) == (1, 1, 1, 0)
    assert report.wait_seconds_max is not None
