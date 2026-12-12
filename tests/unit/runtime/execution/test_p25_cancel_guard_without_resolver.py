# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P25: a cancelled task starts no protected provider call without a deadline resolver."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from intergrax.contracts.execution_identity import mint_attempt_id, mint_run_id, mint_task_id
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.execution.deadline_provider_guard import (
    ExecutionProtectedWorkDeniedError,
    assert_protected_provider_call_allowed,
)
from intergrax.runtime.execution.deadline_scope import (
    bind_active_execution_protected_work_admission_only,
    peek_active_execution_deadline_projection,
    peek_active_execution_monotonic_clock,
    peek_active_execution_protected_work_admission,
    reset_active_execution_protected_work_admission_only,
)
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from tests.fixtures.harness_host_task_execution import build_harness_host_task_execution

pytestmark = pytest.mark.unit


class _ProbeAdapter(BaseLLMAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.provider = "openai"
        self.timeout_seen: list[float | None] = []

    @property
    def context_window_tokens(self) -> int:
        return 8192

    def generate_messages(self, messages):  # type: ignore[no-untyped-def]
        del messages
        return "unused"


def _task() -> Task:
    return Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="p25 cancel guard",
        context=TaskContext(capability="echo.basic"),
        agent_id="search",
    )


def _host() -> HostTaskExecution:
    host = build_harness_host_task_execution(
        NexusLoop(AgentRegistry(), production_mode=False),
        orchestration_triggers=frozenset(),
    )
    assert host._deadline_authority_resolver is None
    return host


async def _run(task: Task, provider_calls: list[str], observed: dict[str, object]):
    adapter = _ProbeAdapter()

    async def _delegate_execute(self, request, *args, **kwargs):  # type: ignore[no-untyped-def]
        observed["admission_during"] = peek_active_execution_protected_work_admission()
        try:
            adapter._execute(lambda: provider_calls.append("call") or "ok")
        except ExecutionProtectedWorkDeniedError as exc:
            observed["denied"] = exc.result
            raise
        return TaskResult(
            task_id=task.task_id,
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="ok",
            agent_id=task.agent_id,
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )

    with patch(
        "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute",
        new=_delegate_execute,
    ):
        return await _host().execute(task, run_id=mint_run_id(), attempt_id=mint_attempt_id())


def _nothing_bound() -> None:
    assert peek_active_execution_protected_work_admission() is None
    assert peek_active_execution_deadline_projection() is None
    assert peek_active_execution_monotonic_clock() is None


@pytest.mark.asyncio
async def test_cancelled_task_without_resolver_starts_no_provider_call() -> None:
    task = _task()
    CancellationCoordinator.request(task, reason="operator")
    calls: list[str] = []
    observed: dict[str, object] = {}

    try:
        await _run(task, calls, observed)
    except Exception:
        pass

    assert calls == []
    assert observed.get("denied") is not None
    _nothing_bound()


@pytest.mark.asyncio
async def test_not_cancelled_task_without_resolver_still_calls_provider() -> None:
    task = _task()
    calls: list[str] = []
    observed: dict[str, object] = {}

    result = await _run(task, calls, observed)

    assert result.state is TaskState.COMPLETED
    assert calls == ["call"]
    assert "denied" not in observed
    _nothing_bound()


@pytest.mark.asyncio
async def test_no_configured_timeout_is_changed_without_resolver() -> None:
    task = _task()
    seen: list[float | None] = []

    from intergrax.runtime.execution.deadline_provider_guard import (
        resolve_active_provider_timeout_seconds,
    )

    async def _delegate_execute(self, request, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(resolve_active_provider_timeout_seconds(30.0))
        seen.append(resolve_active_provider_timeout_seconds(None))
        assert peek_active_execution_deadline_projection() is None
        return TaskResult(
            task_id=task.task_id,
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="ok",
            agent_id=task.agent_id,
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )

    with patch(
        "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute",
        new=_delegate_execute,
    ):
        await _host().execute(task, run_id=mint_run_id(), attempt_id=mint_attempt_id())

    assert seen == [30.0, None]


@pytest.mark.asyncio
async def test_nothing_stays_bound_after_exception() -> None:
    task = _task()

    async def _boom(self, request, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("boom")

    with patch(
        "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute",
        new=_boom,
    ):
        try:
            await _host().execute(task, run_id=mint_run_id(), attempt_id=mint_attempt_id())
        except Exception:
            pass

    _nothing_bound()


def test_guard_without_bound_port_still_allows_adapters_outside_runtime() -> None:
    assert_protected_provider_call_allowed()


@pytest.mark.asyncio
async def test_child_scope_inherits_cancellation_only_admission() -> None:
    import asyncio

    task = _task()
    CancellationCoordinator.request(task, reason="operator")
    outcomes: list[object] = []

    async def _delegate_execute(self, request, *args, **kwargs):  # type: ignore[no-untyped-def]
        async def _child() -> None:
            try:
                assert_protected_provider_call_allowed()
                outcomes.append("allowed")
            except ExecutionProtectedWorkDeniedError as exc:
                outcomes.append(exc.result)

        await asyncio.create_task(_child())
        return TaskResult(
            task_id=task.task_id,
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="ok",
            agent_id=task.agent_id,
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )

    with patch(
        "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute",
        new=_delegate_execute,
    ):
        await _host().execute(task, run_id=mint_run_id(), attempt_id=mint_attempt_id())

    assert len(outcomes) == 1 and outcomes[0] != "allowed"


class _StubAdmission:
    def __init__(self, result) -> None:  # type: ignore[no-untyped-def]
        self.result = result
        self.calls = 0

    def assert_can_start_protected_work(self):  # type: ignore[no-untyped-def]
        self.calls += 1
        return self.result


async def _run_under_outer(outer, task: Task) -> tuple[list[str], dict[str, object]]:  # type: ignore[no-untyped-def]
    calls: list[str] = []
    observed: dict[str, object] = {}
    token = bind_active_execution_protected_work_admission_only(outer)
    try:
        try:
            await _run(task, calls, observed)
        except Exception:
            pass
        assert peek_active_execution_protected_work_admission() is outer
    finally:
        reset_active_execution_protected_work_admission_only(token)
    return calls, observed


@pytest.mark.asyncio
async def test_outer_denial_is_not_weakened_by_inner_root_without_resolver() -> None:
    from intergrax.contracts.execution_deadline.admission import (
        ExecutionProtectedWorkAdmissionResult as R,
    )

    calls, observed = await _run_under_outer(_StubAdmission(R.EXPIRED), _task())

    assert calls == []
    assert observed["denied"] is R.EXPIRED


@pytest.mark.asyncio
async def test_inner_cancellation_denies_when_outer_allows() -> None:
    from intergrax.contracts.execution_deadline.admission import (
        ExecutionProtectedWorkAdmissionResult as R,
    )

    task = _task()
    CancellationCoordinator.request(task, reason="operator")
    calls, observed = await _run_under_outer(_StubAdmission(R.AVAILABLE), task)

    assert calls == []
    assert observed["denied"] is R.CANCELLED


@pytest.mark.asyncio
async def test_outer_result_is_reported_when_both_deny() -> None:
    from intergrax.contracts.execution_deadline.admission import (
        ExecutionProtectedWorkAdmissionResult as R,
    )

    task = _task()
    CancellationCoordinator.request(task, reason="operator")
    _, observed = await _run_under_outer(_StubAdmission(R.EXPIRED), task)

    assert observed["denied"] is R.EXPIRED


@pytest.mark.asyncio
async def test_outer_allows_and_inner_not_cancelled_calls_provider() -> None:
    from intergrax.contracts.execution_deadline.admission import (
        ExecutionProtectedWorkAdmissionResult as R,
    )

    calls, observed = await _run_under_outer(_StubAdmission(R.AVAILABLE), _task())

    assert calls == ["call"]
    assert "denied" not in observed
