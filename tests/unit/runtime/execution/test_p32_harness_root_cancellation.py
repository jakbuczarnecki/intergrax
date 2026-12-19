# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P32: harness root entry and nested deadline roots keep cancellation admission."""

from __future__ import annotations

import pytest
from intergrax.contracts.execution_deadline.admission import (
    ExecutionProtectedWorkAdmissionResult as R,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_run_id
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.execution.deadline_provider_guard import ExecutionProtectedWorkDeniedError
from intergrax.runtime.execution.deadline_scope import (
    bind_active_execution_protected_work_admission_only,
    peek_active_execution_protected_work_admission,
    reset_active_execution_protected_work_admission_only,
)
from intergrax.runtime.execution.orchestration import execute_root_task, resolve_root_task_identity
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from testing_support.nexus_handle_task_impl_stubs import with_runtime_event_metric_scope

pytestmark = pytest.mark.unit


class _ProbeAdapter(BaseLLMAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.provider = "openai"

    @property
    def context_window_tokens(self) -> int:
        return 8192

    def generate_messages(self, messages):  # type: ignore[no-untyped-def]
        del messages
        return "unused"


class _StubAdmission:
    def __init__(self, result) -> None:  # type: ignore[no-untyped-def]
        self.result = result

    def assert_can_start_protected_work(self):  # type: ignore[no-untyped-def]
        return self.result


async def _run_harness(task: Task, monkeypatch, calls: list[str], observed: dict[str, object]):  # type: ignore[no-untyped-def]
    loop = NexusLoop(AgentRegistry(), production_mode=False)
    adapter = _ProbeAdapter()

    async def _impl(t: Task) -> TaskResult:
        try:
            adapter._execute(lambda: calls.append("call") or "ok")
        except ExecutionProtectedWorkDeniedError as exc:
            observed["denied"] = exc.result
            raise
        return TaskResult(
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            task_id=t.task_id,
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
        )

    monkeypatch.setattr(loop, "_handle_task_impl", with_runtime_event_metric_scope(_impl))
    identity = resolve_root_task_identity(run_id=mint_run_id(), attempt_id=mint_attempt_id())
    return await execute_root_task(task, nexus_loop=loop, identity=identity)


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", agent_id="agent-1", message="execute")


@pytest.mark.asyncio
async def test_gap_a_cancelled_task_via_execute_root_task_starts_no_provider_call(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    task = _task()
    CancellationCoordinator.request(task, reason="operator")
    calls: list[str] = []
    observed: dict[str, object] = {}
    try:
        await _run_harness(task, monkeypatch, calls, observed)
    except Exception:
        pass
    assert calls == []
    assert observed.get("denied") is R.CANCELLED


@pytest.mark.asyncio
async def test_gap_a_uncancelled_task_via_execute_root_task_still_calls_provider(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[str] = []
    result = await _run_harness(_task(), monkeypatch, calls, {})
    assert result.state is TaskState.COMPLETED
    assert calls == ["call"]
    assert peek_active_execution_protected_work_admission() is None


@pytest.mark.asyncio
async def test_gap_a_outer_denial_not_weakened_by_harness_root(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[str] = []
    observed: dict[str, object] = {}
    outer = _StubAdmission(R.EXPIRED)
    token = bind_active_execution_protected_work_admission_only(outer)
    try:
        try:
            await _run_harness(_task(), monkeypatch, calls, observed)
        except Exception:
            pass
        assert peek_active_execution_protected_work_admission() is outer
    finally:
        reset_active_execution_protected_work_admission_only(token)
    assert calls == []
    assert observed["denied"] is R.EXPIRED


# --- Gap B: nested root with a deadline resolver must not drop the enclosing admission ---


class _NestedDelegate:
    def __init__(self, observed: dict[str, object]) -> None:
        self._observed = observed

    async def execute(self, request):  # type: ignore[no-untyped-def]
        del request
        admission = peek_active_execution_protected_work_admission()
        self._observed["result"] = admission.assert_can_start_protected_work() if admission is not None else None
        return "done"


async def _run_nested_with_resolver(outer, view=None) -> dict[str, object]:  # type: ignore[no-untyped-def]
    from intergrax.contracts.delegation_authority import ParentExecutionAuthority
    from intergrax.runtime.execution.deadline_authority import (
        ExecutionDeadlineAuthorityResolver,
        InMemoryExecutionDeadlinePersistence,
    )
    from intergrax.runtime.execution.request import ExecutionRequest
    from intergrax.runtime.execution.runtime import (
        ExecutionRuntime,
        RootExecutionOptions,
        resolve_root_execution_context,
    )

    observed: dict[str, object] = {}
    runtime = ExecutionRuntime(
        _NestedDelegate(observed),
        deadline_authority_resolver=ExecutionDeadlineAuthorityResolver(
            InMemoryExecutionDeadlinePersistence(),
        ),
        root_cancellation_view=view,
    )
    context = resolve_root_execution_context(
        RootExecutionOptions(
            authority=ParentExecutionAuthority.unrestricted_root(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            tenant_id="t1",
        )
    )
    token = bind_active_execution_protected_work_admission_only(outer)
    try:
        try:
            await runtime.execute(ExecutionRequest(input="x", output_type=str), context)
        except Exception as exc:  # noqa: BLE001
            observed["error"] = exc
        assert peek_active_execution_protected_work_admission() is outer
    finally:
        reset_active_execution_protected_work_admission_only(token)
    return observed


@pytest.mark.asyncio
async def test_gap_b_deadline_root_without_view_is_refused() -> None:
    with pytest.raises(ValueError, match="cancellation view"):
        await _run_nested_with_resolver(_StubAdmission(R.CANCELLED))


@pytest.mark.asyncio
async def test_gap_b_nested_deadline_root_with_view_keeps_outer_denial() -> None:
    from intergrax.runtime.execution.protected_work_admission import StaticCancellationView

    observed = await _run_nested_with_resolver(_StubAdmission(R.CANCELLED), StaticCancellationView(cancelled=False))
    assert observed.get("result") is R.CANCELLED, observed


@pytest.mark.asyncio
async def test_gap_b_nested_deadline_root_no_outer_is_available() -> None:
    from intergrax.runtime.execution.deadline_scope import (
        peek_active_execution_protected_work_admission as peek,
    )

    assert peek() is None
    from intergrax.runtime.execution.protected_work_admission import StaticCancellationView

    observed = await _run_nested_with_resolver(_StubAdmission(R.AVAILABLE), StaticCancellationView(cancelled=False))
    assert observed.get("result") is R.AVAILABLE, observed
