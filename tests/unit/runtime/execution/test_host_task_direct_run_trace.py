# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""A direct agent run is recorded for the debug trace routes when a trace store is composed."""

from __future__ import annotations

import logging

import pytest
from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.runtime.execution.host_task import (
    TaskBoundAgenticDelegate,
    task_result_from_agent_execution,
)
from intergrax.runtime.governance.post_run_governance_binding import PostRunGovernanceBinding
from intergrax.runtime.nexus.tracing.in_memory_trace_store import InMemoryRunTraceStore
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.task.task import Task

pytestmark = pytest.mark.unit

_RUN = "run-trace-a"


def _task() -> Task:
    return Task(tenant_id="tenant-a", user_id="user-a", message="m", agent_id="agent-a")


def _result(task: Task, status: AgentExecutionStatus):
    return task_result_from_agent_execution(
        task,
        run_id=_RUN,
        execution_result=AgentExecutionResult(
            agent_id="agent-a",
            run_id=_RUN,
            status=status,
            summary="answer",
            artifacts=[],
            structured_data={},
            evidence=[],
            warnings=[],
            used_tools=[],
            next_recommendations=[],
        ),
    )


def _apply(delegate: TaskBoundAgenticDelegate, task: Task, result):
    return delegate._apply_post_run_governance(  # noqa: SLF001
        task, result, run_id=_RUN, attempt_id="attempt-a", started_at=0.0
    )


def _delegate(task: Task, **kwargs: object) -> TaskBoundAgenticDelegate:
    return TaskBoundAgenticDelegate(task, agent_engine=object(), agent_router=object(), **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("status", [AgentExecutionStatus.COMPLETED, AgentExecutionStatus.FAILED])
def test_trace_written_without_binding_and_tenant_scoped(status: AgentExecutionStatus) -> None:
    store = InMemoryRunTraceStore()
    task = _task()
    result = _result(task, status)

    assert _apply(_delegate(task, trace_store=store), task, result) is result

    run = store.read_run(_RUN, "tenant-a")
    assert run.metadata.run_id == _RUN
    assert len(run.events) >= 1
    with pytest.raises(KeyError):
        store.read_run(_RUN, "tenant-b")


def test_no_trace_store_writes_nothing_and_raises_nothing() -> None:
    task = _task()
    result = _result(task, AgentExecutionStatus.COMPLETED)
    assert _apply(_delegate(task), task, result) is result


def test_non_terminal_result_is_not_recorded() -> None:
    store = InMemoryRunTraceStore()
    task = _task()
    result = _result(task, AgentExecutionStatus.COMPLETED)
    result = result.model_copy(
        update={
            "execution_result": result.execution_result.model_copy(update={"status": AgentExecutionStatus.NEEDS_INPUT})
        }
    )
    _apply(_delegate(task, trace_store=store), task, result)
    with pytest.raises(KeyError):
        store.read_run(_RUN, "tenant-a")


def test_store_failure_keeps_result_and_logs_error(caplog: pytest.LogCaptureFixture) -> None:
    class _Broken(InMemoryRunTraceStore):
        def append_event(self, event: object) -> None:  # type: ignore[override]
            raise RuntimeError("secret-payload")

    task = _task()
    result = _result(task, AgentExecutionStatus.COMPLETED)
    with caplog.at_level(logging.ERROR, logger="intergrax.runtime.execution.host_task"):
        assert _apply(_delegate(task, trace_store=_Broken()), task, result) is result
    messages = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert any(_RUN in message and "RuntimeError" in message for message in messages)
    assert not any("secret-payload" in message for message in messages)


def test_with_binding_the_run_is_recorded_once_inside_the_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryRunTraceStore()
    appended: list[object] = []
    original = store.append_event

    def _spy(event: object) -> None:
        appended.append(event)
        original(event)  # type: ignore[arg-type]

    monkeypatch.setattr(store, "append_event", _spy)
    records: list[int] = []

    class _Service:
        def evaluate(self, *args: object, **kwargs: object) -> None:
            return None

    class _RunRecordStore:
        def save(self, *args: object, **kwargs: object) -> None:
            return None

    binding = PostRunGovernanceBinding(
        governance_service=_Service(),  # type: ignore[arg-type]
        run_record_store=_RunRecordStore(),  # type: ignore[arg-type]
        replay_policy_config=ExecutionPolicyConfig(),
    )

    def _failure_reason(_self: object, **kwargs: object) -> None:
        record = kwargs["record_run_trace"]
        records.append(record())  # type: ignore[operator]
        return None

    monkeypatch.setattr(PostRunGovernanceBinding, "failure_reason", _failure_reason)
    task = _task()
    result = _result(task, AgentExecutionStatus.COMPLETED)
    _apply(_delegate(task, trace_store=store, post_run_governance=binding), task, result)

    assert len(records) == 1
    assert len(appended) == 1
    assert store.read_run(_RUN, "tenant-a").metadata.run_id == _RUN
