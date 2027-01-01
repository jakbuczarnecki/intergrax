# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08 P1: the authorized alternative is attempted before the run stops safely."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.execution_identity import peek_active_execution_identity
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.human.pause import CONTROLLED_STOP_REASON_KEY
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.retry.retry_engine import RetryPolicy
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_state import ControlledStopReason, TaskState
from testing_support.root_execution import handle_task_in_root_execution

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


@dataclass(frozen=True)
class _Outcome:
    output: AgentExecutionResult


@pytest.mark.asyncio
@pytest.mark.parametrize("run_retries", [0, 1])
async def test_impossible_goal_stops_only_after_the_allowed_alternative(
    monkeypatch: pytest.MonkeyPatch, run_retries: int
) -> None:
    attempts: list[str] = []
    stopped_while_running: list[bool] = []

    async def execute(self: StrategyExecutionRouter, request: object) -> _Outcome:
        identity = peek_active_execution_identity()
        assert identity is not None
        stopped_while_running.append(CONTROLLED_STOP_REASON_KEY in task.metadata)
        attempts.append(identity[1])
        return _Outcome(
            AgentExecutionResult(
                agent_id="echo",
                run_id=identity[0],
                status=AgentExecutionStatus.FAILED,
                summary="no route",
                errors=["no route"],
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", execute)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    loop = NexusLoop(
        registry, retry_policy=RetryPolicy(max_retries=0), max_run_retries=run_retries, production_mode=False
    )
    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="hello",
        metadata={"workspace_id": "ws-test"},
        context=TaskContext(capability="echo.basic"),
    )

    result = await handle_task_in_root_execution(loop, task)

    assert len(set(attempts)) == len(attempts) == run_retries + 1
    assert not any(stopped_while_running)
    assert result.state is TaskState.FAILED
    assert task.metadata[CONTROLLED_STOP_REASON_KEY] == ControlledStopReason.IMPOSSIBLE.value
