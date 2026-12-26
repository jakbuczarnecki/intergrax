# © Artur Czarnecki. All rights reserved.

"""IIS-W6-03: a failed local step is corrected without repeating unrelated or unsafe work."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
    require_active_execution_identity,
)
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.contract import build_agent_contract
from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


class _Agent(EchoAgent):
    def __init__(self, agent_id: str) -> None:
        super().__init__()
        self._contract = build_agent_contract().model_copy(update={"id": agent_id})

    def get_contract(self) -> AgentContract:
        return self._contract


def _registry(*agent_ids: str) -> AgentRegistry:
    registry = AgentRegistry()
    for agent_id in agent_ids:
        registry.register(_Agent(agent_id))
    return registry


def _task() -> Task:
    return Task(
        tenant_id="t1",
        user_id="u1",
        message="correct",
        context=TaskContext(capability="echo.basic"),
    )


def _result(agent_id: str, *, error: str | None, used_tools: list[str] | None = None) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id=agent_id,
        run_id=str(mint_run_id()),
        status=AgentExecutionStatus.FAILED if error else AgentExecutionStatus.COMPLETED,
        summary="" if error else "done",
        structured_data={} if error else {"answer": "done"},
        errors=[error] if error else [],
        used_tools=list(used_tools or []),
    )


def _validate(execution: AgentExecutionResult, _agent: Tier2Agent) -> ValidationResult:
    return ValidationResult(valid=not execution.errors, errors=list(execution.errors))


async def _retry(
    task: Task,
    errors: list[str | None],
    *,
    max_retries: int = 3,
    effect_unsettled: bool = False,
):
    registry = _registry("alpha", "beta")
    calls: list[str] = []

    async def _execute(agent: Tier2Agent) -> AgentExecutionResult:
        calls.append(agent.get_contract().id)
        return _result(calls[-1], error=errors[min(len(calls), len(errors)) - 1])

    execution, records, _ = await RetryEngine(
        registry,
        policy=RetryPolicy(max_retries=max_retries),
    ).execute_with_retry(
        task,
        registry.get("alpha"),
        _execute,
        validate_fn=_validate,
        effect_unsettled=lambda _result: effect_unsettled,
    )
    return execution, records, calls


@pytest.mark.asyncio
async def test_retry_repeats_the_same_agent() -> None:
    execution, records, calls = await _retry(_task(), ["boom", None])

    assert calls == ["alpha", "alpha"]
    assert execution.status is AgentExecutionStatus.COMPLETED
    assert [(record.agent_id, record.alternate_agent_id) for record in records] == [("alpha", None)]


@pytest.mark.asyncio
async def test_identical_failure_is_not_repeated_again() -> None:
    _, records, calls = await _retry(_task(), ["boom"])

    assert calls == ["alpha", "alpha"]
    assert len(records) == 1


@pytest.mark.asyncio
async def test_retry_budget_bounds_changing_failures() -> None:
    _, _, calls = await _retry(_task(), ["one", "two", "three"], max_retries=2)

    assert calls == ["alpha", "alpha", "alpha"]


@pytest.mark.asyncio
async def test_unsettled_effect_is_not_repeated() -> None:
    _, records, calls = await _retry(_task(), ["boom", None], effect_unsettled=True)

    assert calls == ["alpha"]
    assert records == []


@pytest.mark.asyncio
async def test_cancelled_task_is_not_retried() -> None:
    task = _task()
    CancellationCoordinator.request(task)

    _, _, calls = await _retry(task, ["boom", None])

    assert calls == ["alpha"]


@pytest.mark.asyncio
async def test_exchange_policy_is_not_applied_inside_the_step() -> None:
    task = _task()
    task.metadata["resilience_policy.v1"] = {"on_quality_error": "retry_alternate"}

    _, _, calls = await _retry(task, ["boom", None])

    assert calls == ["alpha"]


async def _run_two_independent_nodes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    used_tools: list[str] | None = None,
):
    """Node ``a`` (alpha) fails once; node ``b`` (beta) is independent of it."""
    calls: list[tuple[str, str, str, str]] = []

    async def _execute(self: StrategyExecutionRouter, request: object) -> object:
        agent_id = request.input.agent_id  # type: ignore[attr-defined]
        run_id, attempt_id = require_active_execution_identity()
        first = not any(call[0] == agent_id for call in calls)
        calls.append((agent_id, str(run_id), str(attempt_id), str(require_active_execution_id())))
        failed = agent_id == "alpha" and first
        return SimpleNamespace(
            output=_result(
                agent_id,
                error="boom" if failed else None,
                used_tools=used_tools if failed else None,
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    registry = _registry("alpha", "beta")
    executor = GraphExecutor(registry, event_bus=RuntimeEventBus(record_history=True))
    graph = ExecutionGraph(
        graph_id="g1",
        task_id="task1",
        nodes=[
            ExecutionNode(node_id="a", agent_id="alpha", capability="echo.basic"),
            ExecutionNode(node_id="b", agent_id="beta", capability="echo.basic"),
        ],
    )
    task = _task()

    class _GraphDelegate:
        async def execute(self, _request: object) -> object:
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(
                    execution_id=require_active_execution_id(),
                    ledger=create_execution_budget_ledger(None),
                )
            try:
                return await executor.execute(graph, task)
            finally:
                if token is not None:
                    reset_active_execution_budget(token)

    await ExecutionBoundary(
        _GraphDelegate(),
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)
    return graph, calls


@pytest.mark.asyncio
async def test_local_retry_keeps_identity_and_leaves_independent_work(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, calls = await _run_two_independent_nodes(monkeypatch)

    alpha = [call for call in calls if call[0] == "alpha"]
    assert len(alpha) == 2
    assert alpha[0] == alpha[1]
    assert len([call for call in calls if call[0] == "beta"]) == 1
    assert [node.status for node in graph.nodes] == [ExecutionNodeStatus.COMPLETED] * 2


@pytest.mark.asyncio
async def test_step_with_an_undeclared_tool_effect_is_not_run_again(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, calls = await _run_two_independent_nodes(monkeypatch, used_tools=["payments.transfer"])

    assert [call[0] for call in calls].count("alpha") == 1
    assert graph.nodes[0].status is ExecutionNodeStatus.FAILED
