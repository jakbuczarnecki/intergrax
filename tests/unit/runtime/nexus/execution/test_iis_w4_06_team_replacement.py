# © Artur Czarnecki. All rights reserved.

"""IIS-W4-06: a failed or unavailable role is handed to a qualified agent, never a wider one."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract, AgentRiskLevel
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_lifecycle_state import (
    AgentLifecycleState,
    agent_lifecycle_state_is_routable,
)
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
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
from intergrax.runtime.nexus.execution.graph_executor import (
    ROLE_REPLACEMENT_METADATA_KEY,
    ROLE_REPLACEMENT_REFUSAL_NODE_KEY,
    GraphExecutor,
    RetryCallback,
)
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy
from intergrax.runtime.nexus.retry.retry_types import RetryRecord
from intergrax.runtime.registry.agent_assembly_resolver import substitute_bound_errors
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.contract import build_agent_contract
from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


class _Agent(EchoAgent):
    def __init__(self, **contract_update: object) -> None:
        super().__init__()
        self._contract = build_agent_contract().model_copy(update=contract_update)

    def get_contract(self) -> AgentContract:
        return self._contract


def _registry(*agents: _Agent) -> AgentRegistry:
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    return registry


def _task(**fields: object) -> Task:
    return Task(
        tenant_id="t1",
        user_id="u1",
        message="replace",
        context=TaskContext(capability="echo.basic"),
        **fields,
    )


def _graph(agent_id: str = "alpha") -> ExecutionGraph:
    node = ExecutionNode(node_id="a", agent_id=agent_id, capability="echo.basic")
    return ExecutionGraph(graph_id="g1", task_id="task1", nodes=[node])


def _stub_agents(
    monkeypatch: pytest.MonkeyPatch,
    failing: set[str],
    used_tools: list[str] | None = None,
) -> list[str]:
    """Record which agent each execution ran; ``failing`` agents return FAILED."""
    calls: list[str] = []

    async def _execute(self: StrategyExecutionRouter, request: object) -> object:
        runtime_request = request.input  # type: ignore[attr-defined]
        calls.append(runtime_request.agent_id)
        failed = runtime_request.agent_id in failing
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=runtime_request.agent_id,
                run_id=str(mint_run_id()),
                status=AgentExecutionStatus.FAILED if failed else AgentExecutionStatus.COMPLETED,
                summary="" if failed else "done",
                structured_data={} if failed else {"answer": "done"},
                errors=["boom"] if failed else [],
                used_tools=list(used_tools or []) if failed else [],
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    return calls


async def _run(
    registry: AgentRegistry,
    graph: ExecutionGraph,
    task: Task,
    bus: RuntimeEventBus,
    on_retry: RetryCallback | None = None,
):
    executor = GraphExecutor(
        registry,
        event_bus=bus,
        retry_engine=RetryEngine(registry, policy=RetryPolicy(retry_alternate_agent=False)),
    )

    class _GraphDelegate:
        async def execute(self, _request: object) -> object:
            token = None
            if peek_active_execution_budget() is None:
                token = bind_root_execution_budget(
                    execution_id=require_active_execution_id(),
                    ledger=create_execution_budget_ledger(None),
                )
            try:
                return await executor.execute(graph, task, on_retry=on_retry)
            finally:
                if token is not None:
                    reset_active_execution_budget(token)

    return await ExecutionBoundary(
        _GraphDelegate(),
        identity=ExecutionIdentityBinding(
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        authority=ParentExecutionAuthority.unknown(),
    ).execute(None)


def _decisions(bus: RuntimeEventBus) -> list[tuple[str, str]]:
    found = []
    for event in bus.history:
        data = event.payload.get("data") or {}
        if str(data.get("decision_type", "")).startswith("agent_replace"):
            found.append((data["decision_type"], data["reason"]))
    return found


@pytest.mark.asyncio
async def test_failed_role_is_taken_over_once_and_traced(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_agents(monkeypatch, {"alpha"})
    registry = _registry(_Agent(id="alpha"), _Agent(id="beta"))
    graph, task, bus = _graph(), _task(), RuntimeEventBus(record_history=True)

    executions, _, graph, _ = await _run(registry, graph, task, bus)

    node = graph.nodes[0]
    assert calls == ["alpha", "beta"]
    assert node.status is ExecutionNodeStatus.COMPLETED
    assert node.agent_id == "alpha"
    assert [result.agent_id for result in executions] == ["beta"]
    assert task.metadata[ROLE_REPLACEMENT_METADATA_KEY] == {"a:0": {"replaced": ["alpha"], "current": "beta"}}
    [(decision, reason)] = _decisions(bus)
    assert decision == "agent_replaced"
    assert "old=alpha new=beta" in reason
    assert "attempt=1" in reason
    assert "scope=unchanged" in reason


@pytest.mark.asyncio
async def test_role_exchange_reaches_the_async_retry_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_agents(monkeypatch, {"alpha"})
    registry = _registry(_Agent(id="alpha"), _Agent(id="beta"))
    observed: list[tuple[str, str | None]] = []

    async def on_retry(record: RetryRecord) -> None:
        observed.append((record.reason, record.alternate_agent_id))

    await _run(registry, _graph(), _task(), RuntimeEventBus(record_history=True), on_retry=on_retry)

    assert observed == [("role_replacement", "beta")]


@pytest.mark.asyncio
async def test_every_agent_is_tried_at_most_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_agents(monkeypatch, {"alpha", "beta"})
    registry = _registry(_Agent(id="alpha"), _Agent(id="beta"))
    graph = _graph()

    _, _, graph, _ = await _run(registry, graph, _task(), RuntimeEventBus(record_history=True))

    node = graph.nodes[0]
    assert calls == ["alpha", "beta"]
    assert node.status is ExecutionNodeStatus.FAILED
    assert node.metadata[ROLE_REPLACEMENT_REFUSAL_NODE_KEY] == "no_qualified_substitute"


@pytest.mark.asyncio
async def test_requested_agent_is_not_silently_exchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_agents(monkeypatch, {"alpha"})
    registry = _registry(_Agent(id="alpha"), _Agent(id="beta"))
    graph = _graph()

    _, _, graph, _ = await _run(registry, graph, _task(agent_id="alpha"), RuntimeEventBus(record_history=True))

    assert calls == ["alpha"]
    assert graph.nodes[0].metadata[ROLE_REPLACEMENT_REFUSAL_NODE_KEY] == "explicit_agent_not_replaceable"


@pytest.mark.asyncio
async def test_policy_may_name_the_substitute_of_a_requested_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_agents(monkeypatch, {"alpha"})
    registry = _registry(_Agent(id="alpha"), _Agent(id="beta"), _Agent(id="gamma"))
    task = _task(agent_id="alpha")
    task.metadata["resilience_policy.v1"] = {"alternate_agent_ids": ["gamma"]}

    _, _, graph, _ = await _run(registry, _graph(), task, RuntimeEventBus(record_history=True))

    assert calls == ["alpha", "gamma"]
    assert graph.nodes[0].status is ExecutionNodeStatus.COMPLETED


@pytest.mark.asyncio
async def test_wider_agent_is_not_a_substitute(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_agents(monkeypatch, {"alpha"})
    registry = _registry(_Agent(id="alpha"), _Agent(id="beta", risk_level=AgentRiskLevel.HIGH))

    _, _, graph, _ = await _run(registry, _graph(), _task(), RuntimeEventBus(record_history=True))

    assert calls == ["alpha"]
    assert graph.nodes[0].status is ExecutionNodeStatus.FAILED
    assert graph.nodes[0].metadata[ROLE_REPLACEMENT_REFUSAL_NODE_KEY] == "no_qualified_substitute"


@pytest.mark.asyncio
async def test_uncertain_external_effect_blocks_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_agents(monkeypatch, {"alpha"}, used_tools=["payments.transfer"])
    registry = _registry(_Agent(id="alpha"), _Agent(id="beta"))

    _, _, graph, _ = await _run(registry, _graph(), _task(), RuntimeEventBus(record_history=True))

    assert calls == ["alpha"]
    assert graph.nodes[0].metadata[ROLE_REPLACEMENT_REFUSAL_NODE_KEY] == "external_effect_uncertain"


@pytest.mark.asyncio
async def test_unavailable_planned_agent_is_replaced_before_it_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stub_agents(monkeypatch, set())
    retired = next(state for state in AgentLifecycleState if not agent_lifecycle_state_is_routable(state))
    registry = _registry(_Agent(id="alpha", lifecycle_state=retired), _Agent(id="beta"))

    _, _, graph, _ = await _run(registry, _graph(), _task(), RuntimeEventBus(record_history=True))

    assert calls == ["beta"]
    assert graph.nodes[0].status is ExecutionNodeStatus.COMPLETED


def test_substitute_bounds_name_every_widening() -> None:
    replaced = build_agent_contract().model_copy(update={"allowed_tools": ["read"], "max_cost": 1.0})
    wider = replaced.model_copy(
        update={
            "id": "beta",
            "capabilities": [],
            "allowed_tools": ["read", "write"],
            "risk_level": AgentRiskLevel.HIGH,
            "max_cost": None,
            "max_steps": 50,
        }
    )

    assert set(substitute_bound_errors(replaced, wider, capability="echo.basic")) == {
        "capability_not_declared",
        "tools_exceed_replaced_agent",
        "risk_exceeds_replaced_agent",
        "max_steps_exceeds_replaced_agent",
        "max_cost_exceeds_replaced_agent",
    }
    assert substitute_bound_errors(replaced, replaced, capability="echo.basic") == ()
