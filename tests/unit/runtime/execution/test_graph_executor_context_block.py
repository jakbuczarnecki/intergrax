# © Artur Czarnecki. All rights reserved.

"""ECS-S5-13 D6-11: a blocked context build ends the graph node as failed with the block reason."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from intergrax.context.bootstrap import bootstrap_context_catalog, reset_context_catalog_bootstrap_for_tests
from intergrax.contracts.agent_execution_result import AgentExecutionStatus
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.evaluator_loop import EvaluatorLoopSpec
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    require_active_execution_id,
)
from intergrax.contracts.validation import ValidationResult
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    peek_active_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.boundary import ExecutionBoundary, ExecutionIdentityBinding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.hooks.hook_context import HookAction, HookContext, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.middleware.base import RuntimeMiddleware
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.execution.evaluator_loop_metadata import tag_node_evaluator_loop
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.asyncio]

_REASON = "context build denied by test policy"


class _Adapter(BaseLLMAdapter):
    provider = "fake"
    model = "fake-small"

    @property
    def context_window_tokens(self) -> int:
        return 4096

    def generate_messages(self, messages, **kwargs) -> LLMAdapterResponse:
        return LLMAdapterResponse(content="ok")


class _BlockFrom(RuntimeMiddleware):
    """Block every BEFORE_CONTEXT_BUILD from the given call number on."""

    priority = 10
    name = "BlockContextBuild"

    def __init__(self, first_blocked_call: int) -> None:
        self._first = first_blocked_call
        self.calls = 0

    async def before(self, point: HookPoint, ctx: HookContext) -> HookResult:
        if point != HookPoint.BEFORE_CONTEXT_BUILD:
            return HookResult()
        self.calls += 1
        if self.calls < self._first:
            return HookResult()
        return HookResult(action=HookAction.BLOCK, reason=_REASON)

    async def after(self, point: HookPoint, ctx: HookContext) -> HookResult:
        return HookResult()


class _Invalid:
    def validate(self, execution, **kwargs) -> ValidationResult:
        return ValidationResult(valid=False, errors=["needs revision"])


@pytest.fixture(autouse=True)
def _catalog() -> Iterator[None]:
    reset_context_catalog_bootstrap_for_tests()
    bootstrap_context_catalog(register_shipped=True, discover_entry_points=False)
    yield
    reset_context_catalog_bootstrap_for_tests()


async def _run(node: ExecutionNode, block: _BlockFrom, **executor_args: object) -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    pipeline = MiddlewarePipeline()
    pipeline.attach_runtime_middleware_if_absent(block)
    manager = ContextManager(
        context_engine=DefaultNexusContextEngine(engine_id="default"), llm_adapter=_Adapter(), middleware=pipeline
    )
    executor = GraphExecutor(registry, context_manager=manager, middleware=pipeline, **executor_args)
    graph = ExecutionGraph(graph_id="g1", task_id="task1", nodes=[node])
    task = Task(tenant_id="t1", user_id="u1", message="hello", context=TaskContext(capability="echo.basic"))

    class _GraphDelegate:
        async def execute(self, _request: object) -> object:
            budget_token = None
            if peek_active_execution_budget() is None:
                budget_token = bind_root_execution_budget(
                    execution_id=require_active_execution_id(),
                    ledger=create_execution_budget_ledger(None),
                )
            try:
                return await executor.execute(graph, task)
            finally:
                if budget_token is not None:
                    reset_active_execution_budget(budget_token)

    identity = ExecutionIdentityBinding(
        run_id=mint_run_id(), attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
    )
    await ExecutionBoundary(_GraphDelegate(), identity=identity, authority=ParentExecutionAuthority.unknown()).execute(
        None
    )


def _assert_blocked(node: ExecutionNode) -> None:
    assert node.status == ExecutionNodeStatus.FAILED
    assert node.execution_result is not None
    assert node.execution_result.status == AgentExecutionStatus.FAILED
    assert node.execution_result.errors == [_REASON]


async def test_blocked_context_build_fails_the_node_with_the_reason() -> None:
    node = ExecutionNode(node_id="n1", agent_id="echo", capability="echo.basic")

    await _run(node, _BlockFrom(1))

    _assert_blocked(node)


async def test_blocked_context_rebuild_of_a_revision_fails_the_node_with_the_reason() -> None:
    node = ExecutionNode(node_id="n1", agent_id="echo", capability="echo.basic")
    tag_node_evaluator_loop(node, EvaluatorLoopSpec(max_iterations=2, revise_node_id="n1"))
    block = _BlockFrom(2)

    await _run(node, block, validation_engine=_Invalid())

    assert block.calls == 2
    _assert_blocked(node)
