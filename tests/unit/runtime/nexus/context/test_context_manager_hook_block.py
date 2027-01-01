# © Artur Czarnecki. All rights reserved.

"""ECS-S5-13 D6-11: graph context assembly honours the context-build hook results."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from intergrax.context.bootstrap import bootstrap_context_catalog, reset_context_catalog_bootstrap_for_tests
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.hooks.hook_context import HookAction, HookContext, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.middleware.base import RuntimeMiddleware
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.context.shared_task_context import load_shared_task_context
from intergrax.runtime.nexus.execution.execution_graph import ExecutionNode
from intergrax.runtime.nexus.uaep import UAEPBlockedError
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.builder import build_task_for_tests, canonical_execution_identity_scope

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


class _SpyEngine(DefaultNexusContextEngine):
    def __init__(self) -> None:
        super().__init__(engine_id="default")
        self.assembled = 0

    async def assemble(self, request, *, provider_ctx):
        self.assembled += 1
        return await super().assemble(request, provider_ctx=provider_ctx)


class _Answer(RuntimeMiddleware):
    priority = 10
    name = "ContextHookAnswer"

    def __init__(self, point: HookPoint, action: HookAction) -> None:
        self._point = point
        self._action = action

    def _answer(self, point: HookPoint) -> HookResult:
        if point == self._point:
            return HookResult(action=self._action, reason=_REASON)
        return HookResult()

    async def before(self, point: HookPoint, ctx: HookContext) -> HookResult:
        return self._answer(point)

    async def after(self, point: HookPoint, ctx: HookContext) -> HookResult:
        return self._answer(point)


@pytest.fixture(autouse=True)
def _catalog() -> Iterator[None]:
    reset_context_catalog_bootstrap_for_tests()
    bootstrap_context_catalog(register_shipped=True, discover_entry_points=False)
    yield
    reset_context_catalog_bootstrap_for_tests()


async def _build(point: HookPoint, action: HookAction, engine: _SpyEngine, task: Task) -> object:
    pipeline = MiddlewarePipeline()
    pipeline.attach_runtime_middleware_if_absent(_Answer(point, action))
    manager = ContextManager(
        event_bus=RuntimeEventBus(), context_engine=engine, llm_adapter=_Adapter(), middleware=pipeline
    )
    node = ExecutionNode(node_id="n1", agent_id="a1", capability="cap.test")
    with canonical_execution_identity_scope("hook-block"):
        return await manager.build_agent_context_async(task, node, {})


def _task() -> Task:
    task = build_task_for_tests(seed="hook-block", tenant_id="t1", user_id="u1", message="hello")
    return task.model_copy(update={"context": TaskContext()})


@pytest.mark.parametrize("action", [HookAction.BLOCK, HookAction.ESCALATE])
async def test_blocked_before_context_build_stops_assembly(action: HookAction) -> None:
    engine, task = _SpyEngine(), _task()
    metadata_before = dict(task.metadata)

    with pytest.raises(UAEPBlockedError, match=_REASON):
        await _build(HookPoint.BEFORE_CONTEXT_BUILD, action, engine, task)

    assert engine.assembled == 0
    assert task.metadata == metadata_before


async def test_blocked_after_context_build_does_not_return_a_bundle() -> None:
    engine, task = _SpyEngine(), _task()
    metadata_before = dict(task.metadata)

    with pytest.raises(UAEPBlockedError, match=_REASON):
        await _build(HookPoint.AFTER_CONTEXT_BUILD, HookAction.BLOCK, engine, task)

    assert engine.assembled == 1
    assert task.metadata == metadata_before


@pytest.mark.parametrize("point", [HookPoint.BEFORE_CONTEXT_BUILD, HookPoint.AFTER_CONTEXT_BUILD])
@pytest.mark.parametrize("action", [HookAction.ALLOW, HookAction.MODIFY])
async def test_allow_and_modify_keep_assembling(point: HookPoint, action: HookAction) -> None:
    engine, task = _SpyEngine(), _task()

    bundle = await _build(point, action, engine, task)

    assert engine.assembled == 1
    assert load_shared_task_context(task) == bundle.shared_context
    assert bundle.metadata["engine_id"] == "default"
