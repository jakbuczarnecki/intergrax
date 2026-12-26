# © Artur Czarnecki. All rights reserved.

"""OPD-101 (row D6-11): run-owned hook producers name the tenant that owns the resource."""

from __future__ import annotations

import pytest
from intergrax.context.bootstrap import bootstrap_context_catalog, reset_context_catalog_bootstrap_for_tests
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.hooks.hook_context import HookContext, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.middleware.base import RuntimeMiddleware
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.execution.execution_graph import ExecutionNode
from intergrax.runtime.nexus.uaep import UAEPExecutor
from intergrax.runtime.security.defense_plugin import (
    PluginSecurityDefenseMiddleware,
    SecurityFailMode,
    SecurityInspectionResult,
)
from intergrax.runtime.task.task import TaskContext
from testing_support.builder import (
    FakeLLMAdapter,
    build_in_memory_session_manager,
    build_task_for_tests,
    canonical_execution_identity_scope,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.asyncio]


class _ScopeProbe:
    """Defense plugin on run-owned hook points; inspect runs only when the tenant scope passed."""

    plugin_id = "probe.tenant.producers"
    version = "1"
    hook_points = frozenset({HookPoint.BEFORE_CONTEXT_BUILD, HookPoint.BEFORE_STEP, HookPoint.BEFORE_VALIDATION})
    priority = 59
    fail_mode = SecurityFailMode.FAIL_CLOSED

    def __init__(self) -> None:
        self.inspected: list[HookPoint] = []

    def inspect(self, point: HookPoint, ctx: HookContext) -> SecurityInspectionResult:
        self.inspected.append(point)
        return SecurityInspectionResult(allowed=True, plugin_id=self.plugin_id)


class _Recorder(RuntimeMiddleware):
    priority = 1
    name = "SubjectRecorder"

    def __init__(self) -> None:
        self.seen: dict[HookPoint, tuple[str | None, str | None]] = {}

    def _record(self, point: HookPoint, ctx: HookContext) -> HookResult:
        self.seen[point] = (ctx.subject.tenant_id, ctx.subject.resource_tenant_id)
        return HookResult()

    async def before(self, point: HookPoint, ctx: HookContext) -> HookResult:
        return self._record(point, ctx)

    async def after(self, point: HookPoint, ctx: HookContext) -> HookResult:
        return self._record(point, ctx)


def _pipeline() -> tuple[MiddlewarePipeline, _ScopeProbe, _Recorder]:
    probe, recorder = _ScopeProbe(), _Recorder()
    pipeline = MiddlewarePipeline()
    pipeline.attach_runtime_middleware_if_absent(recorder)
    pipeline.attach_runtime_middleware_if_absent(PluginSecurityDefenseMiddleware(probe))
    return pipeline, probe, recorder


class _Agent:
    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="scope-probe", name="Scope Probe", description="probe", capabilities=["stub.basic"], max_steps=3
        )

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        raise NotImplementedError

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(fixed_text="stub"), enable_rag=False, production_mode=False, tenant_id="t1"
        )
        return RuntimeContext.build(config=config, session_manager=build_in_memory_session_manager())

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        return [AgentStep(step_id="s1", step_name="only", step_index=0)]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        return StepOutput(step_id=step.step_id, summary="ok")

    def decide_after_step(
        self, step: AgentStep, output: StepOutput | None, ctx: RuntimeExecutionContext
    ) -> AgentDecision:
        return AgentDecision(type=AgentDecisionType.COMPLETE, reason="done")

    def validate(self, result: object) -> object:
        from intergrax.contracts.validation import ValidationResult

        return ValidationResult(valid=True)


async def test_uaep_run_hooks_name_the_request_tenant_as_resource_owner() -> None:
    pipeline, probe, recorder = _pipeline()
    request = RuntimeRequest(
        tenant_id="t1",
        user_id="u1",
        session_id="s1",
        agent_id="scope-probe",
        message="hi",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        metadata={},
    )
    token = bind_active_execution_identity(
        run_id=mint_run_id(), attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
    )
    try:
        _, validation, _ = await UAEPExecutor(middleware=pipeline).execute(_Agent(), request)
    finally:
        reset_active_execution_identity(token)

    assert validation.valid
    assert set(probe.inspected) == set(_ScopeProbe.hook_points)
    run_owned = {
        HookPoint.BEFORE_CONTEXT_BUILD,
        HookPoint.AFTER_CONTEXT_BUILD,
        HookPoint.BEFORE_STEP,
        HookPoint.AFTER_STEP,
        HookPoint.AFTER_LLM_OUTPUT,
        HookPoint.BEFORE_VALIDATION,
        HookPoint.AFTER_VALIDATION,
    }
    assert {point: recorder.seen.get(point) for point in run_owned} == dict.fromkeys(run_owned, ("t1", "t1"))


class _SmallAdapter(BaseLLMAdapter):
    provider = "fake"
    model = "fake-small"

    @property
    def context_window_tokens(self) -> int:
        return 4096

    def generate_messages(self, messages, **kwargs) -> LLMAdapterResponse:
        return LLMAdapterResponse(content="ok")


async def test_graph_context_build_hooks_name_the_task_tenant_as_resource_owner() -> None:
    reset_context_catalog_bootstrap_for_tests()
    bootstrap_context_catalog(register_shipped=True, discover_entry_points=False)
    try:
        pipeline, probe, recorder = _pipeline()
        manager = ContextManager(
            event_bus=RuntimeEventBus(),
            context_engine=DefaultNexusContextEngine(engine_id="default"),
            llm_adapter=_SmallAdapter(),
            middleware=pipeline,
        )
        task = build_task_for_tests(seed="scope-producers", tenant_id="t1", user_id="u1", message="hello").model_copy(
            update={"context": TaskContext()}
        )
        node = ExecutionNode(node_id="n1", agent_id="a1", capability="cap.test")
        with canonical_execution_identity_scope("scope-producers"):
            await manager.build_agent_context_async(task, node, {})
    finally:
        reset_context_catalog_bootstrap_for_tests()

    assert probe.inspected == [HookPoint.BEFORE_CONTEXT_BUILD]
    assert recorder.seen == {
        HookPoint.BEFORE_CONTEXT_BUILD: ("t1", "t1"),
        HookPoint.AFTER_CONTEXT_BUILD: ("t1", "t1"),
    }
