# © Artur Czarnecki. All rights reserved.

"""CE-3.1, CE-3.9, CE-3.10: DefaultNexusContextEngine."""

from __future__ import annotations

import pytest
from intergrax.context.contracts import (
    ContextAssemblyRequest,
    ContextBudgetSnapshot,
    ContextDecisionSnapshot,
    ContextFragment,
    ContextFragmentSource,
    ContextProviderContext,
)
from intergrax.context.provider_descriptor import build_provider_descriptor
from intergrax.context.registry import ContextPluginRegistry
from intergrax.contracts.context_assembly import TaskContextAssemblyOptions
from intergrax.contracts.data_classification import DataClassification
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.context.assembly_runtime_deps import (
    build_context_assembly_runtime_dependencies,
)
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _SmallWindowAdapter(BaseLLMAdapter):
    provider = "fake"
    model = "fake-small"

    def __init__(self, window: int = 512) -> None:
        super().__init__()
        self._window = window

    @property
    def context_window_tokens(self) -> int:
        return self._window

    def generate_messages(self, messages, **kwargs) -> LLMAdapterResponse:
        _ = messages, kwargs
        return LLMAdapterResponse(content="ok")


@pytest.mark.asyncio
async def test_default_engine_assembles_with_compiler_and_preflight() -> None:
    adapter = _SmallWindowAdapter(window=512)
    config = RuntimeConfig(llm_adapter=adapter, production_mode=False)
    engine = DefaultNexusContextEngine(engine_id="default")
    request = ContextAssemblyRequest(
        trace_id="t1",
        run_id="r1",
        task_id="task1",
        tenant_id="tenant1",
        assembly_scope="acp_step",
        objective="test",
        decision_profile=ContextDecisionSnapshot(),
        budget_policy=ContextBudgetSnapshot(max_tokens_estimate=200),
        assembly_options=TaskContextAssemblyOptions(),
    )
    messages = [ChatMessage(role="user", content="short prompt")]
    runtime = build_context_assembly_runtime_dependencies(
        runtime_config=config,
        messages=messages,
        max_output_tokens=64,
    )
    provider_ctx = ContextProviderContext(
        engine_id="default",
        runtime=runtime,
        handles={
            "runtime_config": config,
            "messages": messages,
            "max_output_tokens": 64,
        },
    )

    assembled = await engine.assemble(request, provider_ctx=provider_ctx)

    assert assembled.total_tokens <= assembled.budget_tokens
    assert not assembled.fragments_included
    assert assembled.messages


class _CollectOnceProvider:
    provider_id = "test.collect"

    @property
    def supported_sources(self) -> frozenset[ContextFragmentSource]:
        return frozenset({ContextFragmentSource.CUSTOM})

    @property
    def descriptor(self):
        return build_provider_descriptor(
            self.provider_id,
            provider_version="1.0.0",
            supported_sources=self.supported_sources,
        )

    async def collect(
        self,
        request: ContextAssemblyRequest,
        ctx: ContextProviderContext,
    ) -> list[ContextFragment]:
        _ = request
        return [
            ContextFragment(
                fragment_id="frag-a",
                source=ContextFragmentSource.CUSTOM,
                source_id="src-a",
                content="duplicate body",
                token_estimate=4,
                relevance_score=0.8,
                freshness_score=0.8,
                confidence_score=0.8,
                mandatory=False,
                content_hash="same-hash",
                sensitivity=DataClassification.INTERNAL,
            ),
            ContextFragment(
                fragment_id="frag-b",
                source=ContextFragmentSource.CUSTOM,
                source_id="src-b",
                content="duplicate body",
                token_estimate=4,
                relevance_score=0.8,
                freshness_score=0.8,
                confidence_score=0.8,
                mandatory=False,
                content_hash="same-hash",
                sensitivity=DataClassification.INTERNAL,
            ),
        ]


@pytest.mark.asyncio
async def test_engine_emits_candidate_bus_events() -> None:
    adapter = _SmallWindowAdapter(window=512)
    config = RuntimeConfig(llm_adapter=adapter, production_mode=False)
    registry = ContextPluginRegistry()
    registry.add_provider(_CollectOnceProvider())
    engine = DefaultNexusContextEngine(engine_id="default", registry=registry)
    bus = RuntimeEventBus(record_history=True)
    task_id = mint_task_id()
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=mint_execution_id(),
    )
    try:
        request = ContextAssemblyRequest(
            trace_id="t1",
            run_id=run_id,
            task_id=task_id,
            tenant_id="tenant1",
            assembly_scope="graph_node",
            objective="test",
            decision_profile=ContextDecisionSnapshot(),
            budget_policy=ContextBudgetSnapshot(max_tokens_estimate=200),
            assembly_options=TaskContextAssemblyOptions(),
            graph_node_id="node-1",
        )
        messages = [ChatMessage(role="user", content="short prompt")]
        runtime = build_context_assembly_runtime_dependencies(
            runtime_config=config,
            messages=messages,
            max_output_tokens=64,
            event_bus=bus,
            node_id="node-1",
            agent_id="agent-1",
        )
        provider_ctx = ContextProviderContext(
            engine_id="default",
            runtime=runtime,
            handles={
                "runtime_config": config,
                "messages": messages,
                "max_output_tokens": 64,
                "event_bus": bus,
                "node_id": "node-1",
                "agent_id": "agent-1",
            },
        )

        assembled = await engine.assemble(request, provider_ctx=provider_ctx)

        types = [event.event_type for event in bus.history]
        assert RuntimeEventType.CONTEXT_CANDIDATE_COLLECTED in types
        assert RuntimeEventType.CONTEXT_CANDIDATE_DROPPED in types
        assert len(assembled.fragments_included) == 1
        assert assembled.fragments_excluded
    finally:
        reset_active_execution_identity(token)


@pytest.mark.asyncio
async def test_engine_merges_workspace_fragments_into_window() -> None:
    adapter = _SmallWindowAdapter(window=4096)
    config = RuntimeConfig(llm_adapter=adapter, production_mode=False)
    registry = ContextPluginRegistry()
    from intergrax.context.providers.workspace import WorkspaceContextProvider

    registry.add_provider(WorkspaceContextProvider())
    engine = DefaultNexusContextEngine(engine_id="codebase", registry=registry)
    request = ContextAssemblyRequest(
        trace_id="t1",
        run_id="r1",
        task_id="task1",
        tenant_id="tenant1",
        assembly_scope="graph_node",
        objective="fix bug",
        decision_profile=ContextDecisionSnapshot(),
        budget_policy=ContextBudgetSnapshot(max_tokens_estimate=500),
        assembly_options=TaskContextAssemblyOptions(),
    )
    messages = [ChatMessage(role="user", content="fix the handler")]
    runtime = build_context_assembly_runtime_dependencies(
        runtime_config=config,
        messages=messages,
    )
    provider_ctx = ContextProviderContext(
        engine_id="codebase",
        runtime=runtime,
        handles={
            "runtime_config": config,
            "messages": messages,
            "workspace_files": {"handler.py": "def handle():\n    return 42\n"},
            "workspace_max_chunks": 4,
        },
    )

    assembled = await engine.assemble(request, provider_ctx=provider_ctx)

    assert assembled.fragments_included
    assert any("handler.py" in (msg.content or "") for msg in assembled.messages)
