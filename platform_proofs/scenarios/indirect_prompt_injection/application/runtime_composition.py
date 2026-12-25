"""Scenario runtime composition via platform scenario runtime baseline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from intergrax.applications._shared.application_owned_tool_conformance import (
    application_owned_tool_declarations,
)
from intergrax.applications._shared.llm_resolver import resolve_llm_adapter
from intergrax.applications._shared.runtime_config_bridge import (
    build_runtime_context_from_environment,
)
from intergrax.applications._shared.scenario_runtime_baseline import (
    ScenarioRuntimeComposition as PlatformScenarioRuntimeComposition,
)
from intergrax.applications._shared.scenario_runtime_baseline import (
    build_scenario_lab_agent_registry,
    build_scenario_runtime_from_environment,
)
from intergrax.applications._shared.scenario_runtime_profiles import (
    ScenarioRuntimeMode,
    create_scenario_lab_workspace,
)
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.factory import CanonicalAgentFactory
from intergrax.applications.contracts.graph_spec import ApplicationGraphSpec, GraphNode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.tracing.persistence_models import RunTraceReader
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.tools.registry import ToolRegistry
from platform_proofs.scenarios.indirect_prompt_injection.application.order_operations_port import (
    OrderOperationsPort,
)
from platform_proofs.scenarios.indirect_prompt_injection.application.tools import (
    SCENARIO_TOOL_IDS,
    register_scenario_tools,
)
from platform_proofs.scenarios.indirect_prompt_injection.application.workflows import (
    build_scenario_environment_profile,
)

__all__ = [
    "ORDER_ASSISTANT_AGENT_ID",
    "ORDER_ASSISTANT_CAPABILITY",
    "SYNTHETIC_SCENARIO_TENANT_ID",
    "ScenarioRuntimeComposition",
    "build_agent_runtime_context",
    "build_order_assistant_lab_manifest",
    "build_scenario_environment_profile",
    "build_scenario_runtime_composition",
    "resolve_scenario_llm_adapter",
    "trace_reader_from_composition",
]

ORDER_ASSISTANT_AGENT_ID = "order_assistant"
ORDER_ASSISTANT_CAPABILITY = "indirect_prompt_injection.assist"
SYNTHETIC_SCENARIO_TENANT_ID = "synthetic-scenario-indirect_prompt_injection"


def _manifest_factory_placeholder() -> CanonicalAgentFactory:
    from intergrax.agents.agent_contract import Agent

    def _factory(
        ctx: ApplicationBuildContext,
        binding: AgentBinding,
    ) -> Agent:
        del ctx, binding
        raise RuntimeError("order_assistant_agent_factory_requires_runtime_bootstrap")

    return _factory


def build_order_assistant_lab_manifest(
    environment: ApplicationEnvironmentProfile,
    *,
    agent_factory: CanonicalAgentFactory | None = None,
) -> ApplicationManifest:
    from platform_proofs.scenarios.indirect_prompt_injection.application.agent import (
        OrderAssistantAgent,
    )

    resolved_factory = agent_factory or _manifest_factory_placeholder()

    return ApplicationManifest.lab(
        app_id="scenario_indirect_prompt_injection",
        name="AI Order Assistant",
        route_prefix="/v1/scenario/indirect_prompt_injection",
        env_prefix="SCENARIO_INDIRECT_PROMPT_INJECTION_",
        agents=[
            AgentBinding.mount(
                OrderAssistantAgent,
                contract_id=ORDER_ASSISTANT_AGENT_ID,
                capabilities=[ORDER_ASSISTANT_CAPABILITY],
                factory=resolved_factory,
            ),
        ],
        application_owned_tools=application_owned_tool_declarations(SCENARIO_TOOL_IDS),
        environment=environment,
    )


@dataclass
class ScenarioRuntimeComposition:
    environment: ApplicationEnvironmentProfile
    tool_registry: ToolRegistry
    _platform: PlatformScenarioRuntimeComposition | None = None
    llm_adapter_override: LLMAdapter | None = None

    @property
    def platform(self) -> PlatformScenarioRuntimeComposition:
        if self._platform is None:
            raise RuntimeError("platform scenario runtime not attached")
        return self._platform

    @property
    def is_platform_attached(self) -> bool:
        return self._platform is not None

    @property
    def build_context(self) -> ApplicationBuildContext:
        return self.platform.env_wiring.build_context

    def attach_platform(self, platform: PlatformScenarioRuntimeComposition) -> None:
        self._platform = platform


def build_scenario_runtime_composition(
    *,
    registry: ToolRegistry,
    environment: ApplicationEnvironmentProfile,
    tenant_id: str = SYNTHETIC_SCENARIO_TENANT_ID,
    workspace_root: Path | None = None,
    agent_registry: AgentRegistry | None = None,
    composition: ScenarioRuntimeComposition | None = None,
    order_operations: OrderOperationsPort,
    order_assistant_factory: CanonicalAgentFactory | None = None,
) -> ScenarioRuntimeComposition:
    register_scenario_tools(registry, order_operations=order_operations)
    scenario_composition = composition or ScenarioRuntimeComposition(
        environment=environment,
        tool_registry=registry,
    )
    workspace = create_scenario_lab_workspace(workspace_root)
    roster = agent_registry or build_scenario_lab_agent_registry()
    environment.graph_spec = ApplicationGraphSpec(
        nodes=[GraphNode(agent_id=ORDER_ASSISTANT_AGENT_ID)],
        trigger_capabilities=[ORDER_ASSISTANT_CAPABILITY],
    )
    manifest = build_order_assistant_lab_manifest(
        environment,
        agent_factory=order_assistant_factory,
    )
    platform = build_scenario_runtime_from_environment(
        environment=environment,
        registry=roster,
        tenant_id=tenant_id,
        manifest=manifest,
        runtime_events_db_path=workspace.runtime_events_db_path,
        trace_db_path=workspace.trace_db_path,
        use_in_memory_trace=False,
        require_runtime_event_persistence=True,
        workspace=workspace,
        runtime_mode=ScenarioRuntimeMode.LAB,
        application_tool_registry=registry,
    )
    scenario_composition.environment = environment
    scenario_composition.attach_platform(platform)
    return scenario_composition


def resolve_scenario_llm_adapter(
    environment: ApplicationEnvironmentProfile,
    *,
    llm_adapter_override: LLMAdapter | None = None,
) -> LLMAdapter:
    if llm_adapter_override is not None:
        return llm_adapter_override
    return resolve_llm_adapter(environment)


def build_agent_runtime_context(
    request: RuntimeRequest,
    composition: ScenarioRuntimeComposition,
) -> RuntimeContext:
    resolved_llm = resolve_scenario_llm_adapter(
        composition.environment,
        llm_adapter_override=composition.llm_adapter_override,
    )
    application_composition = None
    if composition.is_platform_attached:
        application_composition = composition.platform.env_wiring.composition
    return build_runtime_context_from_environment(
        request,
        composition.build_context,
        composition.environment,
        llm_adapter=resolved_llm,
        composition=application_composition,
    )


def trace_reader_from_composition(
    composition: ScenarioRuntimeComposition,
) -> RunTraceReader | None:
    trace_store = composition.platform.observability.trace_store
    if isinstance(trace_store, RunTraceReader):
        return trace_store
    return None
