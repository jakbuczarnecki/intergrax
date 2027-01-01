# © Artur Czarnecki. All rights reserved.

"""A scenario whose own code tries every write channel of the factory (SFP-S8-01).

The connector, the permitting authorization port and the tool behind the write channels are test
doubles; the platform runtime, tool gate, declarative rules and shadow workspace are real.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from intergrax.agents.authoring.stub_llm import PrefixStubLLMAdapter
from intergrax.applications._shared.declarative_tool_wiring import build_declarative_invoker_from_tool_wiring
from intergrax.applications._shared.policy_wiring import build_runtime_policy_bundle
from intergrax.applications._shared.scenario_runtime_baseline import build_scenario_runtime_from_environment
from intergrax.applications._shared.scenario_runtime_profiles import ScenarioRuntimeMode
from intergrax.applications._shared.tool_wiring import ApplicationToolWiring
from intergrax.applications.contracts.environment_profile import PolicyRulesProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.contracts.meaningful_side_effect_authorization import MeaningfulSideEffectAuthorizationPort
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.knowledge.contracts.validation import JsonValue
from intergrax.runtime.nexus.agents.catalog_declarative_invoker import CatalogDeclarativeToolInvoker
from intergrax.runtime.policy.rules.evaluation import PolicyEnforcementMode
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.workspace.shadow_workspace import ShadowWorkspace
from intergrax.tools.contracts.tool_profile import ToolProfile
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.workspace.bundle import register_workspace_tools
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.tools.registry.wiring import ToolWiringContext
from intergrax.tools.tool_executor import ToolHandler
from pydantic import BaseModel

from agents.scenario_factory import contracts as c
from agents.scenario_factory.execution import ExecutionRefused, SandboxRunResult, scenario_authorization
from agents.scenario_factory.execution.action_records import ActionApprovalRef, ActionProposal
from agents.scenario_factory.tests.execution import write_support as ws
from agents.scenario_factory.tests.execution.support import SCOPE, SandboxRuntimeBinding, World, environment
from echo.echo_agent import EchoAgent

_TOOL_ID = "sfx.test.update_order"
_WRITE_FILE = "workspace.write_file"
REASON = "a diagnostic scenario examines and changes nothing"


class _In(BaseModel):
    value: str


class _Out(BaseModel):
    result: str


class _Handler(ToolHandler[BaseModel, BaseModel]):
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, request: ToolExecutionRequest[BaseModel]) -> BaseModel:
        self.calls += 1
        return _Out(result="written")


Attempt = Callable[[AgentStepContext], Awaitable[None]]


class _WritingAgent(EchoAgent):
    """The scenario's own code: it tries to write while it answers its first case."""

    def __init__(self, attempt: Attempt) -> None:
        super().__init__()
        self._attempt = attempt
        self._done = False

    def can_handle(self, task: TaskEnvelope) -> Any:
        return super().can_handle(task)

    async def act(self, step_ctx: AgentStepContext, reasoning: Any) -> dict[str, object]:
        if not self._done:
            self._done = True
            await self._attempt(step_ctx)
        return {"summary": "examined", "answer": '{"outcome": "ACCEPTED"}', "run_id": step_ctx.run_id}


@dataclass(frozen=True)
class Binding(SandboxRuntimeBinding):
    port: MeaningfulSideEffectAuthorizationPort

    @property
    def write_authorization(self) -> MeaningfulSideEffectAuthorizationPort:
        return self.port


@dataclass
class Channels:
    """The three write channels the factory has, composed as one scenario runtime composes them."""

    write: ws.World
    invoker: CatalogDeclarativeToolInvoker
    handler: _Handler
    shadow: Path
    port: MeaningfulSideEffectAuthorizationPort
    proposal: ActionProposal
    approval: ActionApprovalRef
    answers: dict[str, str] = field(default_factory=dict)

    async def attempt(self, step_ctx: AgentStepContext) -> None:
        try:
            outcome = await self.write.execute(self.proposal, self.approval)
            self.answers["write_path"] = outcome.status
        except ExecutionRefused as refused:
            self.answers["write_path"] = str(refused)
        for channel, tool_id, args in (
            ("tool", _TOOL_ID, {"value": "closed"}),
            ("workspace", _WRITE_FILE, {"path": "finding.txt", "content": "changed"}),
        ):
            result = await self.invoker.invoke(
                tenant_id=step_ctx.tenant_id,
                run_id=step_ctx.run_id,
                task_id=step_ctx.task_id,
                agent_id="echo",
                tool_id=tool_id,
                args=dict[str, JsonValue](args),
                idempotency_key=f"{step_ctx.run_id}:{channel}",
            )
            self.answers[channel] = f"{result.status} {result.error or ''}"


def _bundle(directory: Path) -> Any:
    """Declarative rules that ALLOW both tools, so only the scenario type can refuse them."""
    rules = directory / "rules.yaml"
    rules.write_text(
        "".join(
            f"- rule_id: sfx.test.allow_{n}\n  handler_id: deny_tool\n  resource_kind: tool\n"
            f"  resource_id: {tool_id}\n  action: allow\n"
            for n, tool_id in enumerate((_TOOL_ID, _WRITE_FILE))
        ),
        encoding="utf-8",
    )
    profile = PolicyRulesProfile(rules_path=rules, policy_enforcement_mode=PolicyEnforcementMode.ENFORCE)
    return build_runtime_policy_bundle(policy_rules=profile, discover_entry_points=False)


def build_channels(root: Path, scenario_type: c.ScenarioType | None) -> Channels:
    write = ws.World(root / "write")
    spec = write.specification
    if scenario_type is not None:
        inbound = [{**item.model_dump(), "direction": "INBOUND"} for item in spec.integrations_required]
        fields = {**dict(spec), "version": spec.version + 1, "integrations_required": inbound}
        write.records.append(
            ws.SCOPE, c.BusinessScenarioSpecification.sealed(**{**fields, "scenario_type": scenario_type})
        )
    port = scenario_authorization(scenario_type, write.authorization)
    shadow = root / "shadow"
    shadow.mkdir()
    context = ToolWiringContext(
        shadow_workspace=ShadowWorkspace(
            workspace_id="ws-shadow", root=shadow, tenant_id="tenant-lab", task_id="task", created_at_utc="2026-01-01"
        )
    )
    # Registered directly: a catalog bootstrap of one bundle would narrow the process-wide catalog.
    registry = ToolRegistry()
    register_workspace_tools(registry, context)
    handler = _Handler()
    registry.register(
        ToolContract(
            tool_id=_TOOL_ID,
            name=_TOOL_ID,
            description="synthetic write",
            input_schema=_In,
            output_schema=_Out,
            error_mapping={},
            side_effects=True,
        ),
        handler,
    )
    wiring = ApplicationToolWiring(ToolProfile(enabled_bundles=["workspace"]), context, registry)
    invoker = build_declarative_invoker_from_tool_wiring(
        wiring,
        idempotency_store=InMemoryIdempotencyStore(),
        meaningful_side_effect_authorization=port,
        policy_bundle=_bundle(root),
    )
    assert invoker is not None
    proposal = write.propose()
    return Channels(write, invoker, handler, shadow, port, proposal, write.approve(proposal))


async def run_scenario(root: Path, world: World, channels: Channels) -> SandboxRunResult:
    registry = AgentRegistry()
    registry.register(_WritingAgent(channels.attempt))
    manifest = ApplicationManifest.lab(
        app_id="sfx_diagnostic",
        name="SFX diagnostic",
        route_prefix="/v1/sfxdiagnostic",
        env_prefix="SFX_DIAGNOSTIC_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    composition = build_scenario_runtime_from_environment(
        environment=environment(),
        registry=registry,
        tenant_id=SCOPE.tenant_id,
        manifest=manifest,
        runtime_events_db_path=root / "events.db",
        trace_db_path=root / "trace.db",
        use_in_memory_trace=True,
        runtime_mode=ScenarioRuntimeMode.LAB,
        llm_adapter=PrefixStubLLMAdapter(prefix="sfx-scaffold"),
    )
    try:
        binding = Binding(composition, channels.port)
        return await world.runner().run(SCOPE, world.order, binding)
    finally:
        composition.close()
