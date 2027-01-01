# © Artur Czarnecki. All rights reserved.

"""One small run through the shipped host composition; only the model and the agents are scripted."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from intergrax.applications._shared.application_decision_composition import GoalCriterionVerificationRecipe
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime, build_harness_host_runtime
from intergrax.applications.contracts.application_owned_tools import ApplicationOwnedToolDeclaration
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.graph_spec import (
    ApplicationGraphSpec,
    GraphEdge,
    GraphEdgeKind,
    GraphNode,
)
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    peek_active_execution_id,
    peek_active_execution_identity,
    peek_active_parent_execution_id,
)
from intergrax.contracts.execution_lineage import (
    ExecutionLineageAdmissionRecord,
    ExecutionLineageAttemptScope,
    ExecutionLineagePersistenceProvider,
)
from intergrax.contracts.execution_terminal import ExecutionTerminalPersistenceProvider
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.base.usage_log import LLMAdapterUsageLog
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.authority.goal_binding import AcceptedGoalSource
from intergrax.runtime.execution.lineage.document_store_persistence import (
    DocumentStoreExecutionLineagePersistence,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.artifacts.sqlite_artifact_store import SQLiteArtifactStore
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.task.task import Task, TaskContext, TaskResult
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskLongRunningOptions
from intergrax.tools.registry.runtime import ToolRegistry
from testing_support.builder import FakeLLMAdapter
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent

from echo.echo_agent import EchoAgent
from signoff_probe.signoff_probe_agent import SignoffProbeAgent

TENANT = "tenant-a"
ECHO = "echo"
PROBE = "signoff_probe"

# A scripted agent's own work; a returned output replaces the echo answer.
Act = Callable[[RuntimeExecutionContext], Awaitable[StepOutput | None]]


@dataclass(frozen=True)
class Visit:
    """What one agent saw while it ran."""

    agent_id: str
    execution_id: ExecutionId
    parent_execution_id: ExecutionId | None
    attempt_id: AttemptId
    message: str
    metadata: dict[str, object]


@dataclass
class Visits:
    entries: list[Visit] = field(default_factory=list)
    acts: dict[str, Act] = field(default_factory=dict)
    configs: dict[str, Callable[[RuntimeConfig], RuntimeConfig]] = field(default_factory=dict)

    allowed_tools: dict[str, list[str]] = field(default_factory=dict)

    def of(self, agent_id: str) -> Visit:
        [visit] = [item for item in self.entries if item.agent_id == agent_id]
        return visit


class _Recording(UaepPipelineStubAgent):
    def __init__(self, agent_id: str, capability: str, visits: Visits) -> None:
        super().__init__(agent_id=agent_id, capability=capability)
        self._visits = visits

    def get_contract(self) -> AgentContract:
        contract = super().get_contract()
        tools = self._visits.allowed_tools.get(self._agent_id)
        return contract if tools is None else contract.model_copy(update={"allowed_tools": tools})

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        context = super().build_context(request)
        configure = self._visits.configs.get(self._agent_id)
        return context if configure is None else replace(context, config=configure(context.config))

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        identity = peek_active_execution_identity()
        execution_id = peek_active_execution_id()
        assert identity is not None and execution_id is not None and isinstance(ctx.request, RuntimeRequest)
        self._visits.entries.append(
            Visit(
                agent_id=self._agent_id,
                execution_id=execution_id,
                parent_execution_id=peek_active_parent_execution_id(),
                attempt_id=identity[1],
                message=ctx.request.message or "",
                metadata=dict(ctx.request.metadata),
            )
        )
        act = self._visits.acts.get(self._agent_id)
        output = None if act is None else await act(ctx)
        return (
            await super().run_step(step, ctx) if output is None else output.model_copy(update={"step_id": step.step_id})
        )


class _Echo(_Recording, EchoAgent):
    pass


class _Probe(_Recording, SignoffProbeAgent):
    pass


def bindings(visits: Visits) -> list[AgentBinding]:
    return [
        AgentBinding.mount(
            EchoAgent,
            contract_id=ECHO,
            capabilities=["echo.basic"],
            factory=lambda ctx, binding: _Echo(ECHO, "echo.basic", visits),
        ),
        AgentBinding.mount(
            SignoffProbeAgent,
            contract_id=PROBE,
            capabilities=["signoff.probe"],
            factory=lambda ctx, binding: _Probe(PROBE, "signoff.probe", visits),
        ),
    ]


class PlannerAdapter(FakeLLMAdapter):
    """The model: answers the planner with fixed steps and any other call with plain text."""

    def __init__(self, steps: Sequence[dict[str, object]] = ()) -> None:
        super().__init__()
        self._plan = json.dumps({"steps": list(steps)})

    def supports_structured_output(self) -> bool:
        return True

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        usage = self.usage
        assert isinstance(usage, LLMAdapterUsageLog)
        call = usage.begin_call(run_id=run_id)
        try:
            return build_adapter_response(content=self._plan)
        finally:
            usage.end_call(call, input_tokens=10, output_tokens=10, success=True)


@dataclass
class Host:
    runtime: HarnessHostRuntime
    documents: InMemoryDocumentStore
    visits: Visits

    def admissions(self, result: TaskResult) -> list[ExecutionLineageAdmissionRecord]:
        scope = ExecutionLineageAttemptScope(
            tenant_id=TENANT,
            task_id=result.task_id,
            run_id=result.run_id,
            attempt_id=self.visits.entries[0].attempt_id,
        )
        persistence = DocumentStoreExecutionLineagePersistence(self.documents)
        return list(persistence.list_admissions_for_attempt(scope, limit=20).admissions)


def host(
    tmp_path: Path,
    *,
    visits: Visits | None = None,
    delegates: bool = False,
    adapter: FakeLLMAdapter | None = None,
    max_llm_calls: int | None = None,
    goal_source: AcceptedGoalSource | None = None,
    recipes: tuple[GoalCriterionVerificationRecipe, ...] = (),
    artifact_store: SQLiteArtifactStore | None = None,
    tool_registry: ToolRegistry | None = None,
) -> Host:
    """``delegates``: the roster graph ``echo`` delegating to ``signoff_probe``; else the model plans."""
    seen = visits or Visits()
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="iis_hosted")
    update: dict[str, object] = {
        "reliability_profile": environment.reliability_profile.model_copy(
            update={
                "execution_lineage_persistence_provider": ExecutionLineagePersistenceProvider.DOCUMENT_STORE,
                "execution_terminal_persistence_provider": ExecutionTerminalPersistenceProvider.DOCUMENT_STORE,
            }
        )
    }
    if delegates:
        update["graph_spec"] = ApplicationGraphSpec(
            nodes=[GraphNode(agent_id=ECHO), GraphNode(agent_id=PROBE)],
            edges=[GraphEdge(source_agent_id=ECHO, target_agent_id=PROBE, kind=GraphEdgeKind.DELEGATES_TO)],
        )
    else:
        update["orchestration_profile"] = environment.orchestration_profile.model_copy(
            update={"planner_kind": "engine", "max_run_retries": 0}
        )
    if tool_registry is not None:
        declared = [item.contract.tool_id for item in tool_registry.list()]
        update["tool_profile"] = environment.tool_profile.model_copy(
            update={"enabled": [*environment.tool_profile.enabled, *declared]}
        )
    if max_llm_calls is not None:
        update["cost_profile"] = environment.cost_profile.model_copy(update={"max_llm_calls": max_llm_calls})
    documents = InMemoryDocumentStore()
    runtime = build_harness_host_runtime(
        ApplicationManifest.lab(
            app_id="iis_hosted",
            name="IIS Hosted",
            route_prefix="/v1/iis_hosted",
            env_prefix="IIS_HOSTED_",
            agents=bindings(seen),
            application_owned_tools=[
                ApplicationOwnedToolDeclaration(tool_id=item.contract.tool_id)
                for item in (() if tool_registry is None else tool_registry.list())
            ],
        ),
        environment.model_copy(update=update),
        tenant_id=TENANT,
        use_in_memory_trace=True,
        document_store=documents,
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "checkpoints.db"),
        runtime_events_db_path=tmp_path / "events.db",
        llm_adapter=adapter,
        accepted_goal_source=goal_source,
        goal_criterion_recipes=recipes,
        artifact_store=artifact_store,
        application_tool_registry=tool_registry,
    )
    return Host(runtime=runtime, documents=documents, visits=seen)


def delegated_task(message: str = "summarise the ledger") -> Task:
    """A run that records its plan, so a delegated node is assembled as a delegate."""
    return Task(
        tenant_id=TENANT,
        user_id="user-1",
        message=message,
        context=TaskContext(capability="iis_hosted.pipeline"),
        metadata={"workspace_id": "ws"},
        options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True, notify_channel="log")),
    )
