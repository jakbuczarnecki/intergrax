# © Artur Czarnecki. All rights reserved.

"""NPSC-1: HarnessHostRuntime public execution surface closure gate."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from intergrax.agent_distribution.roster import EffectiveRosterEntry
from intergrax.applications._shared.harness_host_runtime import (
    HarnessHostRuntime,
    build_harness_host_runtime,
)
from intergrax.applications._shared.harness_registry_authority import RegistryAssemblyMode
from intergrax.applications._shared.package_wiring import (
    PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT,
    package_gate_memory_admission_evidence,
)
from intergrax.applications._shared.production_platform_persistence import (
    build_reference_production_platform_persistence,
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications._shared.registry_projection import (
    MaterializedRegistryProjection,
    RegistryProjectionInputBundle,
    build_registry_projection,
)
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.contracts.execution_identity import (
    mint_run_id,
    mint_task_id,
    require_active_execution_id,
    validate_execution_id,
)
from intergrax.memory.contracts.provider_admission_evidence import MemoryProviderAdmissionEvidenceContext
from intergrax.runtime.execution.facade import Execution as ExecutionFacade
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.execution.request import ExecutionCapability
from intergrax.runtime.execution.strategy import ExecutionStrategy, StrategyResolver
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.execution.task_adapter import TaskExecutionInput
from intergrax.runtime.governance.decision_requirement_policy import PermissiveDecisionRequirementPolicy
from intergrax.runtime.observability.exporters.otlp import otlp_transport
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from testing_support.builder import FakeLLMAdapter
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)
from tests.qualification.ebh_5.test_ebh_5_behavioral_proofs import _Ebh5RecordingOtlpTransport
from tests.unit.applications.task_control_product_host_test_support import (
    durable_execution_continuation_state_store_for_tests,
    in_memory_collaborative_work_repositories_for_tests,
)
from tests.unit.applications.test_registry_projection_ap10 import (
    _ARTIFACT,
    _ENV,
    _ROSTER_A,
    ECHO_BUILDERS,
    _entry,
    _manifest,
    _resolver_from_roster,
    _revision,
    _roster,
)

from research_application.host.settings import ResearchBackendSettings
from research_application.host.wiring import build_research_environment_profile
from research_application.manifest import RESEARCH_APPLICATION_MANIFEST
from research_application.tests.research_ac3_projection import build_research_test_registry_projection

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.fixture(autouse=True)
def _relax_harness_environment_assertions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Guarded sandbox composition requires an explicit root (FC-2).
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    # Operator-required settings of the Research product host, with explicit test values.
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_QDRANT_TENANT_ID", "research-test-tenant")
    monkeypatch.setenv("RESEARCH_OBSERVABILITY_OTLP_ENDPOINT", PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT)
    # No collector runs here: record exports instead of sending them.
    recording = _Ebh5RecordingOtlpTransport()
    monkeypatch.setattr(otlp_transport, "OtlpTransport", lambda _config: recording)
    monkeypatch.setenv(
        "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET",
        "unit-test-diagnostic-problem-list-cursor-secret",
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.package_wiring.assert_manifest_package_closure",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.environment_wiring.assert_application_owned_tool_conformance",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.diagnostic_assembly_resolver.assert_diagnostic_assembly_valid",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.harness_host_runtime.assert_observability_assembly_valid",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.environment_wiring.validate_capability_dependencies_for_environment",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "intergrax.runtime.nexus.nexus_loop.validate_durable_attempt_lifecycle_for_composition",
        lambda **_kwargs: None,
    )


def _platform_persistence_kwargs() -> dict[str, object]:
    platform = build_reference_production_platform_persistence()
    return {
        # Product defaults select PostgreSQL collaborative work; no server is part of these proofs.
        "collaborative_work_repositories": in_memory_collaborative_work_repositories_for_tests(),
        # Production orchestration requires an explicit decision policy.
        "orchestration_decision_requirement_policy": PermissiveDecisionRequirementPolicy(),
        # Strict evaluation assembly requires a tenant-scoped online registry (G-09).
        "tenant_id": "tenant-1",
        # Production mode needs a durable human decision store or this acknowledgement; none is exercised.
        "disable_human_decision_persistence": True,
        "execution_continuation_state_store": durable_execution_continuation_state_store_for_tests(),
        "key_value_cache": platform.kv_store,
        # STRICT requires explicit persistence paths; the scratch directory stays outside the repository.
        "runtime_events_db_path": Path(tempfile.mkdtemp(prefix="npsc1-")) / "events.db",
        "document_store": platform.document_store,
    }


def _strict_environment():
    from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile

    return ApplicationEnvironmentProfile.product_defaults(profile_id=_ENV)


def _with_strict_prerequisites(environment):
    """Explicit inputs strict wiring refuses to default: OTLP endpoint (nothing is contacted)
    and tool dependency concurrency admission."""
    return environment.model_copy(
        update={
            "observability_profile": environment.observability_profile.model_copy(
                update={"otlp_export_endpoint": PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT},
            ),
            "reliability_profile": environment.reliability_profile.model_copy(
                update={
                    "dependency_concurrency_admission": tool_dependency_concurrency_admission_configuration(
                        "npsc1-harness-tool",
                    ),
                },
            ),
        },
    )


def _build_projection(
    *,
    roster_entries: tuple[EffectiveRosterEntry, ...],
) -> MaterializedRegistryProjection:
    roster = _roster(roster_entries)
    manifest = _manifest()
    revision = _revision(
        "rev-npsc1",
        roster_revision_id=roster.effective_roster_revision_id or _ROSTER_A,
    )
    bundle = RegistryProjectionInputBundle(
        runtime_revision=revision,
        effective_roster=roster,
        manifest=manifest,
        build_context=ApplicationBuildContext.for_manifest(manifest),
        factory_resolver=_resolver_from_roster(roster),
        builders=ECHO_BUILDERS,
        materialization_artifact_digest=_ARTIFACT,
    )
    return build_registry_projection(bundle)


def _build_echo_runtime() -> HarnessHostRuntime:
    manifest = _manifest()
    environment = _with_strict_prerequisites(
        resolve_reference_production_strict_host_environment(_strict_environment()),
    )
    projection = _build_projection(roster_entries=(_entry("search"),))
    return build_harness_host_runtime(
        manifest,
        environment,
        registry_projection=projection,
        registry_assembly_mode=RegistryAssemblyMode.REVISION_BOUND,
        **_platform_persistence_kwargs(),
    )


@pytest.fixture
def research_memory_admission_evidence() -> MemoryProviderAdmissionEvidenceContext:
    # Sync fixture: the evidence builder runs its own event loop.
    return package_gate_memory_admission_evidence()


def _build_research_runtime(
    memory_admission_evidence: MemoryProviderAdmissionEvidenceContext,
) -> HarnessHostRuntime:
    settings = ResearchBackendSettings.from_env()
    env = _with_strict_prerequisites(
        resolve_reference_production_strict_host_environment(
            build_research_environment_profile(settings),
        ),
    )
    projection = build_research_test_registry_projection(settings)
    with patch(
        "intergrax.applications._shared.host_orchestration_backend_spec_builder.resolve_environment_llm_adapter",
        return_value=FakeLLMAdapter(),
    ):
        return build_harness_host_runtime(
            RESEARCH_APPLICATION_MANIFEST.model_copy(update={"environment": env}),
            env,
            settings=settings,
            registry_projection=projection,
            # Strict memory composition admits providers only with qualification evidence.
            memory_admission_evidence=memory_admission_evidence,
            **_platform_persistence_kwargs(),
        )


def test_harness_host_runtime_exposes_canonical_execution_surface() -> None:
    runtime = _build_echo_runtime()
    assert isinstance(runtime.execution, HostTaskExecution)


def test_agent_registry_read_available_without_task_execution() -> None:
    runtime = _build_echo_runtime()
    assert isinstance(runtime.registry, AgentRegistryRead)
    assert runtime.registry.list_agent_ids() == ["search"]
    assert runtime.registry.has("search")


@pytest.mark.asyncio
async def test_agentic_execution_does_not_require_caller_nexus() -> None:
    runtime = _build_echo_runtime()
    task = Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="agentic proof",
        context=TaskContext(capability="echo.basic"),
        agent_id="search",
    )
    # The plugin bootstrap target is the materialized orchestration backend itself.
    nexus_loop = runtime._internal_composition.plugin_bootstrap_target  # noqa: SLF001

    with patch.object(nexus_loop, "handle_task", new_callable=AsyncMock) as handle_task_mock:
        with patch(
            "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute",
            new_callable=AsyncMock,
            return_value=TaskResult(
                task_id=task.task_id,
                run_id=mint_run_id(),
                state=TaskState.COMPLETED,
                answer="ok",
                authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            ),
        ):
            await runtime.execution.execute(task)

    handle_task_mock.assert_not_called()


@pytest.mark.asyncio
async def test_orchestration_execution_reaches_internal_nexus_backend(
    research_memory_admission_evidence: MemoryProviderAdmissionEvidenceContext,
) -> None:
    runtime = _build_research_runtime(research_memory_admission_evidence)
    task = Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="orchestration proof",
        context=TaskContext(capability="research.pipeline"),
    )
    # The plugin bootstrap target is the materialized orchestration backend itself.
    nexus_loop = runtime._internal_composition.plugin_bootstrap_target  # noqa: SLF001

    with patch.object(
        nexus_loop,
        "handle_task",
        new_callable=AsyncMock,
        return_value=TaskResult(
            task_id=task.task_id,
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="pipeline",
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        ),
    ) as handle_task_mock:
        await runtime.execution.execute(task)

    handle_task_mock.assert_called_once()


@pytest.mark.asyncio
async def test_public_execution_path_has_single_root_lifecycle() -> None:
    runtime = _build_echo_runtime()
    task = Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="identity proof",
        context=TaskContext(capability="echo.basic"),
        agent_id="search",
    )
    facade_calls = 0
    router_calls = 0
    original_execute = ExecutionFacade.execute

    async def _count_facade_execute(self, request, **kwargs):
        nonlocal facade_calls
        facade_calls += 1
        return await original_execute(self, request, **kwargs)

    async def _count_router_execute(
        self: StrategyExecutionRouter[TaskExecutionInput, TaskResult, TaskResult],
        request,
    ) -> TaskResult:
        nonlocal router_calls
        router_calls += 1
        execution_id = require_active_execution_id()
        validate_execution_id(execution_id)
        return TaskResult(
            task_id=task.task_id,
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="one",
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )

    with patch.object(ExecutionFacade, "execute", _count_facade_execute):
        with patch.object(StrategyExecutionRouter, "execute", _count_router_execute):
            await runtime.execution.execute(task)

    assert facade_calls == 1
    assert router_calls == 1


def test_research_orchestration_capability_resolves_without_caller_nexus() -> None:
    settings = ResearchBackendSettings.from_env()
    env = build_research_environment_profile(settings)
    task = Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="strategy proof",
        context=TaskContext(capability="research.pipeline"),
    )
    from intergrax.runtime.execution.host_task import resolve_task_execution_capabilities
    from intergrax.runtime.execution.task_adapter import execution_request_from_task
    from intergrax.runtime.nexus.orchestration_capabilities import orchestration_capabilities_from_triggers

    graph_spec = env.graph_spec
    orchestration_triggers = orchestration_capabilities_from_triggers(
        graph_spec.trigger_capabilities if graph_spec is not None else None,
    )
    pipeline_suffix = graph_spec.pipeline_capability_suffix if graph_spec is not None else ".pipeline"
    capabilities = resolve_task_execution_capabilities(
        task,
        orchestration_triggers=orchestration_triggers,
        pipeline_capability_suffix=pipeline_suffix,
    )
    request = execution_request_from_task(
        task,
        capabilities=capabilities,
        output_type=TaskResult,
    )
    assert StrategyResolver().resolve(request) is ExecutionStrategy.ORCHESTRATION
    assert capabilities == frozenset({ExecutionCapability.ORCHESTRATION})
