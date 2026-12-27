"""FC-1 Parts B and C1: STRICT harness and worker composition state their persistence posture.

NT-FC1-19..22, 24 and 26 of T-IGX-043-A (EQOA-A4-037, A4-024, A4-015b): a profile that disables task
memory is not re-enabled by the environment, a STRICT harness or worker without a durable human
decision store or the typed acknowledgement is refused, reject and escalate verdicts reach a durable
decision record through materialization, and Tier-2 agents take the runtime posture from the host.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.agents.authoring.acp_stub_reflex import build_agent_runtime_context
from intergrax.applications._shared.application_composition_context import (
    composition_for_factory_context,
)
from intergrax.applications._shared.harness_host_runtime import (
    HarnessHostRuntime,
    build_harness_host_runtime,
)
from intergrax.applications._shared.production_platform_persistence import (
    build_reference_production_platform_persistence,
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications._shared.roster_agent_contract_authority import (
    materialize_manifest_contract_authority_lab_compat,
)
from intergrax.applications._shared.task_memory_wiring import wire_task_memory_from_profile
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile, SandboxProfile
from intergrax.collaborative_work.in_memory_repository import (
    InMemoryAuthorityDelegationRepository,
    InMemoryCollaborativeOperationPolicyProfileRepository,
    InMemoryCollaborativePolicyRepository,
    InMemoryPrincipalAuthorityRepository,
    InMemoryWorkspaceMembershipRepository,
)
from intergrax.collaborative_work.persistence import CollaborativeWorkRepositories
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.contracts.runtime_policy_bundle import (
    ImmutableRuntimePolicyBundle,
    PolicyBundleRule,
    build_immutable_runtime_policy_bundle,
)
from intergrax.integrations.contracts.external_work import ExternalWorkIntegration
from intergrax.integrations.providers.message_bus.celery.bundle import create_nexus_celery_worker_app
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_TASK_CHECKPOINTS_DB,
    ENV_TASK_MEMORY_DB,
)
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.certified_internal_harness_governance_identity import (
    bind_certified_internal_harness_workspace,
)
from intergrax.runtime.execution.continuation.persistence import (
    ExecutionContinuationDurableBacking,
    backing_execution_continuation_state_store,
    execution_continuation_state_store_from_durable_export,
    export_durable_continuation_state,
)
from intergrax.runtime.execution.environment_orchestration_materialization import (
    materialize_host_orchestration_backend,
)
from intergrax.runtime.execution.host_orchestration_loop_init_spec import HostOrchestrationLoopInitSpec
from intergrax.runtime.execution.host_runtime_config import RuntimeConfig
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.execution.in_memory_decision_finalization_persistence import (
    InMemoryDecisionFinalizationPersistence,
)
from intergrax.runtime.execution.worker_host_task_execution_composition import (
    build_worker_host_task_execution_from_registry,
)
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.persistence_contract import (
    HumanDecisionPersistence,
    InMemoryHumanDecisionPersistence,
)
from intergrax.runtime.human.persistence_errors import HumanDecisionPersistenceNotConfiguredError
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.nexus_loop import ProductionContextCompositionError
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.resilience.dependency_attempt_boundary_composition import (
    ToolDependencyAttemptBoundaryMaterializationError,
)
from intergrax.runtime.task import nexus_worker_execution, worker_bootstrap
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.task_contract import (
    TaskExecutionOptions,
    TaskHumanInput,
    TaskLongRunningOptions,
)
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)
from testing_support.nexus_hitl_test_agent import (
    NexusBasicHitlTestAgent,
    prepare_nexus_hitl_resume_task,
)
from testing_support.nexus_host_task_execution import (
    CERTIFIED_INTERNAL_TEST_WORKSPACE_ID,
    build_reference_allowing_root_execution_authority_admission,
)
from testing_support.nexus_lab_task_execution import run_lab_nexus_task

from external_contractor_adapter.external_contractor_adapter_agent import ExternalContractorAdapterAgent
from external_contractor_adapter.strict_host_dependency_injection import (
    StrictExternalWorkHostAgentInjectionError,
    validate_strict_external_work_host_runtime_authority,
)
from governed_contractor_application.host.environment_profile import (
    build_governed_contractor_environment_profile,
)
from governed_contractor_application.host.orchestration_decision_requirement_policy import (
    default_governed_contractor_harness_orchestration_decision_requirement_policy,
)
from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.host.strict_external_work_authoritative_factory_injection import (
    StrictExternalWorkHostAgentInjection,
    _build_strict_host_runtime_materialization,
)
from governed_contractor_application.manifest import build_governed_contractor_manifest
from governed_contractor_application.tests.governed_contractor_ac3_projection import (
    build_governed_contractor_test_registry_projection,
)
from organization_worker.organization_worker_agent import OrganizationWorkerAgent

pytestmark = pytest.mark.unit


class _InMemoryCollaborativeWorkStoreOwner:
    def close(self) -> None:
        return None


def _strict_harness(
    tmp_path: Path,
    *,
    human_decision_store: HumanDecisionPersistence | None = None,
    disable_human_decision_persistence: bool = False,
    enabled_bundles: tuple[str, ...] = (),
) -> HarnessHostRuntime:
    """Real STRICT governed-contractor ``build_harness_host_runtime`` with legal prerequisites."""
    settings = GovernedContractorBackendSettings.from_env()
    manifest = build_governed_contractor_manifest()
    base_env = manifest.environment or build_governed_contractor_environment_profile(settings)
    env = resolve_reference_production_strict_host_environment(base_env)
    env = env.model_copy(
        update={
            "observability_profile": env.observability_profile.model_copy(
                update={"bounded_event_delivery_enabled": False},
            ),
        },
    )
    sandbox_root = tmp_path / "sandbox"
    if env.sandbox is None:
        env = env.model_copy(update={"sandbox": SandboxProfile(root=sandbox_root)})
    else:
        env = env.model_copy(
            update={"sandbox": env.sandbox.model_copy(update={"root": sandbox_root})},
        )
    if env.reliability_profile.dependency_concurrency_admission is None:
        env = env.model_copy(
            update={
                "reliability_profile": env.reliability_profile.model_copy(
                    update={
                        "dependency_concurrency_admission": tool_dependency_concurrency_admission_configuration(
                            "fc1-harness-tool",
                        ),
                    },
                ),
            },
        )
    if enabled_bundles:
        merged = [*env.tool_profile.enabled_bundles, *enabled_bundles]
        env = env.model_copy(
            update={"tool_profile": env.tool_profile.model_copy(update={"enabled_bundles": merged})},
        )
    manifest_for_runtime = manifest.model_copy(update={"environment": env})
    platform = build_reference_production_platform_persistence(db_path=tmp_path / "fc1-kv.db")
    backing = ExecutionContinuationDurableBacking()
    backing_execution_continuation_state_store(backing)
    continuation_store = execution_continuation_state_store_from_durable_export(
        export_durable_continuation_state(backing),
    )
    return build_harness_host_runtime(
        manifest_for_runtime,
        env,
        settings=settings,
        tenant_id=manifest.app_id,
        registry_projection=build_governed_contractor_test_registry_projection(),
        runtime_events_db_path=tmp_path / "events.db",
        key_value_cache=platform.kv_store,
        document_store=platform.document_store,
        execution_continuation_state_store=continuation_store,
        collaborative_work_repositories=CollaborativeWorkRepositories(
            membership=InMemoryWorkspaceMembershipRepository(),
            delegation=InMemoryAuthorityDelegationRepository(),
            principal_authority=InMemoryPrincipalAuthorityRepository(),
            policy=InMemoryCollaborativePolicyRepository(),
            operation_profile=InMemoryCollaborativeOperationPolicyProfileRepository(),
            store=_InMemoryCollaborativeWorkStoreOwner(),
        ),
        orchestration_decision_requirement_policy=(
            default_governed_contractor_harness_orchestration_decision_requirement_policy()
        ),
        agent_contract_authority=materialize_manifest_contract_authority_lab_compat(manifest_for_runtime),
        human_decision_store=human_decision_store,
        disable_human_decision_persistence=disable_human_decision_persistence,
    )


def test_profile_disabling_task_memory_is_not_reenabled_by_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NT-FC1-19 (V4 / CK-08)."""
    ambient = tmp_path / "ambient_task_memory.db"
    monkeypatch.setenv(ENV_TASK_MEMORY_DB, str(ambient))
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="fc1.nt19")
    env.execution_mode = ExecutionMode.STRICT
    memory = env.memory_profile
    memory.enable_task_memory = False
    memory.enable_user_memory = False
    memory.enable_org_memory = False
    memory.enable_long_term_memory = False
    wiring = wire_task_memory_from_profile(env)
    assert wiring.store is None
    assert wiring.db_path is None
    assert not ambient.exists()


def test_strict_harness_runtime_refuses_missing_human_store_without_ack(tmp_path: Path) -> None:
    """NT-FC1-20: refused before the loop is returned."""
    threads_before = set(threading.enumerate())
    with pytest.raises(HumanDecisionPersistenceNotConfiguredError):
        _strict_harness(tmp_path)
    # A refused build returns no runtime to close, so it must not leave the admission thread behind.
    assert not [t for t in set(threading.enumerate()) - threads_before if t.name == "dependency-admission-boundary"]


def test_strict_harness_runtime_accepts_the_typed_acknowledgement(tmp_path: Path) -> None:
    """Control for NT-FC1-20: the acknowledgement path composes."""
    runtime = _strict_harness(tmp_path, disable_human_decision_persistence=True)
    try:
        assert runtime.environment.execution_mode is ExecutionMode.STRICT
    finally:
        runtime.close()


def test_strict_worker_composition_refuses_missing_persistence() -> None:
    """NT-FC1-21."""
    with pytest.raises(HumanDecisionPersistenceNotConfiguredError):
        build_worker_host_task_execution_from_registry(
            AgentRegistry(),
            production_mode=True,
            disable_task_memory_persistence=True,
            disable_runtime_event_persistence=True,
            admit_root_governance_identity=bind_certified_internal_harness_workspace(
                CERTIFIED_INTERNAL_TEST_WORKSPACE_ID
            ),
            root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
        )


def _strict_worker_with_context_manager(context_manager: ContextManager | None) -> None:
    backing = ExecutionContinuationDurableBacking()
    backing_execution_continuation_state_store(backing)
    build_worker_host_task_execution_from_registry(
        AgentRegistry(),
        production_mode=True,
        context_manager=context_manager,
        execution_continuation_state_store=execution_continuation_state_store_from_durable_export(
            export_durable_continuation_state(backing),
        ),
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        admit_root_governance_identity=bind_certified_internal_harness_workspace(CERTIFIED_INTERNAL_TEST_WORKSPACE_ID),
        root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
    )


def test_strict_worker_composes_with_injected_context_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_TASK_CHECKPOINTS_DB, str(tmp_path / "tasks.db"))
    _strict_worker_with_context_manager(ContextManager(context_engine=MagicMock(), llm_adapter=MagicMock()))


def test_strict_worker_refuses_missing_context_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_TASK_CHECKPOINTS_DB, str(tmp_path / "tasks.db"))
    with pytest.raises(ProductionContextCompositionError):
        _strict_worker_with_context_manager(None)


def _record_worker_composition(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    # A real execution over placeholder dependencies, so the real host tenant binding runs.
    execution = HostTaskExecution(**{field.name: object() for field in fields(HostTaskExecution)})
    recorder = MagicMock(return_value=execution)
    monkeypatch.setattr(nexus_worker_execution, "build_worker_host_task_execution_from_registry", recorder)
    return recorder


@pytest.mark.parametrize(
    "compose",
    [nexus_worker_execution.NexusWorkerRuntime.from_registry, worker_bootstrap.build_nexus_task_execution_registry],
    ids=["from_registry", "registry_builder"],
)
def test_worker_composition_forwards_context_manager_and_finalization_store(
    monkeypatch: pytest.MonkeyPatch,
    compose: Callable[..., object],
) -> None:
    recorder = _record_worker_composition(monkeypatch)
    context_manager = MagicMock(spec=ContextManager)
    store = InMemoryDecisionFinalizationPersistence()
    compose(
        AgentRegistry(),
        production_mode=False,
        context_manager=context_manager,
        host_tenant_id="t1",
        decision_finalization_persistence=store,
        admit_root_governance_identity=bind_certified_internal_harness_workspace(CERTIFIED_INTERNAL_TEST_WORKSPACE_ID),
        root_authority_admission=build_reference_allowing_root_execution_authority_admission(),
    )
    assert recorder.call_args.kwargs["context_manager"] is context_manager
    assert recorder.call_args.kwargs["decision_finalization_persistence"] is store


def test_celery_worker_app_forwards_context_manager_and_finalization_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The registry builder raises after recording, so no Celery app or broker is needed.
    recorder = MagicMock(side_effect=LookupError("recorded"))
    monkeypatch.setattr(worker_bootstrap, "build_nexus_task_execution_registry", recorder)
    monkeypatch.setattr(worker_bootstrap, "wire_background_execution_admission_dependencies", MagicMock())
    context_manager = MagicMock(spec=ContextManager)
    store = InMemoryDecisionFinalizationPersistence()
    with pytest.raises(LookupError, match="recorded"):
        create_nexus_celery_worker_app(
            app_name="fc1",
            broker_url="memory://",
            backend_url=None,
            agent_registry=AgentRegistry(),
            causal_evidence_persistence=MagicMock(),
            production_mode=True,
            context_manager=context_manager,
            decision_finalization_persistence=store,
        )
    assert recorder.call_args.kwargs["context_manager"] is context_manager
    assert recorder.call_args.kwargs["decision_finalization_persistence"] is store


def test_acknowledgement_is_refused_when_hitl_tools_are_wired(tmp_path: Path) -> None:
    """NT-FC1-26 (case 1): the acknowledgement and wired HITL tools are mutually exclusive."""
    with pytest.raises(ValueError, match="HITL tool bundle"):
        _strict_harness(
            tmp_path,
            disable_human_decision_persistence=True,
            enabled_bundles=("hitl",),
        )


def test_injected_human_decision_store_reaches_tool_wiring_context(tmp_path: Path) -> None:
    """NT-FC1-26 (case 2): harness store is the same object on ToolWiringContext."""
    from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store

    store = create_sqlite_human_decision_store(db_path=tmp_path / "human_decisions.db")
    runtime = _strict_harness(tmp_path, human_decision_store=store)
    try:
        ctx_store = runtime.env_wiring.tool_wiring.wiring_context.human_decision_store
        assert ctx_store is store
    finally:
        runtime.close()


def _policy_bundle() -> ImmutableRuntimePolicyBundle:
    return build_immutable_runtime_policy_bundle(
        bundle_id="fc1-tier2-posture",
        version="1.0.0",
        rules=(PolicyBundleRule(rule_id="allow", effect="allow"),),
        issued_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _strict_contractor_with_host_binding() -> ExternalContractorAdapterAgent:
    """STRICT contractor bound the way the governed-contractor host binds it (T-IGX-097-B)."""
    settings = GovernedContractorBackendSettings.from_env()
    manifest = build_governed_contractor_manifest()
    env = resolve_reference_production_strict_host_environment(
        manifest.environment or build_governed_contractor_environment_profile(settings),
    )
    env = env.model_copy(
        update={
            "reliability_profile": env.reliability_profile.model_copy(
                update={
                    "dependency_concurrency_admission": tool_dependency_concurrency_admission_configuration(
                        "fc1-tier2-tool",
                    ),
                },
            ),
        },
    )
    build_context = ApplicationBuildContext(manifest=manifest, settings=settings, environment=env)
    materialization = _build_strict_host_runtime_materialization(
        build_context,
        injection=StrictExternalWorkHostAgentInjection(
            external_work=MagicMock(spec=ExternalWorkIntegration),
            authorization_boundary=MagicMock(spec=MeaningfulSideEffectAuthorizationBoundary),
            sanctioned_operation_port=MagicMock(),
            immutable_policy_bundle=_policy_bundle(),
        ),
        composition=composition_for_factory_context(
            build_context,
            agent_registry=build_governed_contractor_test_registry_projection().agent_registry,
        ),
    )
    agent = ExternalContractorAdapterAgent(require_sanctioned_external_work_mutations=True)
    return agent.inject_strict_external_work_host_runtime_materialization(materialization)


def test_tier2_build_context_takes_posture_from_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """NT-FC1-24 (Part C1): the three Tier-2 sites report production_mode from the composing host.

    ``RuntimeContext.build`` is replaced by a recorder: the production runtime context needs much more
    host machinery (dependency admission, agent runtime governance) than a Tier-2 stub can supply, which
    is recorded as a residual in the ticket; this test pins only which posture each site hands over.
    """
    captured: list[RuntimeConfig] = []

    def _record(cls: object, *, config: RuntimeConfig, **_: object) -> object:
        captured.append(config)
        return object()

    monkeypatch.setattr(RuntimeContext, "build", classmethod(_record))
    request = RuntimeRequest(
        agent_id="a",
        user_id="u",
        session_id="s",
        message="m",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        tenant_id="t1",
    )
    _strict_contractor_with_host_binding().build_context(request)
    ExternalContractorAdapterAgent().build_context(request)
    OrganizationWorkerAgent(production_mode=True).build_context(request)
    OrganizationWorkerAgent().build_context(request)
    build_agent_runtime_context(request, MagicMock(), production_mode=True)
    build_agent_runtime_context(request, MagicMock())
    assert [config.production_mode for config in captured] == [True, False, True, False, True, False]


def test_strict_tier2_context_without_host_admission_configuration_fails_closed() -> None:
    """A STRICT contractor needs the host binding, and the binding needs dependency admission."""
    request = RuntimeRequest(
        agent_id="a",
        user_id="u",
        session_id="s",
        message="m",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        tenant_id="t1",
    )
    strict_contractor = ExternalContractorAdapterAgent(require_sanctioned_external_work_mutations=True)
    with pytest.raises(StrictExternalWorkHostAgentInjectionError, match="runtime materialization binding"):
        strict_contractor.build_context(request)
    with pytest.raises(StrictExternalWorkHostAgentInjectionError, match="dependency_concurrency_admission"):
        validate_strict_external_work_host_runtime_authority(
            dependency_concurrency_admission=None,
            immutable_policy_bundle=_policy_bundle(),
        )
    with pytest.raises(ToolDependencyAttemptBoundaryMaterializationError):
        OrganizationWorkerAgent(production_mode=True).build_context(request)


class _RecordingHumanDecisionStore(InMemoryHumanDecisionPersistence):
    """Recording store port: keeps every persisted decision in order."""


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [HumanResponseVerdict.REJECT, HumanResponseVerdict.ESCALATE])
async def test_reject_and_escalate_verdicts_are_recorded_through_materialization(
    tmp_path: Path,
    verdict: HumanResponseVerdict,
) -> None:
    """NT-FC1-22 (V5 / NT-05): the verdict scenarios of test_nexus_loop_governance, run through the spec."""
    registry = AgentRegistry()
    registry.register(NexusBasicHitlTestAgent())
    store = _RecordingHumanDecisionStore()
    checkpoint_store = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db")
    spec = HostOrchestrationLoopInitSpec(
        production_mode=False,
        human_decision_store=store,
        checkpoint_store=checkpoint_store,
    )
    loop = materialize_host_orchestration_backend(registry, spec)._backend  # noqa: SLF001
    task_id = mint_task_id()
    run_id = mint_run_id()
    paused = await run_lab_nexus_task(
        loop,
        Task(
            tenant_id="t1",
            user_id="u1",
            message="sensitive action",
            context=TaskContext(capability="hitl.basic"),
            task_id=task_id,
            options=TaskExecutionOptions(
                long_running=TaskLongRunningOptions(enabled=True, notify_channel="log"),
            ),
        ),
        run_id=run_id,
    )
    assert paused.state == TaskState.WAITING_FOR_HUMAN
    checkpoint = checkpoint_store.get_latest(task_id, "t1")
    assert checkpoint is not None and checkpoint.runtime is not None
    resume_token = paused.summary.resume_token
    assert resume_token
    word = verdict.value
    resumed = Task(
        tenant_id="t1",
        user_id="u1",
        message="sensitive action",
        context=TaskContext(capability="hitl.basic"),
        task_id=task_id,
        options=TaskExecutionOptions(
            long_running=TaskLongRunningOptions(
                enabled=True,
                resume_token=resume_token,
                notify_channel="log",
            ),
            human=TaskHumanInput(response_text=word, verdict=verdict),
        ),
        metadata={"human_response": word, "resume_token": resume_token},
    )
    prepare_nexus_hitl_resume_task(
        resumed,
        loaded=checkpoint,
        run_id=run_id,
        human_rejected=verdict is HumanResponseVerdict.REJECT,
    )
    await run_lab_nexus_task(
        loop,
        resumed,
        run_id=run_id,
        attempt_id=checkpoint.runtime.attempt_id,
        resume_checkpoint=checkpoint,
    )
    records = store.list_for_task(task_id, "t1")
    assert [r.verdict for r in records] == [verdict]
