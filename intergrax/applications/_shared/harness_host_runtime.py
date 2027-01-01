# © Artur Czarnecki. All rights reserved.

"""Shared Tier-3 host runtime assembly (Phase DX-1.1)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from intergrax.applications._shared.autonomous_work_goal_wiring import _AutonomousWorkGoals
    from intergrax.applications._shared.autonomous_work_host_composition import HostAutonomousWorkSettings
    from intergrax.autonomous_work.persistence import AutonomousWorkRepositories
    from intergrax.contracts.execution_continuation_state_store import (
        ExecutionContinuationStateStore,
    )
    from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
    from intergrax.harness.application_host import ApplicationHost
    from intergrax.runtime.execution.task_adapter import TaskExecutionInput

from intergrax.agents.persistence.checkpoint_store import AgentCheckpointStore
from intergrax.agents.persistence.compensation_queue_store import CompensationQueueStore
from intergrax.applications._shared.acp_checkpoint_host_wiring import (
    resolve_host_agent_checkpoint_store,
    resolve_host_compensation_queue_store,
)
from intergrax.applications._shared.application_composition_context import (
    ApplicationCompositionContext,
)
from intergrax.applications._shared.application_decision_composition import (
    GoalCriterionVerificationRecipe,
    compose_goal_criterion_verifiers,
)
from intergrax.applications._shared.application_host_wiring import (
    apply_application_environment_state_wiring,
    apply_application_host_wiring,
    apply_hook_runtime_guard_wiring,
)
from intergrax.applications._shared.cost_assembly_resolver import (
    assert_cost_assembly_valid,
)
from intergrax.applications._shared.cost_wiring import (
    ApplicationCostWiring,
    wire_application_cost,
)
from intergrax.applications._shared.decision_wiring import (
    ApplicationCouncil,
    ApplicationDecisionWiring,
    application_decision_wiring_spec_from_environment,
    compose_application_council_from_strategy,
    resolve_application_decision_agent_id,
    wire_application_decision,
)
from intergrax.applications._shared.declarative_tool_wiring import (
    build_declarative_invoker_for_application_host,
)
from intergrax.applications._shared.diagnostic_assembly_resolver import DiagnosticWiring
from intergrax.applications._shared.diagnostic_composition import (
    DiagnosticCompositionOverrides,
    close_host_owned_diagnostic_persistence,
)
from intergrax.applications._shared.diagnostic_read_wiring import (
    HostDiagnosticReadDependencies,
    materialize_host_diagnostic_read_dependencies,
)
from intergrax.applications._shared.environment_wiring import (
    ApplicationEnvironmentWiring,
    wire_application_environment,
)
from intergrax.applications._shared.evaluation_assembly_resolver import (
    assert_evaluation_assembly_valid,
)
from intergrax.applications._shared.evaluation_wiring import (
    ApplicationEvaluationWiring,
    wire_application_evaluation,
)
from intergrax.applications._shared.goal_result_projection import goal_consumption_result
from intergrax.applications._shared.guardrail_assembly_resolver import (
    assert_guardrail_assembly_valid,
)
from intergrax.applications._shared.guardrail_wiring import (
    ApplicationGuardrailWiring,
    wire_application_guardrail,
)
from intergrax.applications._shared.harness_control_plane_governance_wiring import (
    HarnessControlPlaneGovernance,
    build_harness_control_plane_governance,
)
from intergrax.applications._shared.harness_host_composition import (
    HarnessHostInternalComposition,
)
from intergrax.applications._shared.harness_host_orchestration_topology_wiring import (
    HarnessHostOrchestrationTopologyWiring,
    StrictOrchestrationTopologySubmissionPortBuilder,
    build_harness_host_orchestration_topology_wiring,
)
from intergrax.applications._shared.harness_host_task_execution_wiring import (
    build_harness_host_task_execution_governance,
    resolve_harness_effective_profile_revision_admission,
)
from intergrax.applications._shared.harness_meaningful_side_effect_authorization_wiring import (
    resolve_harness_host_meaningful_side_effect_authorization_wiring,
)
from intergrax.applications._shared.harness_registry_authority import (
    RegistryAssemblyMode,
    resolve_harness_host_registry,
    resolve_registry_assembly_mode,
)
from intergrax.applications._shared.host_execution_capacity_policy import (
    compose_host_execution_capacity_admission,
)
from intergrax.applications._shared.host_orchestration_backend_spec_builder import (
    build_host_orchestration_loop_init_spec_from_environment,
)
from intergrax.applications._shared.learning_loop_wiring import HostLearningLoop
from intergrax.applications._shared.observability_assembly_resolver import (
    assert_observability_assembly_valid,
)
from intergrax.applications._shared.observability_wiring import (
    wire_application_observability,
)
from intergrax.applications._shared.profile_resolution import (
    materialize_effective_profile_revision,
    resolve_profile,
)
from intergrax.applications._shared.profile_resolution.activation_service import (
    EffectiveProfileActivationDependencies,
    EffectiveProfileActivationService,
)
from intergrax.applications._shared.profile_resolution.execution_admission import (
    EffectiveProfileExecutionPinningDependencies,
)
from intergrax.applications._shared.profile_resolution.wiring import (
    resolve_effective_profile_persistence_wiring,
)
from intergrax.applications._shared.recovery_contract_wiring import (
    HostRecoveryComposition,
    HostRecoverySettings,
    compose_host_recovery,
)
from intergrax.applications._shared.registry_projection import (
    MaterializedRegistryProjection,
    RegistryProjectionEvidence,
)
from intergrax.applications._shared.reliability_assembly_resolver import (
    assert_reliability_assembly_valid,
)
from intergrax.applications._shared.reliability_wiring import (
    ApplicationReliabilityWiring,
    wire_application_reliability,
)
from intergrax.applications._shared.roster_agent_contract_authority import (
    ContractAuthority,
)
from intergrax.applications._shared.scaling_wiring import (
    ApplicationScalingWiring,
    wire_application_scaling,
)
from intergrax.applications._shared.security_assembly_resolver import (
    assert_product_host_security_configuration,
    assert_security_assembly_valid,
)
from intergrax.applications._shared.security_audit_trail_wiring import SecurityAuditTrailWiring
from intergrax.applications._shared.security_wiring import (
    ApplicationSecurityWiring,
    wire_application_security,
)
from intergrax.applications._shared.skill_host_execution_wiring import (
    build_host_skill_catalog_wiring_from_environment,
)
from intergrax.applications._shared.startup_resource_release import (
    register_startup_failure_release,
)
from intergrax.applications._shared.strict_production_serving_execution_tenant_authority import (
    StrictProductionServingExecutionTenantBinding,
)
from intergrax.applications._shared.task_memory_wiring import (
    strict_task_memory_db_path,
    wire_task_memory_from_profile,
)
from intergrax.applications._shared.tool_life_execution_recovery_wiring import (
    ApplicationToolLifeExecutionRecoveryWiring,
)
from intergrax.applications._shared.tool_life_host_bootstrap_wiring import (
    ToolLifeHostBootstrapWiringResolution,
)
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
)
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.applications.contracts.profile_resolution import (
    EffectiveProfileRevision,
    EffectiveProfileRevisionScope,
    ProfileLayerInput,
    ProfileResolution,
)
from intergrax.applications.contracts.profile_resolution.activation import (
    ActivateEffectiveProfileRevisionRequest,
    ActiveEffectiveProfileRevisionBinding,
    ActiveEffectiveProfileRevisionStore,
)
from intergrax.applications.contracts.profile_resolution.execution_binding import (
    EffectiveProfileExecutionPinningStore,
)
from intergrax.applications.contracts.profile_resolution.store import (
    EffectiveProfileRevisionStore,
)
from intergrax.collaborative_work.persistence import (
    CollaborativeWorkMaterializedRepositories,
)
from intergrax.contracts.active_execution_task_scope import ActiveExecutionTaskScopePort
from intergrax.contracts.council_strategy import CouncilStrategy
from intergrax.contracts.decision_requirement_policy import DecisionRequirementPolicy
from intergrax.contracts.execution_evidence.persistence_port import EvidencePersistencePort
from intergrax.contracts.goal_consumption import (
    GoalConsumptionRequest,
    GoalConsumptionResult,
    GoalCostFacts,
)
from intergrax.contracts.host_observability_stores import HostObservabilityStores
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationPort,
)
from intergrax.contracts.meaningful_side_effect_policy import (
    MeaningfulSideEffectPolicyEvaluator,
)
from intergrax.contracts.provider_invocation_store import ProviderInvocationStore
from intergrax.contracts.run_trace_store import RunTraceStore
from intergrax.contracts.task_metadata_keys import TaskResultMetadataKey
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.memory.contracts.provider_admission_evidence import MemoryProviderAdmissionEvidenceContext
from intergrax.runtime.attestation.buffer import BoundaryEventBuffer
from intergrax.runtime.capacity.queue_depth import make_process_local_admission_depth_provider
from intergrax.runtime.execution.agent_runtime_context import ArtifactStore
from intergrax.runtime.execution.application_declarative_tool_composition import (
    CatalogDeclarativeToolInvoker,
)
from intergrax.runtime.execution.authority.goal_binding import AcceptedGoalSource
from intergrax.runtime.execution.authority.goal_source_composition import with_accepted_goal_source
from intergrax.runtime.execution.budget.run_budget_ledger_selection import (
    compose_configured_run_budget_ledger_factory,
)
from intergrax.runtime.execution.council_deliberation import EvidenceAdmission
from intergrax.runtime.execution.decision_finalization_composition import (
    default_decision_finalization_persistence,
    require_strict_decision_finalization_persistence,
)
from intergrax.runtime.execution.decision_finalization_persistence import (
    DecisionFinalizationPersistence,
)
from intergrax.runtime.execution.environment_host_task_execution import (
    build_environment_host_task_execution,
)
from intergrax.runtime.execution.environment_orchestration_materialization import (
    materialize_host_orchestration_backend,
)
from intergrax.runtime.execution.harness_host_internal_composition import (
    build_harness_host_internal_composition_from_materialization,
)
from intergrax.runtime.execution.harness_host_orchestration_wiring import (
    orchestration_application_wiring_target_from_materialization,
)
from intergrax.runtime.execution.host_goal_runtime import GoalRuntimeHost
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.execution.inference_profile import InferenceProfileResolver
from intergrax.runtime.execution.local_execution_capacity_admission import (
    LocalExecutionCapacityAdmission,
)
from intergrax.runtime.execution.reasoning_tool_planning_composition import accepted_plan_ref
from intergrax.runtime.execution.root_execution_transport_detachment_supervision import (
    HostRootExecutionTransportDetachmentSupervisor,
    build_host_root_execution_transport_detachment_supervisor,
)
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.governance.governance_evidence_persistence import RuntimeEventGovernanceEvidencePersistence
from intergrax.runtime.governance.orchestration_governance_evidence_composition import (
    build_orchestration_governance_evidence_recorder,
    require_strict_orchestration_governance_evidence_persistence,
    resolve_runtime_event_governance_evidence_persistence,
)
from intergrax.runtime.governance.post_run_governance_binding import (
    PostRunGovernanceBinding,
)
from intergrax.runtime.human.persistence_contract import HumanDecisionPersistence
from intergrax.runtime.long_running.persistence_contract import (
    TaskCheckpointPersistence,
)
from intergrax.runtime.notifications.adapter_contract import NotificationAdapter
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.host_tenant_gate import TenantBoundHostTaskExecution
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.skills.execution_binding import SkillExecutionPinningStore
from intergrax.skills.registry.runtime import SkillRegistry
from intergrax.tools.providers.hitl.bundle import HITL_BUNDLE_ID, HITL_TOOL_IDS
from intergrax.tools.registry.runtime import ToolRegistry

__all__ = [
    "HarnessHostRuntime",
    "RegistryAssemblyMode",
    "build_harness_host_runtime",
    "close_harness_host_runtime",
]


@dataclass(frozen=True)
class HarnessHostRuntime:
    """Resolved Tier-3 runtime artifacts for HTTP/MCP hosts.

    Public execution path: ``execution`` → canonical :class:`HostTaskExecution`
    (strategy-neutral root lifecycle). Nexus orchestration remains an internal
    backend reached through ORCHESTRATION strategy dispatch.
    """

    manifest: ApplicationManifest
    environment: ApplicationEnvironmentProfile
    tenant_id: str
    env_wiring: ApplicationEnvironmentWiring
    registry: AgentRegistryRead
    observability: HostObservabilityStores
    reliability: ApplicationReliabilityWiring
    security: ApplicationSecurityWiring
    guardrail: ApplicationGuardrailWiring
    cost: ApplicationCostWiring
    evaluation: ApplicationEvaluationWiring
    diagnostic_wiring: DiagnosticWiring
    execution: HostTaskExecution
    transport_detachment_supervision: HostRootExecutionTransportDetachmentSupervisor
    _internal_composition: HarnessHostInternalComposition
    application_host: ApplicationHost | None
    agent_checkpoint_store: AgentCheckpointStore
    compensation_queue_store: CompensationQueueStore
    registry_projection_evidence: RegistryProjectionEvidence | None = None
    boundary_event_buffer: BoundaryEventBuffer | None = None
    host_recovery: HostRecoveryComposition | None = None
    decision_wiring: ApplicationDecisionWiring | None = None
    control_plane_governance: HarnessControlPlaneGovernance | None = None
    profile_resolution: ProfileResolution | None = None
    effective_profile_revision: EffectiveProfileRevision | None = None
    effective_profile_revision_store: EffectiveProfileRevisionStore | None = None
    effective_profile_pinning_store: EffectiveProfileExecutionPinningStore | None = None
    effective_profile_active_store: ActiveEffectiveProfileRevisionStore | None = None
    skill_pinning_store: SkillExecutionPinningStore | None = None
    _owned_collaborative_work_persistence: CollaborativeWorkMaterializedRepositories | None = None
    _host_diagnostic_dependencies: HostDiagnosticReadDependencies | None = None
    orchestration_topology: HarnessHostOrchestrationTopologyWiring | None = None
    _owned_declarative_tool_invoker: CatalogDeclarativeToolInvoker | None = None
    tool_life_execution_recovery: ApplicationToolLifeExecutionRecoveryWiring | None = None
    tool_life_bootstrap_resolution: ToolLifeHostBootstrapWiringResolution | None = None
    #: Durable security audit trail of a PRODUCT host with the flag on; ``None`` otherwise (lab).
    security_audit_trail: SecurityAuditTrailWiring | None = None
    #: Root admission of this process and its load signals; ``None`` without configured root admission.
    execution_capacity_admission: LocalExecutionCapacityAdmission | None = None
    capacity_scaling: ApplicationScalingWiring | None = None
    #: Persistent goals over ``execution``; ``None`` unless the host opted in (IIS-W8-06).
    autonomous_work: _AutonomousWorkGoals[TaskExecutionInput, TaskResult] | None = None
    _owned_autonomous_work_repositories: AutonomousWorkRepositories | None = None

    @property
    def host_diagnostic_dependencies(self) -> HostDiagnosticReadDependencies | None:
        """Host-materialized diagnostic persistence shared by write/read paths."""
        return self._host_diagnostic_dependencies

    def close(self) -> None:
        """Stop tool admission, event bus delivery, and bounded sink workers (W5-B2)."""
        close_harness_host_runtime(self)


class GoalExecutionPort(Protocol):
    """The canonical task execution of a host, possibly behind a host guard."""

    async def execute(self, task: Task) -> TaskResult: ...


async def consume_goal(execution: GoalExecutionPort, request: GoalConsumptionRequest) -> GoalConsumptionResult:
    """Run one accepted goal through the host execution and project the shared consumer result."""
    result = await execution.execute(
        Task(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            message=request.message,
            metadata={"workspace_id": request.workspace_id},
            accepted_goal_ref=request.goal_ref,
        ),
    )
    metadata = result.metadata
    plan = accepted_plan_ref(metadata)
    summary = metadata.get(TaskResultMetadataKey.APPLICATION_RUN_SUMMARY)
    # The run summary reports 0 when nothing was measured; unknown stays None.
    tokens = summary.get("total_tokens") if isinstance(summary, dict) else None
    latency = metadata.get("planning_latency_ms")
    return goal_consumption_result(
        request.goal,
        metadata,
        plan_id=plan.plan_id if plan is not None else metadata.get("plan_id") or None,
        plan_revision=None if plan is None else plan.revision,
        cost=GoalCostFacts(
            total_tokens=tokens or None,
            planning_latency_ms=None if latency is None else float(latency),
        ),
    )


@runtime_checkable
class _GraphCouncilHost(Protocol):
    def apply_graph_council(self, council: ApplicationCouncil) -> None: ...


def build_harness_host_runtime(
    manifest: ApplicationManifest,
    environment: ApplicationEnvironmentProfile,
    *,
    settings: Any = None,
    tenant_id: str | None = None,
    sandbox_session_tenant_id: str | None = None,
    execution_tenant_id: str | None = None,
    gate_execution_tenant: bool = True,
    trace_db_path: Path | None = None,
    trace_store: RunTraceStore | None = None,
    runtime_events_db_path: Path | None = None,
    task_memory_db_path: Path | None = None,
    checkpoints_db_path: Path | None = None,
    idempotency_db_path: Path | None = None,
    use_in_memory_trace: bool = False,
    builders: dict[type, Any] | None = None,
    compose_builders: Callable[[ApplicationCompositionContext], dict[type, Any]] | None = None,
    registry: AgentRegistry | None = None,
    registry_projection: MaterializedRegistryProjection | None = None,
    registry_assembly_mode: RegistryAssemblyMode | None = None,
    checkpoint_store: TaskCheckpointPersistence | None = None,
    agent_checkpoint_store: AgentCheckpointStore | None = None,
    notification_adapter: NotificationAdapter | None = None,
    application_host: ApplicationHost | None = None,
    document_store: Any | None = None,
    key_value_cache: Any | None = None,
    boundary_event_buffer: Any | None = None,
    mutation_authorization_boundary: ControlPlaneMutationAuthorizationBoundary | None = None,
    profile_layers: tuple[ProfileLayerInput, ...] = (),
    revision_store: EffectiveProfileRevisionStore | None = None,
    pinning_store: EffectiveProfileExecutionPinningStore | None = None,
    active_store: ActiveEffectiveProfileRevisionStore | None = None,
    llm_adapter: LLMAdapter | None = None,
    application_tool_registry: ToolRegistry | None = None,
    application_skill_registry: SkillRegistry | None = None,
    meaningful_side_effect_authorization: MeaningfulSideEffectAuthorizationPort | None = None,
    runtime_policy_evaluator: MeaningfulSideEffectPolicyEvaluator | None = None,
    active_execution_task_scope: ActiveExecutionTaskScopePort | None = None,
    orchestration_decision_requirement_policy: DecisionRequirementPolicy | None = None,
    collaborative_work_repositories: CollaborativeWorkMaterializedRepositories | None = None,
    collaborative_work_integration_profile: IntegrationProfile | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
    diagnostic_composition_overrides: DiagnosticCompositionOverrides | None = None,
    provider_invocation_store: ProviderInvocationStore | None = None,
    require_strict_orchestration_topology_reliability: bool = False,
    strict_orchestration_topology_submission_port_builder: (
        StrictOrchestrationTopologySubmissionPortBuilder | None
    ) = None,
    agent_contract_authority: ContractAuthority | None = None,
    strict_production_serving_execution_tenant_binding: (StrictProductionServingExecutionTenantBinding | None) = None,
    tool_life_durable_db_path: Path | None = None,
    human_decision_store: HumanDecisionPersistence | None = None,
    disable_human_decision_persistence: bool = False,
    runtime_policy_bundle: ImmutableRuntimePolicyBundle | None = None,
    plugin_provenance: PluginProvenanceAdmission | None = None,
    post_run_governance: PostRunGovernanceBinding | None = None,
    memory_admission_evidence: MemoryProviderAdmissionEvidenceContext | None = None,
    decision_finalization_persistence: DecisionFinalizationPersistence | None = None,
    accepted_goal_source: AcceptedGoalSource | None = None,
    goal_criterion_recipes: Sequence[GoalCriterionVerificationRecipe] = (),
    learning: HostLearningLoop | None = None,
    recovery_settings: HostRecoverySettings | None = None,
    council: ApplicationCouncil | None = None,
    artifact_store: ArtifactStore | None = None,
    council_strategy: CouncilStrategy | None = None,
    council_inference_profiles: InferenceProfileResolver | None = None,
    council_evidence_admission: EvidenceAdmission | None = None,
    council_escalation_authority: str | None = None,
    autonomous_work: HostAutonomousWorkSettings | None = None,
    max_waiting_root_executions: int | None = None,
    max_waiting_per_tenant: int | None = None,
    execution_wait_timeout_seconds: float | None = None,
) -> HarnessHostRuntime:
    """
    Single H-APP path: environment → platform composition → canonical execution.

    Replaces per-host duplicate ``NexusLoop(...)`` construction in scaffold factories.
    Nexus is composed internally as the ORCHESTRATION strategy backend only.
    """
    resolved_manifest = manifest
    if manifest.environment is None:
        resolved_manifest = manifest.model_copy(update={"environment": environment})

    profile_resolution = resolve_profile(environment, layers=profile_layers)
    effective_environment = profile_resolution.effective_profile
    production_mode = effective_environment.execution_mode.value == "strict"
    if (
        production_mode
        and accepted_goal_source is not None
        and strict_production_serving_execution_tenant_binding is None
    ):
        raise ValueError("strict host admits goal-bound tasks only under the strict serving tenant binding")
    council_options = (council_inference_profiles, council_evidence_admission, council_escalation_authority)
    if council_strategy is None and any(option is not None for option in council_options):
        raise ValueError("Council options require council_strategy")
    if council_strategy is not None and (council is not None or llm_adapter is None):
        raise ValueError("council_strategy requires llm_adapter and excludes a composed council")
    assert_product_host_security_configuration(
        effective_environment,
        audit_evidence_persistence=None,
        plugin_trust_policy=plugin_provenance.trust_policy if plugin_provenance is not None else None,
        require_audit_sink=False,
    )
    kv_store = key_value_cache if isinstance(key_value_cache, DistributedKVStore) else None
    doc_store = document_store if isinstance(document_store, DocumentStore) else None
    profile_persistence = resolve_effective_profile_persistence_wiring(
        production_mode=production_mode,
        kv_store=kv_store,
        document_store=doc_store,
        revision_store=revision_store,
        pinning_store=pinning_store,
        active_store=active_store,
    )
    revision_scope = EffectiveProfileRevisionScope(
        application_id=resolved_manifest.app_id,
        tenant_id=tenant_id,
    )
    # P1.6B: capture activation baseline before candidate preparation — immutable intent.
    activation_baseline_binding: ActiveEffectiveProfileRevisionBinding | None = (
        profile_persistence.active_store.get_active(revision_scope)
    )
    activation_baseline_revision_id = (
        activation_baseline_binding.revision_id if activation_baseline_binding is not None else None
    )
    effective_profile_revision = materialize_effective_profile_revision(
        profile_resolution,
        scope=revision_scope,
        store=profile_persistence.revision_store,
    )

    resolved_agent_contract_authority = agent_contract_authority
    if resolved_agent_contract_authority is None and not production_mode:
        from intergrax.applications._shared.roster_agent_contract_authority import (
            materialize_manifest_contract_authority_lab_compat,
        )

        resolved_agent_contract_authority = materialize_manifest_contract_authority_lab_compat(
            resolved_manifest,
        )

    env_wiring = wire_application_environment(
        resolved_manifest,
        effective_environment,
        settings=settings,
        tenant_id=tenant_id,
        sandbox_session_tenant_id=sandbox_session_tenant_id,
        document_store=document_store,
        key_value_cache=key_value_cache,
        boundary_event_buffer=boundary_event_buffer,
        llm_adapter=llm_adapter,
        application_tool_registry=application_tool_registry,
        application_skill_registry=application_skill_registry,
        agent_contract_authority=resolved_agent_contract_authority,
        memory_admission_evidence=memory_admission_evidence,
        human_decision_store=human_decision_store,
        plugin_provenance=plugin_provenance,
    )
    from intergrax.skills.skill_execution_pinning_wiring import (
        resolve_skill_execution_pinning_wiring,
    )

    if (
        production_mode
        and disable_human_decision_persistence
        and env_wiring.tool_wiring.profile.should_register_bundle(
            HITL_BUNDLE_ID,
            tool_ids=HITL_TOOL_IDS,
        )
    ):
        raise ValueError(
            "disable_human_decision_persistence cannot be combined with an enabled HITL tool bundle: "
            "the hitl.* tools read the human decision store; wire a durable store instead.",
        )
    skill_pinning_wiring = resolve_skill_execution_pinning_wiring(
        production_mode=production_mode,
        kv_store=kv_store,
        document_store=doc_store,
    )
    env_wiring = replace(
        env_wiring,
        composition=replace(
            env_wiring.composition,
            skill_pinning_store=skill_pinning_wiring.pinning_store,
        ),
    )
    from intergrax.applications._shared.profile_resolution.execution_effective_profile_provenance_reader import (
        PinningStoreExecutionEffectiveProfileProvenanceReader,
    )

    profile_provenance_reader = PinningStoreExecutionEffectiveProfileProvenanceReader(
        profile_persistence.pinning_store,
    )
    from intergrax.applications._shared.integrations.integration_configuration_provenance_reader import (
        resolve_pinning_store_integration_configuration_provenance_reader,
    )

    integration_provenance_reader = resolve_pinning_store_integration_configuration_provenance_reader(
        kv_store=kv_store,
        document_store=doc_store,
    )
    merged_diagnostic_overrides = diagnostic_composition_overrides
    if merged_diagnostic_overrides is None:
        merged_diagnostic_overrides = DiagnosticCompositionOverrides(
            execution_effective_profile_provenance_reader=profile_provenance_reader,
            execution_integration_configuration_provenance_reader=(integration_provenance_reader),
        )
    else:
        if merged_diagnostic_overrides.execution_effective_profile_provenance_reader is None:
            merged_diagnostic_overrides = replace(
                merged_diagnostic_overrides,
                execution_effective_profile_provenance_reader=profile_provenance_reader,
            )
        if (
            merged_diagnostic_overrides.execution_integration_configuration_provenance_reader is None
            and integration_provenance_reader is not None
        ):
            merged_diagnostic_overrides = replace(
                merged_diagnostic_overrides,
                execution_integration_configuration_provenance_reader=(integration_provenance_reader),
            )
    env_wiring = replace(
        env_wiring,
        composition=replace(
            env_wiring.composition,
            diagnostic_composition_overrides=merged_diagnostic_overrides,
        ),
    )
    assembly_mode = resolve_registry_assembly_mode(
        effective_environment,
        explicit=registry_assembly_mode,
    )
    observability_wiring = wire_application_observability(
        effective_environment,
        trace_db_path=trace_db_path,
        runtime_events_db_path=runtime_events_db_path,
        integration_profile=effective_environment.integration_profile,
        trace_store=trace_store,
    )
    if use_in_memory_trace:
        from intergrax.runtime.execution.host_observability_composition import (
            wire_host_observability,
        )

        observability = wire_host_observability(
            trace_db_path=trace_db_path,
            trace_store=trace_store,
            runtime_events_db_path=runtime_events_db_path,
            integration_profile=effective_environment.integration_profile,
            use_in_memory_trace=True,
            enable_runtime_events=False,
        )
    else:
        assert_observability_assembly_valid(observability_wiring, effective_environment)
        observability = observability_wiring.stores
    strict_governance_evidence_persistence = (
        require_strict_orchestration_governance_evidence_persistence(
            explicit=None,
            runtime_event_persistence=observability.runtime_event_store,
            production_mode=production_mode,
        )
        if production_mode
        else None
    )
    meaningful_side_effect_wiring = resolve_harness_host_meaningful_side_effect_authorization_wiring(
        effective_environment,
        explicit=meaningful_side_effect_authorization,
        collaborative_work_repositories=collaborative_work_repositories,
        collaborative_work_integration_profile=collaborative_work_integration_profile,
        decision_requirement_policy=orchestration_decision_requirement_policy,
        runtime_policy_evaluator=runtime_policy_evaluator,
        active_execution_task_scope=active_execution_task_scope,
        governance_evidence_persistence=strict_governance_evidence_persistence,
        runtime_event_persistence=observability.runtime_event_store,
    )
    resolved_meaningful_side_effect_authorization = meaningful_side_effect_wiring.authorization_port
    env_wiring = replace(
        env_wiring,
        composition=replace(
            env_wiring.composition,
            meaningful_side_effect_authorization=resolved_meaningful_side_effect_authorization,
        ),
    )
    resolved_builders = builders
    if compose_builders is not None:
        resolved_builders = compose_builders(env_wiring.composition)
    resolved_registry, registry_evidence = resolve_harness_host_registry(
        manifest=resolved_manifest,
        build_context=env_wiring.build_context,
        environment=effective_environment,
        composition=env_wiring.composition,
        assembly_mode=assembly_mode,
        registry_projection=registry_projection,
        registry=registry,
        builders=resolved_builders,
    )
    host_diagnostic_dependencies = materialize_host_diagnostic_read_dependencies(
        env_wiring=env_wiring,
        observability=observability,
        environment=effective_environment,
        overrides=env_wiring.composition.diagnostic_composition_overrides,
        require_durable=False,
    )
    reliability_wiring = wire_application_reliability(
        effective_environment,
        idempotency_db_path=idempotency_db_path,
    )
    assert_reliability_assembly_valid(reliability_wiring, effective_environment)
    security_wiring = wire_application_security(effective_environment)
    assert_security_assembly_valid(security_wiring, effective_environment)
    guardrail_wiring = wire_application_guardrail(effective_environment)
    cost_wiring = wire_application_cost(effective_environment)
    assert_cost_assembly_valid(cost_wiring, effective_environment)
    evaluation_wiring = wire_application_evaluation(
        effective_environment,
        tenant_id=(tenant_id or "").strip() or None,
    )
    assert_evaluation_assembly_valid(evaluation_wiring, effective_environment)
    decision_spec = application_decision_wiring_spec_from_environment(effective_environment)
    decision_wiring = wire_application_decision(
        registry=resolved_registry,
        agent_id=resolve_application_decision_agent_id(resolved_registry, effective_environment),
        spec=decision_spec,
        environment=effective_environment,
        plugin_provenance=env_wiring.composition.plugin_provenance,
        council=council,
    )
    task_memory = wire_task_memory_from_profile(
        effective_environment,
        db_path=strict_task_memory_db_path(
            effective_environment,
            explicit=task_memory_db_path,
            runtime_events_db_path=runtime_events_db_path,
        ),
    )
    resolved_tenant_id = (tenant_id or "").strip()
    # One host serves one tenant. A host whose runs execute under another identifier than
    # ``tenant_id`` names it here; the tool wiring then compares runs against that value.
    run_tenant_id = (execution_tenant_id or "").strip()
    if run_tenant_id:
        env_wiring.tool_wiring.wiring_context.tenant_id = run_tenant_id
    host_recovery = compose_host_recovery(recovery_settings, tenant_id=run_tenant_id or resolved_tenant_id)
    capacity_scaling: ApplicationScalingWiring | None = None

    def _record_root_backpressure() -> None:
        if capacity_scaling is not None and capacity_scaling.collector is not None:
            capacity_scaling.collector.record_backpressure()

    execution_capacity_admission = None
    if max_waiting_root_executions is not None:
        execution_capacity_admission = compose_host_execution_capacity_admission(
            effective_environment,
            max_waiting_root_executions=max_waiting_root_executions,
            max_waiting_per_tenant=max_waiting_per_tenant,
            wait_timeout_seconds=execution_wait_timeout_seconds,
            on_backpressure=_record_root_backpressure,
        )
        if execution_capacity_admission is None:
            raise ValueError("root execution admission configured without a max_inflight_nodes limit")
    elif max_waiting_per_tenant is not None or execution_wait_timeout_seconds is not None:
        raise ValueError("root execution queue settings require max_waiting_root_executions")
    orchestration_governance_evidence_recorder = (
        build_orchestration_governance_evidence_recorder(
            governance_evidence_persistence=strict_governance_evidence_persistence,
        )
        if strict_governance_evidence_persistence is not None
        else None
    )
    from intergrax.applications._shared.tool_life_host_bootstrap_wiring import (
        resolve_tool_life_host_bootstrap_wiring,
    )

    tool_life_bootstrap = resolve_tool_life_host_bootstrap_wiring(
        effective_environment,
        idempotency_db_path=idempotency_db_path,
        tool_life_durable_db_path=tool_life_durable_db_path,
    )
    declarative_tool_invoker = build_declarative_invoker_for_application_host(
        env_wiring.tool_wiring,
        effective_environment,
        manifest=resolved_manifest,
        agent_registry=resolved_registry,
        tenant_id=resolved_tenant_id,
        rostered_agent_ids=(
            frozenset(registry_evidence.registered_agent_ids) if registry_evidence is not None else None
        ),
        idempotency_store=reliability_wiring.idempotency_store,
        meaningful_side_effect_authorization=resolved_meaningful_side_effect_authorization,
        tool_life_execution_recovery=tool_life_bootstrap.wiring,
        policy_bundle=env_wiring.composition.policy_bundle,
    )
    try:
        resolved_agent_checkpoint_store = resolve_host_agent_checkpoint_store(
            agent_checkpoint_store=agent_checkpoint_store,
            checkpoints_db_path=checkpoints_db_path,
        )
        resolved_compensation_queue_store = resolve_host_compensation_queue_store(
            checkpoints_db_path=checkpoints_db_path,
        )
        from intergrax.applications._shared.profile_resolution.profile_resolution_child_context_inheritance_adapter import (  # noqa: E501
            build_profile_resolution_child_context_inheritance_adapter,
        )

        profile_child_context_inheritance = build_profile_resolution_child_context_inheritance_adapter(
            tenant_id=revision_scope.tenant_id,
            # A root is pinned under its task tenant; a child reads the pin under that same tenant.
            run_tenant_id=run_tenant_id or None,
            pinning_store=profile_persistence.pinning_store,
        )
        if council_strategy is not None:
            evidence = strict_governance_evidence_persistence or resolve_runtime_event_governance_evidence_persistence(
                observability.runtime_event_store
            )
            if llm_adapter is None or evidence is None:
                raise ValueError("council_strategy requires governance evidence persistence")
            decision_wiring = replace(
                decision_wiring,
                council=compose_application_council_from_strategy(
                    strategy=council_strategy,
                    llm_adapter=llm_adapter,
                    governance_evidence_persistence=evidence,
                    inference_profiles=council_inference_profiles,
                    policy_bundle=runtime_policy_bundle,
                    child_context_inheritance=profile_child_context_inheritance,
                    admit_evidence=council_evidence_admission,
                    escalation_authority=council_escalation_authority,
                ),
            )
        orchestration_spec = build_host_orchestration_loop_init_spec_from_environment(
            resolved_registry,
            env=effective_environment,
            tenant_id=resolved_tenant_id or None,
            governance_evidence_recorder=orchestration_governance_evidence_recorder,
            runtime_policy_bundle=runtime_policy_bundle,
            child_context_inheritance=profile_child_context_inheritance,
            trace_store=observability.trace_store,
            checkpoint_store=checkpoint_store,
            agent_checkpoint_store=resolved_agent_checkpoint_store,
            compensation_queue_store=resolved_compensation_queue_store,
            idempotency_store=reliability_wiring.idempotency_store,
            declarative_tool_invoker=declarative_tool_invoker,
            notification_adapter=notification_adapter,
            runtime_events_db_path=observability.runtime_events_db_path,
            task_memory_store=task_memory.store,
            task_memory_db_path=task_memory.db_path,
            shadow_manager=env_wiring.shadow_manager,
            sandbox_manager=env_wiring.sandbox_manager,
            llm_adapter=llm_adapter,
            runtime_event_bus=env_wiring.composition.runtime_event_bus,
            security_wiring=security_wiring,
            guardrail_wiring=guardrail_wiring,
            decision_wiring=decision_wiring,
            run_budget=cost_wiring.run_budget,
            # ``None`` unless the durable ledger file is configured; the loop then keeps its default.
            execution_budget_ledger_factory=compose_configured_run_budget_ledger_factory(cost_wiring.run_budget),
            key_value_cache=key_value_cache,
            document_store=document_store,
            execution_continuation_state_store=execution_continuation_state_store,
            human_decision_store=human_decision_store,
            disable_human_decision_persistence=disable_human_decision_persistence,
            disable_task_memory_persistence=production_mode and task_memory.store is None,
        )
        if artifact_store is not None:
            orchestration_spec = replace(orchestration_spec, artifact_store=artifact_store)
        if post_run_governance is not None:
            orchestration_spec = replace(orchestration_spec, post_run_governance=post_run_governance)
        if learning is not None:
            planner = orchestration_spec.planner
            if planner is None:
                raise ValueError("learning is configured but the orchestration spec carries no planner")
            orchestration_spec = replace(orchestration_spec, planner=learning.planner(planner))
        orchestration = materialize_host_orchestration_backend(
            resolved_registry,
            orchestration_spec,
        )
        resolved_decision_finalization_persistence = require_strict_decision_finalization_persistence(
            explicit=decision_finalization_persistence,
            production_mode=production_mode,
            checkpoints_db_path=checkpoints_db_path,
        )
        orchestration_host = orchestration_application_wiring_target_from_materialization(
            orchestration,
        )
        assert_security_assembly_valid(security_wiring, effective_environment, orchestration_host=orchestration_host)
        assert_guardrail_assembly_valid(guardrail_wiring, effective_environment, orchestration_host=orchestration_host)
        if decision_wiring.council is not None:
            if not isinstance(orchestration_host, _GraphCouncilHost):
                raise ValueError("Council declared but the orchestration backend cannot use it")
            orchestration_host.apply_graph_council(decision_wiring.council)
        if accepted_goal_source is not None:
            if not isinstance(orchestration_host, GoalRuntimeHost):
                raise ValueError("accepted goal source configured but the orchestration backend cannot use it")
            goal_verifiers = compose_goal_criterion_verifiers(goal_criterion_recipes)
            orchestration_host.apply_goal_runtime(
                source=accepted_goal_source,
                verifiers=goal_verifiers if learning is None else learning.observe(goal_verifiers),
                finalization=resolved_decision_finalization_persistence
                or default_decision_finalization_persistence(checkpoints_db_path),
            )
        elif goal_criterion_recipes:
            raise ValueError("goal criterion verifiers configured without an accepted goal source")
        from intergrax.applications._shared.capability_alias_intake_wiring import (
            apply_capability_alias_wiring,
        )
        from intergrax.applications._shared.environment_snapshot_wiring import (
            apply_environment_snapshot_wiring,
            cache_deploy_environment_snapshot,
        )

        apply_capability_alias_wiring(orchestration_host, environment=effective_environment)
        cache_deploy_environment_snapshot(
            resolved_manifest,
            effective_environment,
            registry_snapshot=env_wiring.registry_snapshot,
        )
        apply_environment_snapshot_wiring(
            orchestration_host,
            manifest=resolved_manifest,
            environment=effective_environment,
            registry_snapshot=env_wiring.registry_snapshot,
        )
        apply_application_environment_state_wiring(
            orchestration_host,
            manifest=resolved_manifest,
            environment=effective_environment,
            run_budget=cost_wiring.run_budget,
        )
        apply_application_host_wiring(orchestration_host, application_host)
        apply_hook_runtime_guard_wiring(orchestration_host, effective_environment)
        from intergrax.applications._shared.observability_wiring import (
            wire_observability_event_subscriptions,
        )

        wire_observability_event_subscriptions(
            orchestration_host.event_bus,
            effective_environment.observability_profile,
        )
        from intergrax.applications._shared.reliability_wiring import (
            apply_reliability_governance_wiring,
        )

        apply_reliability_governance_wiring(orchestration_host, effective_environment)
        from intergrax.applications._shared.diagnostic_runtime_wiring import (
            wire_terminal_execution_diagnostics,
        )

        diagnostic_wiring = wire_terminal_execution_diagnostics(
            env=effective_environment,
            env_wiring=env_wiring,
            observability=observability,
            orchestration_host=orchestration_host,
            materialized_dependencies=host_diagnostic_dependencies,
        )
        # The audit trail reads and writes the evidence plane itself: it needs the EvidencePersistencePort,
        # not the GR-8 governance projection that the strict composition wraps around it.
        audit_evidence_persistence = (
            strict_governance_evidence_persistence.evidence_persistence
            if isinstance(strict_governance_evidence_persistence, RuntimeEventGovernanceEvidencePersistence)
            else (
                observability.runtime_event_store
                if isinstance(observability.runtime_event_store, EvidencePersistencePort)
                else None
            )
        )
        assert_product_host_security_configuration(
            effective_environment,
            audit_evidence_persistence=audit_evidence_persistence,
            plugin_trust_policy=plugin_provenance.trust_policy if plugin_provenance is not None else None,
        )
        # AFS-W2-03-P13: compose the durable security audit trail the profile declares (EDER-D-0135).
        from intergrax.applications._shared.security_audit_trail_wiring import (
            resolve_security_audit_trail_wiring,
        )

        security_audit_trail_wiring = resolve_security_audit_trail_wiring(
            effective_environment,
            evidence_persistence=audit_evidence_persistence,
            tenant_id=resolved_tenant_id or None,
        )
        control_plane_governance = build_harness_control_plane_governance(
            effective_environment,
            mutation_authorization_boundary=mutation_authorization_boundary,
        )
        # P1.6A: publication boundary — CAS only after required host preparation succeeds.
        # wire_application_environment already performed P1.3 dependency validation.
        activation_service = EffectiveProfileActivationService(
            EffectiveProfileActivationDependencies(
                revision_store=profile_persistence.revision_store,
                active_store=profile_persistence.active_store,
            ),
        )
        activation_service.activate(
            ActivateEffectiveProfileRevisionRequest(
                scope=revision_scope,
                candidate_revision_id=effective_profile_revision.revision_id,
                expected_active_revision_id=activation_baseline_revision_id,
            ),
        )
        if production_mode and strict_production_serving_execution_tenant_binding is not None:
            from intergrax.applications._shared.strict_production_host_task_execution_wiring import (
                build_strict_production_serving_host_task_execution_governance,
            )

            harness_execution_governance = build_strict_production_serving_host_task_execution_governance(
                binding=strict_production_serving_execution_tenant_binding,
                governance_evidence_recorder=orchestration_governance_evidence_recorder,
                admitted_policy_bundle=runtime_policy_bundle,
            )
        else:
            harness_execution_governance = build_harness_host_task_execution_governance(
                governance_evidence_recorder=orchestration_governance_evidence_recorder,
                admitted_policy_bundle=runtime_policy_bundle,
            )
        execution_outcome_store = None
        if autonomous_work is not None:
            from intergrax.applications._shared.autonomous_work_host_composition import (
                resolve_host_execution_outcome_store,
            )

            execution_outcome_store = resolve_host_execution_outcome_store(
                settings=autonomous_work,
                document_store=document_store,
                production_mode=production_mode,
            )
        execution = build_environment_host_task_execution(
            orchestration,
            effective_environment.graph_spec,
            revision_admission=resolve_harness_effective_profile_revision_admission(
                EffectiveProfileExecutionPinningDependencies(
                    revision_store=profile_persistence.revision_store,
                    pinning_store=profile_persistence.pinning_store,
                    active_store=profile_persistence.active_store,
                    scope=revision_scope,
                ),
            ),
            skill_host_wiring=build_host_skill_catalog_wiring_from_environment(env_wiring),
            root_authority_admission=harness_execution_governance.root_authority_admission,
            admit_root_governance_identity=harness_execution_governance.admit_root_governance_identity,
            decision_finalization_persistence=resolved_decision_finalization_persistence,
            recovery_admission=None if host_recovery is None else host_recovery.recovery_admission,
            execution_capacity_admission=execution_capacity_admission,
            terminal_outcome_store=execution_outcome_store,
        )
        execution = with_accepted_goal_source(execution, accepted_goal_source)
        if gate_execution_tenant:
            execution = TenantBoundHostTaskExecution.bind(
                execution,
                tenant_id=run_tenant_id or resolved_tenant_id,
            )
        orchestration_topology_wiring: HarnessHostOrchestrationTopologyWiring | None = None
        if require_strict_orchestration_topology_reliability:
            orchestration_topology_wiring = build_harness_host_orchestration_topology_wiring(
                orchestration,
                provider_invocation_store=provider_invocation_store,
                tenant_id=resolved_tenant_id,
                meaningful_side_effect_authorization=resolved_meaningful_side_effect_authorization,
                submission_port_builder=strict_orchestration_topology_submission_port_builder,
            )
        transport_detachment_supervision = build_host_root_execution_transport_detachment_supervisor()
        internal_composition = HarnessHostInternalComposition.from_capabilities(
            build_harness_host_internal_composition_from_materialization(orchestration),
        )
        if execution_capacity_admission is not None:
            # Depth and refusals of this process's root queue; not broker or cluster load.
            capacity_scaling = wire_application_scaling(
                effective_environment,
                event_bus=internal_composition.event_bus,
                queue_depth_provider=make_process_local_admission_depth_provider(execution_capacity_admission),
                tenant_id=run_tenant_id or resolved_tenant_id,
            )
        autonomous_work_goals = None
        if autonomous_work is not None:
            from intergrax.applications._shared.autonomous_work_host_composition import (
                compose_host_autonomous_work,
            )

            if production_mode and not autonomous_work.production_mode:
                raise ValueError("a strict host cannot compose autonomous work with production_mode=False")
            autonomous_work_goals = compose_host_autonomous_work(
                execution=execution,
                tenant_id=run_tenant_id or resolved_tenant_id,
                settings=autonomous_work,
            )
        host_runtime = HarnessHostRuntime(
            manifest=resolved_manifest,
            environment=effective_environment,
            tenant_id=resolved_tenant_id,
            env_wiring=env_wiring,
            registry=resolved_registry,
            registry_projection_evidence=registry_evidence,
            observability=observability,
            reliability=reliability_wiring,
            security=security_wiring,
            guardrail=guardrail_wiring,
            cost=cost_wiring,
            evaluation=evaluation_wiring,
            diagnostic_wiring=diagnostic_wiring,
            execution=execution,
            transport_detachment_supervision=transport_detachment_supervision,
            orchestration_topology=orchestration_topology_wiring,
            _internal_composition=internal_composition,
            application_host=application_host,
            agent_checkpoint_store=resolved_agent_checkpoint_store,
            compensation_queue_store=resolved_compensation_queue_store,
            boundary_event_buffer=boundary_event_buffer,
            host_recovery=host_recovery,
            execution_capacity_admission=execution_capacity_admission,
            capacity_scaling=capacity_scaling,
            decision_wiring=decision_wiring,
            control_plane_governance=control_plane_governance,
            profile_resolution=profile_resolution,
            effective_profile_revision=effective_profile_revision,
            effective_profile_revision_store=profile_persistence.revision_store,
            effective_profile_pinning_store=profile_persistence.pinning_store,
            effective_profile_active_store=profile_persistence.active_store,
            skill_pinning_store=env_wiring.composition.skill_pinning_store,
            _owned_collaborative_work_persistence=(meaningful_side_effect_wiring.owned_collaborative_work_persistence),
            _host_diagnostic_dependencies=host_diagnostic_dependencies,
            _owned_declarative_tool_invoker=declarative_tool_invoker,
            tool_life_execution_recovery=tool_life_bootstrap.wiring,
            tool_life_bootstrap_resolution=tool_life_bootstrap,
            security_audit_trail=(security_audit_trail_wiring if security_audit_trail_wiring.enabled else None),
            autonomous_work=autonomous_work_goals,
            _owned_autonomous_work_repositories=(None if autonomous_work is None else autonomous_work.repositories),
        )
        # A host factory that fails after this point has no lifespan yet; its scope closes the runtime.
        register_startup_failure_release(host_runtime.close)
        return host_runtime
    except BaseException:
        # No HarnessHostRuntime exists to close the invoker; release its non-daemon thread.
        if declarative_tool_invoker is not None:
            declarative_tool_invoker.tool_invoker.close()
        raise


def close_harness_host_runtime(runtime: HarnessHostRuntime) -> None:
    """Bounded shutdown for harness host tool admission and event delivery (W5-B2)."""
    from intergrax.applications._shared.declarative_tool_wiring import (
        close_declarative_catalog_tool_invoker,
    )
    from intergrax.applications._shared.harness_host_composition import (
        resolve_harness_host_event_bus,
    )
    from intergrax.applications._shared.process_lifecycle_resource_cleanup import (
        raise_grouped_exceptions,
    )
    from intergrax.applications._shared.runtime_event_delivery_wiring import (
        close_application_runtime_event_delivery,
    )

    cleanup_errors: list[BaseException] = []

    try:
        close_declarative_catalog_tool_invoker(runtime._owned_declarative_tool_invoker)
    except BaseException as exc:
        cleanup_errors.append(exc)

    try:
        bus = resolve_harness_host_event_bus(runtime)
        close_application_runtime_event_delivery(
            runtime.env_wiring.event_delivery,
            event_bus=bus,
        )
    except BaseException as exc:
        cleanup_errors.append(exc)

    host_diagnostic_dependencies = runtime.host_diagnostic_dependencies
    if host_diagnostic_dependencies is not None:
        try:
            close_host_owned_diagnostic_persistence(host_diagnostic_dependencies.persistence)
        except BaseException as exc:
            cleanup_errors.append(exc)

    owned_persistence = runtime._owned_collaborative_work_persistence
    if owned_persistence is not None:
        try:
            owned_persistence.close()
        except BaseException as exc:
            cleanup_errors.append(exc)

    autonomous_work_repositories = runtime._owned_autonomous_work_repositories
    if autonomous_work_repositories is not None:
        try:
            autonomous_work_repositories.close()
        except BaseException as exc:
            cleanup_errors.append(exc)

    if cleanup_errors:
        if len(cleanup_errors) == 1:
            raise cleanup_errors[0]
        raise_grouped_exceptions(
            "errors while closing harness host runtime resources",
            cleanup_errors,
        )
