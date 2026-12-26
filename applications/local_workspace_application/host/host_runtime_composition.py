# © Artur Czarnecki. All rights reserved.

"""Canonical LKW harness host runtime + tenant authority composition."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from intergrax.applications._shared import harness_meaningful_side_effect_authorization_wiring as mse_wiring
from intergrax.applications._shared.agent_certification_wiring import (
    apply_roster_agent_governance,
)
from intergrax.applications._shared.application_decision_composition import (
    GoalCriterionVerificationRecipe,
)
from intergrax.applications._shared.collaborative_operation_governance_provisioning import (
    CollaborativeWorkMaterializedRepositories,
)
from intergrax.applications._shared.harness_host_runtime import (
    HarnessHostRuntime,
    build_harness_host_runtime,
)
from intergrax.applications._shared.harness_registry_authority import (
    HarnessHostRegistryAuthorityError,
)
from intergrax.applications._shared.llm_resolver import resolve_environment_llm_adapter
from intergrax.applications._shared.package_wiring import package_gate_memory_admission_evidence
from intergrax.applications._shared.production_execution_continuation_store import (
    SerializedSealExecutionContinuationStateStore,
)
from intergrax.applications._shared.production_process_composition import ProductionProcessComposition
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.roster_agent_contract_authority import ContractAuthority
from intergrax.applications._shared.startup_resource_release import register_startup_failure_release
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.contracts.decision_requirement_policy import DecisionRequirementPolicy
from intergrax.contracts.execution_continuation_state_store import ExecutionContinuationStateStore
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.debug.store import open_default_task_checkpoint_persistence
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.memory.contracts.provider_admission_evidence import MemoryProviderAdmissionEvidenceContext
from intergrax.runtime.execution.authority.goal_binding import AcceptedGoalSource
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.notifications.adapter_contract import NotificationAdapter
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store

from local_workspace_application.host.continuation_state import (
    LocalWorkspaceContinuationRole,
    open_local_workspace_continuation_state_store,
)
from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.host.indexing_governance import (
    build_lkw_runtime_policy_evaluator,
    provision_lkw_indexing_governance,
)
from local_workspace_application.host.orchestration_decision_requirement_policy import (
    resolve_local_workspace_harness_orchestration_decision_requirement_policy,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.workspaces.document_store_factory import (
    resolve_lkw_runtime_document_store,
)


class LocalWorkspaceHostRuntimeAuthorityError(ValueError):
    """LKW host tenant/runtime authority violation."""


@dataclass(frozen=True, slots=True)
class LocalWorkspaceHostRuntimeComposition:
    """Host-scoped runtime overrides for local_workspace_application (input to harness wiring)."""

    orchestration_decision_requirement_policy: DecisionRequirementPolicy | None = None


@dataclass(frozen=True, slots=True)
class LocalWorkspaceHostTenantBinding:
    """Typed tenant authority for harness host runtime wiring."""

    tenant_id: str


@dataclass(frozen=True, slots=True)
class LocalWorkspaceHarnessHostRuntimeComposition:
    """Narrow harness runtime bundle produced by the canonical host composition root."""

    tenant_binding: LocalWorkspaceHostTenantBinding
    environment: ApplicationEnvironmentProfile
    document_store: DocumentStore
    runtime: HarnessHostRuntime
    continuation_state_store: ExecutionContinuationStateStore | None = None
    task_checkpoint_store: TaskCheckpointPersistence | None = None
    collaborative_work_repositories: CollaborativeWorkMaterializedRepositories | None = None

    def provision_workspace_governance(self, tenant_id: str, workspace_id: str) -> None:
        """Provision the indexing operation profile for a new workspace (strict host only)."""
        if self.collaborative_work_repositories is not None:
            provision_lkw_indexing_governance(
                self.collaborative_work_repositories,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
            )

    def close(self) -> None:
        """Stop the harness runtime workers and release the single-writer continuation file."""
        try:
            self.runtime.close()
        finally:
            try:
                if self.collaborative_work_repositories is not None:
                    self.collaborative_work_repositories.close()
            finally:
                if isinstance(self.continuation_state_store, SerializedSealExecutionContinuationStateStore):
                    self.continuation_state_store.close()


def build_local_workspace_host_environment(
    settings: LocalWorkspaceBackendSettings,
) -> ApplicationEnvironmentProfile:
    """Single settings-aware host environment profile (roster governance applied)."""
    manifest = LOCAL_WORKSPACE_APPLICATION_MANIFEST
    return apply_roster_agent_governance(
        build_local_workspace_environment_profile(settings),
        agents=manifest.agents,
        app_id=manifest.app_id,
    )


def resolve_local_workspace_agent_contract_authority(
    *,
    process_composition: ProductionProcessComposition,
    registry_projection: MaterializedRegistryProjection,
    environment: ApplicationEnvironmentProfile,
) -> ContractAuthority:
    """Revision-bound agent contract authority for the activated registry projection."""
    authority = process_composition.agent_platform_runtime.registry_projection_authority
    resolved = authority.require_for_revision(
        application_id=LOCAL_WORKSPACE_APPLICATION_MANIFEST.app_id,
        application_environment_id=environment.profile_id,
        runtime_revision_id=registry_projection.evidence.runtime_revision_id,
    )
    return authority.roster_contract_authority_for(
        resolved=resolved,
        manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
    )


def resolve_local_workspace_memory_admission_evidence() -> MemoryProviderAdmissionEvidenceContext:
    """Run the platform's durable SQLite memory qualification for this host process.

    Failed proofs yield non-qualified evidence, so strict admission still fails closed.
    A worker thread keeps the proof's event loop apart from a serving loop.
    """
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(package_gate_memory_admission_evidence).result()


def _distinct_api_key_tenant_ids(settings: LocalWorkspaceBackendSettings) -> list[str]:
    tenant_ids: list[str] = []
    seen: set[str] = set()
    for identity in settings.api_keys_map.values():
        tenant_id = identity.tenant_id.strip()
        if tenant_id and tenant_id not in seen:
            seen.add(tenant_id)
            tenant_ids.append(tenant_id)
    return tenant_ids


def resolve_local_workspace_host_tenant_binding(
    settings: LocalWorkspaceBackendSettings,
) -> LocalWorkspaceHostTenantBinding:
    """Resolve host-level tenant authority from explicit host config or API key map."""
    configured_tenant = settings.host_tenant_id.strip()
    if configured_tenant:
        return LocalWorkspaceHostTenantBinding(tenant_id=configured_tenant)

    tenant_ids = _distinct_api_key_tenant_ids(settings)
    if len(tenant_ids) == 1:
        return LocalWorkspaceHostTenantBinding(tenant_id=tenant_ids[0])
    if len(tenant_ids) > 1:
        raise LocalWorkspaceHostRuntimeAuthorityError("local_workspace_host_tenant_authority_ambiguous")
    raise LocalWorkspaceHostRuntimeAuthorityError("local_workspace_host_tenant_authority_missing")


def build_local_workspace_harness_host_runtime(
    *,
    settings: LocalWorkspaceBackendSettings,
    registry_projection: MaterializedRegistryProjection,
    manifest: ApplicationManifest | None = None,
    environment: ApplicationEnvironmentProfile | None = None,
    tenant_binding: LocalWorkspaceHostTenantBinding | None = None,
    document_store: DocumentStore | None = None,
    trace_db_path: Path | None = None,
    runtime_events_db_path: Path | None = None,
    idempotency_db_path: Path | None = None,
    host_runtime: LocalWorkspaceHostRuntimeComposition | None = None,
    notification_adapter: NotificationAdapter | None = None,
    agent_contract_authority: ContractAuthority | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
    task_checkpoint_store_opener: Callable[[], TaskCheckpointPersistence | None] = (
        open_default_task_checkpoint_persistence
    ),
    own_indexing_governance: bool = False,
    accepted_goal_source: AcceptedGoalSource | None = None,
    goal_criterion_recipes: tuple[GoalCriterionVerificationRecipe, ...] = (),
) -> LocalWorkspaceHarnessHostRuntimeComposition:
    """Compose harness host runtime with one tenant authority and configured providers.

    ``own_indexing_governance``: the strict API host opens the Collaborative Work bundle itself, so it
    can provision the ``rag.ingest_document`` profile per workspace, and closes it with the composition.
    Callers that keep only ``.runtime`` (the background worker) leave it off and the runtime owns the
    bundle as before.
    """
    if registry_projection is None:
        raise HarnessHostRegistryAuthorityError(
            "MaterializedRegistryProjection is required for LKW harness host runtime"
        )
    resolved_manifest = manifest or LOCAL_WORKSPACE_APPLICATION_MANIFEST
    resolved_environment = environment or build_local_workspace_host_environment(settings)
    resolved_document_store = (
        document_store if document_store is not None else resolve_lkw_runtime_document_store(settings)
    )
    resolved_tenant = tenant_binding or resolve_local_workspace_host_tenant_binding(
        settings,
    )
    resolved_idempotency = (
        idempotency_db_path if idempotency_db_path is not None else Path(settings.idempotency_db_path)
    )
    resolved_host_runtime = host_runtime or LocalWorkspaceHostRuntimeComposition()
    resolved_continuation = execution_continuation_state_store
    if resolved_continuation is None and resolved_environment.execution_mode is ExecutionMode.STRICT:
        resolved_continuation = open_local_workspace_continuation_state_store(
            settings, LocalWorkspaceContinuationRole.API
        )
        if isinstance(resolved_continuation, SerializedSealExecutionContinuationStateStore):
            # A failed host construction must give back the single-writer file as well as the runtime.
            register_startup_failure_release(resolved_continuation.close)
    task_checkpoint_store = task_checkpoint_store_opener()
    if task_checkpoint_store is None and resolved_environment.execution_mode is ExecutionMode.STRICT:
        raise LocalWorkspaceHostRuntimeAuthorityError("local_workspace_task_checkpoint_store_missing")
    strict = own_indexing_governance and resolved_environment.execution_mode is ExecutionMode.STRICT
    # Strict host: the host owns the Collaborative Work bundle so it can provision the indexing
    # operation profile (rag.ingest_document only) for each workspace it creates.
    cw_repositories = (
        mse_wiring.resolve_collaborative_work_repositories(resolved_environment.integration_profile) if strict else None
    )
    if cw_repositories is not None:
        # A failed host construction must also give back the bundle the host now owns.
        register_startup_failure_release(cw_repositories.close)
    runtime = build_harness_host_runtime(
        resolved_manifest,
        resolved_environment,
        settings=settings,
        tenant_id=resolved_tenant.tenant_id,
        trace_db_path=trace_db_path,
        # STRICT names its events store explicitly: beside the host's other durable sqlite stores.
        runtime_events_db_path=(
            runtime_events_db_path
            if runtime_events_db_path is not None or resolved_environment.execution_mode is not ExecutionMode.STRICT
            else Path(settings.sqlite_data_dir) / "runtime_events.db"
        ),
        idempotency_db_path=resolved_idempotency,
        document_store=resolved_document_store,
        registry_projection=registry_projection,
        orchestration_decision_requirement_policy=(
            resolve_local_workspace_harness_orchestration_decision_requirement_policy(
                resolved_host_runtime.orchestration_decision_requirement_policy,
            )
        ),
        notification_adapter=notification_adapter,
        human_decision_store=create_sqlite_human_decision_store(data_dir=Path(settings.sqlite_data_dir)),
        llm_adapter=resolve_environment_llm_adapter(resolved_environment, tenant_id=resolved_tenant.tenant_id),
        agent_contract_authority=agent_contract_authority,
        execution_continuation_state_store=resolved_continuation,
        checkpoint_store=task_checkpoint_store,
        memory_admission_evidence=resolve_local_workspace_memory_admission_evidence(),
        collaborative_work_repositories=cw_repositories,
        runtime_policy_evaluator=build_lkw_runtime_policy_evaluator() if strict else None,
        accepted_goal_source=accepted_goal_source,
        goal_criterion_recipes=goal_criterion_recipes,
    )
    return LocalWorkspaceHarnessHostRuntimeComposition(
        tenant_binding=resolved_tenant,
        environment=resolved_environment,
        document_store=resolved_document_store,
        runtime=runtime,
        continuation_state_store=resolved_continuation,
        task_checkpoint_store=task_checkpoint_store,
        collaborative_work_repositories=cw_repositories,
    )


__all__ = [
    "LocalWorkspaceHostRuntimeComposition",
    "LocalWorkspaceHarnessHostRuntimeComposition",
    "LocalWorkspaceHostRuntimeAuthorityError",
    "LocalWorkspaceHostTenantBinding",
    "build_local_workspace_harness_host_runtime",
    "build_local_workspace_host_environment",
    "resolve_local_workspace_agent_contract_authority",
    "resolve_local_workspace_host_tenant_binding",
    "resolve_local_workspace_memory_admission_evidence",
]
