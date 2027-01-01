# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Environment-profile host task execution materialization (runtime-owned Nexus coupling)."""

from __future__ import annotations

from collections.abc import Callable

from intergrax.agents.persistence.skill_host_wiring import HostSkillCatalogWiring
from intergrax.contracts.admitted_root_governance_identity import (
    AdmittedRootGovernanceIdentity,
)
from intergrax.contracts.application_graph_topology import ApplicationGraphTopology
from intergrax.contracts.execution.execution_terminal_outcome_by_execution_id import (
    ExecutionTerminalOutcomeByExecutionIdStore,
)
from intergrax.contracts.execution_capacity_admission import ExecutionCapacityAdmissionPort
from intergrax.contracts.orchestration_capability_tokens import (
    orchestration_capabilities_from_triggers,
)
from intergrax.contracts.recovery_admission import RecoveryAdmissionPort
from intergrax.contracts.runtime_execution_admission import (
    RootExecutionAuthorityAdmissionPort,
)
from intergrax.runtime.execution._orchestration_backend_access import (
    orchestration_backend_for_execution_engine,
)
from intergrax.runtime.execution.decision_finalization_persistence import (
    DecisionFinalizationPersistence,
)
from intergrax.runtime.execution.effective_profile_revision_admission import (
    EffectiveProfileRevisionAdmissionPort,
)
from intergrax.runtime.execution.environment_orchestration_materialization import (
    EnvironmentOrchestrationMaterialization,
)
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.execution.nexus_host_execution import build_host_task_execution
from intergrax.runtime.task.task import Task

__all__ = ["build_environment_host_task_execution"]


def build_environment_host_task_execution(
    orchestration: EnvironmentOrchestrationMaterialization,
    graph_topology: ApplicationGraphTopology | None,
    *,
    orchestration_triggers: frozenset[str] | None = None,
    pipeline_capability_suffix: str | None = None,
    revision_admission: EffectiveProfileRevisionAdmissionPort,
    root_authority_admission: RootExecutionAuthorityAdmissionPort,
    admit_root_governance_identity: Callable[[Task], AdmittedRootGovernanceIdentity],
    skill_host_wiring: HostSkillCatalogWiring | None = None,
    decision_finalization_persistence: DecisionFinalizationPersistence | None = None,
    recovery_admission: RecoveryAdmissionPort | None = None,
    execution_capacity_admission: ExecutionCapacityAdmissionPort | None = None,
    terminal_outcome_store: ExecutionTerminalOutcomeByExecutionIdStore | None = None,
) -> HostTaskExecution:
    """Build canonical host task execution from EE-owned orchestration materialization."""
    return build_host_task_execution(
        orchestration_backend_for_execution_engine(orchestration),
        orchestration_triggers=(
            orchestration_triggers
            if orchestration_triggers is not None
            else orchestration_capabilities_from_triggers(
                graph_topology.trigger_capabilities if graph_topology is not None else None,
            )
        ),
        pipeline_capability_suffix=(
            pipeline_capability_suffix
            if pipeline_capability_suffix is not None
            else (graph_topology.pipeline_capability_suffix if graph_topology is not None else ".pipeline")
        ),
        revision_admission=revision_admission,
        root_authority_admission=root_authority_admission,
        admit_root_governance_identity=admit_root_governance_identity,
        skill_host_wiring=skill_host_wiring,
        decision_finalization_persistence=decision_finalization_persistence,
        recovery_admission=recovery_admission,
        execution_capacity_admission=execution_capacity_admission,
        terminal_outcome_store=terminal_outcome_store,
    )
