# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Execution-owned production composition of the root execution port (AHS-XP-01).

Builds the one canonical engine (``NexusLoop`` under ``HarnessRootTaskExecutionPort`` and
``UnifiedTaskRunner``) per run, applying the effective configuration fields the engine
really takes: ``merge_strategy`` (final response composition) and ``max_parallel_nodes``
(graph executor parallelism limit). Any other field is refused by the port. The runner
attests what it applied by reading it back from the engine it built.
"""

from __future__ import annotations

from collections.abc import Mapping

from intergrax.contracts.admitted_root_governance_identity import AdmittedRootGovernanceIdentity
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.execution.environment_orchestration_materialization import (
    materialize_host_orchestration_backend,
)
from intergrax.runtime.execution.harness_host_orchestration_wiring import (
    orchestration_application_wiring_target_from_materialization,
)
from intergrax.runtime.execution.harness_task_execution_port import (
    build_harness_root_task_execution_port_from_wiring_target,
)
from intergrax.runtime.execution.host_orchestration_loop_init_spec import HostOrchestrationLoopInitSpec
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.planning.nexus_planner_protocol import NexusTaskPlannerProtocol
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.root_execution_port import (
    CanonicalRootExecutionPort,
    RootExecutionAdmission,
    create_production_root_execution_port,
    register_production_runner_factory,
)
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner

MERGE_STRATEGY_FIELD = "merge_strategy"
MAX_PARALLEL_NODES_FIELD = "max_parallel_nodes"
ENGINE_SUPPORTED_FIELDS = frozenset({MERGE_STRATEGY_FIELD, MAX_PARALLEL_NODES_FIELD})


def admitted_governance_identity_for_root_task(task: Task) -> AdmittedRootGovernanceIdentity:
    """Governance identity of the admitted request: tenant, workspace and principal; missing parts fail closed."""
    workspace_id = task.metadata.get("workspace_id")
    return AdmittedRootGovernanceIdentity(
        tenant_id=task.tenant_id,
        workspace_id=workspace_id if isinstance(workspace_id, str) else "",
        principal_id=task.user_id,
    )


class _AttestingRunner(UnifiedTaskRunner):
    """The canonical runner over a freshly built engine; it reports what the engine holds."""

    def __init__(self, loop: NexusLoop, budget: RunBudget, requested: Mapping[str, object]) -> None:
        super().__init__(
            build_harness_root_task_execution_port_from_wiring_target(loop, run_budget=budget),
            admitted_governance_identity_for_task=admitted_governance_identity_for_root_task,
        )
        self._loop = loop
        self._requested = dict(requested)

    @property
    def applied_configuration(self) -> dict[str, object]:
        applied: dict[str, object] = {}
        if MERGE_STRATEGY_FIELD in self._requested:
            applied[MERGE_STRATEGY_FIELD] = self._loop.final_response_merge_strategy.value
        if MAX_PARALLEL_NODES_FIELD in self._requested:
            applied[MAX_PARALLEL_NODES_FIELD] = self._loop.graph_executor.max_parallel_nodes
        return applied


class NexusRootRunnerFactory:
    """Owner runner factory: one engine per run, configured from the effective configuration."""

    supported_configuration_fields = ENGINE_SUPPORTED_FIELDS
    # Tools run through the canonical tool boundary, which refuses and records effects in shadow.
    observes_external_effects = True

    def __init__(
        self,
        registry: AgentRegistry,
        *,
        production_mode: bool = False,
        planner: NexusTaskPlannerProtocol | None = None,
    ) -> None:
        self._registry = registry
        self._production_mode = production_mode
        # Fixed by the composition: not part of the effective configuration. None: the engine default.
        self._planner = planner

    @property
    def production_mode(self) -> bool:
        return self._production_mode

    def __call__(self, budget: RunBudget, configuration: Mapping[str, object]) -> _AttestingRunner:
        merge = (
            MergeStrategy(configuration[MERGE_STRATEGY_FIELD])
            if MERGE_STRATEGY_FIELD in configuration
            else (MergeStrategy.CONCAT)
        )
        max_parallel_nodes = configuration.get(MAX_PARALLEL_NODES_FIELD)
        if max_parallel_nodes is not None and (
            isinstance(max_parallel_nodes, bool) or not isinstance(max_parallel_nodes, int)
        ):
            raise TypeError(f"{MAX_PARALLEL_NODES_FIELD} must be an integer")
        # The one owner materialization builds the engine; no second NexusLoop construction site.
        spec = HostOrchestrationLoopInitSpec(
            max_parallel_nodes=max_parallel_nodes,
            merge_strategy=merge,
            run_budget=budget,
            production_mode=self._production_mode,
            planner=self._planner,
        )
        materialization = materialize_host_orchestration_backend(self._registry, spec)
        loop = orchestration_application_wiring_target_from_materialization(materialization)
        if not isinstance(loop, NexusLoop):
            raise TypeError("the owner materialization must wire a NexusLoop engine")
        return _AttestingRunner(loop, budget, configuration)


def build_production_root_execution_port(
    registry: AgentRegistry,
    *,
    admission: RootExecutionAdmission | None = None,
    production_mode: bool = False,
    planner: NexusTaskPlannerProtocol | None = None,
) -> CanonicalRootExecutionPort:
    """Default production composition: the registered owner factory behind the owner-minted port."""
    factory = register_production_runner_factory(
        NexusRootRunnerFactory(registry, production_mode=production_mode, planner=planner)
    )
    return create_production_root_execution_port(factory, admission=admission)
