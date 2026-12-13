# © Artur Czarnecki. All rights reserved.

"""ADAS adapter over the Execution-owned root execution port (AHS-XP-01).

Default production path for ADAS arms: no execution logic lives here, only the mapping
between the ADAS request and outcome and the Execution-owned port.
"""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.task.root_execution_port import (
    CanonicalRootExecutionPort,
    RootExecutionRequest,
    effective_configuration_digest,
)


def adas_effective_configuration(request: AdasRootExecutionRequest) -> dict[str, object]:
    """The candidate configuration an arm binds into its execution identity."""
    return {
        "merge_strategy": request.merge_strategy.value,
        "max_parallel_nodes": request.max_parallel_nodes,
    }


class CanonicalAdasRootExecutionAdapter:
    """AdasRootExecutionPort backed by the Execution-owned canonical port only."""

    dispatches_scenarios = False

    def __init__(self, port: CanonicalRootExecutionPort, *, agent_id: str, user_id: str) -> None:
        if not isinstance(port, CanonicalRootExecutionPort):
            raise TypeError("ADAS production execution requires the Execution-owned CanonicalRootExecutionPort")
        self._port = port
        self._agent_id = agent_id
        self._user_id = user_id

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        configuration = adas_effective_configuration(request)
        outcome = await self._port.execute(
            RootExecutionRequest(
                tenant_id=request.tenant_id,
                user_id=self._user_id,
                agent_id=self._agent_id,
                message=request.task_input,
                effective_configuration=configuration,
                run_budget=request.admitted_run_budget,
                workspace_id=request.workspace_id,
                label=request.label,
            ),
        )
        identity = outcome.identity
        bound = identity.binding_holds() and identity.configuration_digest == effective_configuration_digest(
            configuration,
        )
        succeeded = outcome.succeeded and bound
        reason = outcome.failure_reason
        if outcome.succeeded and not bound:
            reason = "execution identity binding mismatch"
        elif reason is not None and outcome.failure_stage is not None:
            reason = f"{outcome.failure_stage}:{reason}"
        return AdasRootExecutionOutcome(
            # A refused admission never dispatched: no execution exists to reference or reconcile.
            execution_id=identity.execution_id if outcome.dispatched else "",
            final_response=outcome.answer if succeeded else "",
            effective_merge_strategy=request.merge_strategy,
            tokens_consumed=None if outcome.tokens is None else float(outcome.tokens),
            monetary_consumed=outcome.cost,
            succeeded=succeeded,
            failure_reason=reason,
            effective_max_parallel_nodes=request.max_parallel_nodes,
        )


def build_production_experiment_bridge(
    port: CanonicalRootExecutionPort,
    *,
    agent_id: str,
    user_id: str,
) -> AdasExperimentBridge:
    """Default production bridge; a test-owned port is refused."""
    return AdasExperimentBridge(CanonicalAdasRootExecutionAdapter(port, agent_id=agent_id, user_id=user_id))


@dataclass(frozen=True, slots=True)
class AdasProductionExecution:
    """Production execution binding: the Execution-owned port plus the identity ADAS arms run as."""

    port: CanonicalRootExecutionPort
    agent_id: str
    user_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.port, CanonicalRootExecutionPort):
            raise TypeError("production execution requires the Execution-owned CanonicalRootExecutionPort")


def resolve_experiment_bridge(
    experiment_bridge: AdasExperimentBridge | None,
    production_execution: AdasProductionExecution | None,
) -> AdasExperimentBridge:
    """Production execution is the default path; an explicit bridge is the test seam. Neither: fail closed."""
    if experiment_bridge is not None and production_execution is not None:
        raise ValueError("pass either experiment_bridge (tests) or production_execution, not both")
    if production_execution is not None:
        return build_production_experiment_bridge(
            production_execution.port,
            agent_id=production_execution.agent_id,
            user_id=production_execution.user_id,
        )
    if experiment_bridge is None:
        raise ValueError("an execution path is required: production_execution (default) or experiment_bridge (tests)")
    return experiment_bridge
