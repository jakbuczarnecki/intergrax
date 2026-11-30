# © Artur Czarnecki. All rights reserved.

"""ADAS integration seam for canonical LAB root execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from intergrax.contracts.execution_identity import validate_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget


@dataclass(frozen=True, slots=True)
class AdasRootExecutionRequest:
    tenant_id: str
    workspace_id: str
    task_input: str
    merge_strategy: MergeStrategy
    search_run_id: str
    objective_id: str
    label: str
    admitted_run_budget: RunBudget


@dataclass(frozen=True, slots=True)
class AdasRootExecutionOutcome:
    execution_id: str
    final_response: str
    effective_merge_strategy: MergeStrategy
    tokens_consumed: float | None
    monetary_consumed: float | None
    succeeded: bool
    failure_reason: str | None = None


class AdasRootExecutionPort(Protocol):
    """Governed harness root execution — not a competing engine."""

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome: ...


class AdasExperimentBridge:
    """Record experiment identity and effective configuration for ADAS."""

    def __init__(self, execution_port: AdasRootExecutionPort) -> None:
        self._port = execution_port

    async def run_configuration_arm(
        self,
        request: AdasRootExecutionRequest,
    ) -> AdasRootExecutionOutcome:
        outcome = await self._port.execute_root(request)
        if outcome.execution_id:
            validate_execution_id(outcome.execution_id)
        if outcome.effective_merge_strategy != request.merge_strategy:
            return AdasRootExecutionOutcome(
                execution_id=outcome.execution_id,
                final_response=outcome.final_response,
                effective_merge_strategy=request.merge_strategy,
                tokens_consumed=outcome.tokens_consumed,
                monetary_consumed=outcome.monetary_consumed,
                succeeded=False,
                failure_reason="effective configuration mismatch",
            )
        return outcome
