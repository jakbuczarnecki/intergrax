# © Artur Czarnecki. All rights reserved.

"""``execution.SandboxRuntime`` over one platform scenario composition."""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.applications._shared.cost_wiring import wire_application_cost
from intergrax.applications._shared.scenario_runtime_baseline import (
    ScenarioExecutionRequest,
    ScenarioRuntimeComposition,
    ScenarioRuntimeExecutionResult,
    execute_scenario_task,
)
from intergrax.contracts.execution_identity import TaskId
from intergrax.contracts.run_budget import RunBudget


@dataclass(frozen=True)
class SandboxRuntimeBinding:
    """Tenant, mode and enforced budget are read from the composition, never declared here."""

    composition: ScenarioRuntimeComposition

    @property
    def tenant_id(self) -> str:
        return self.composition.tenant_id

    @property
    def runtime_mode(self) -> str | None:
        mode = self.composition.runtime_mode
        return None if mode is None else mode.value

    @property
    def enforced_budget(self) -> RunBudget | None:
        return wire_application_cost(self.composition.environment).run_budget

    @property
    def aborts_on_budget(self) -> bool:
        cost = wire_application_cost(self.composition.environment)
        return cost.budget_policy is not None and cost.profile.enforcement_mode == "abort"

    async def execute(self, *, message: str, user_id: str, task_id: TaskId) -> ScenarioRuntimeExecutionResult:
        return await execute_scenario_task(
            self.composition,
            ScenarioExecutionRequest(tenant_id=self.tenant_id, message=message, user_id=user_id, task_id=task_id),
        )
