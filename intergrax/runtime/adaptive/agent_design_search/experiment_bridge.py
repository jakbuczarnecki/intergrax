# © Artur Czarnecki. All rights reserved.

"""ADAS integration seam for canonical LAB root execution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Protocol, runtime_checkable

from intergrax.contracts.execution_identity import validate_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget


@dataclass(frozen=True, slots=True)
class AdasScenarioDispatch:
    """One scenario input an arm runs as its own root execution."""

    scenario_id: str
    task_input: str


@dataclass(frozen=True, slots=True)
class AdasScenarioResult:
    """Output of one scenario; each measurement is None when the port did not measure it."""

    scenario_id: str
    final_response: str
    tokens: int | None = None
    cost: float | None = None
    latency_ms: float | None = None
    # The root execution that ran this scenario; empty when it was refused before dispatch.
    execution_id: str = ""
    succeeded: bool = True
    # Upper bound of the cost of a failed scenario with known tokens and no measured cost.
    monetary_upper_bound: float | None = None
    # False when the arm refused the scenario before dispatch (deadline): nothing was spent.
    dispatched: bool = True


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
    # Empty: the root executes ``task_input``. Otherwise it executes these inputs instead.
    scenario_inputs: tuple[AdasScenarioDispatch, ...] = ()
    # W2 admitted surface; None leaves the composition default.
    max_parallel_nodes: int | None = None
    # Digest of the model settings the arm runs with; every arm of one search must carry the same one.
    model_settings_digest: str | None = None
    # Declared priced routes (provider slug, model id) the arm may use, and the highest cost one token of
    # them can incur; both come from the search's cost bound. None: not declared (no route check).
    priced_routes: tuple[tuple[str, str], ...] | None = None
    max_cost_per_token: float | None = None
    # Set on a validation or repeat run: the label of the arm it measures again. Such a run takes an
    # execution and its share of the budget, never a candidate slot.
    evidence_of: str | None = None
    # Dataset partition the arm runs ("tuning" or "validation"); inputs are comparable per partition.
    partition: str = "tuning"
    # The search's absolute deadline and its clock; each scenario gets the time left when it starts and
    # none starts after the deadline. None: only the arm's wall-time grant applies.
    deadline_at: datetime | None = None
    clock: Callable[[], datetime] | None = None


@dataclass(frozen=True, slots=True)
class AdasRootExecutionOutcome:
    execution_id: str
    final_response: str
    effective_merge_strategy: MergeStrategy
    tokens_consumed: float | None
    monetary_consumed: float | None
    succeeded: bool
    failure_reason: str | None = None
    scenario_outputs: tuple[AdasScenarioResult, ...] = ()
    effective_max_parallel_nodes: int | None = None
    # Upper bound of the cost of an arm that failed with known tokens but no measured cost: the tokens
    # charged times the highest declared price. It is a bound, never a measurement; ``monetary_consumed``
    # stays None for such an arm.
    monetary_upper_bound: float | None = None

    @property
    def root_execution_ids(self) -> tuple[str, ...]:
        """Every root execution behind the arm: one per scenario, else the arm's own execution."""
        ids = tuple(item.execution_id for item in self.scenario_outputs if item.execution_id)
        if ids:
            return ids
        return (self.execution_id,) if self.execution_id else ()


class AdasRootExecutionPort(Protocol):
    """Governed harness root execution — not a competing engine.

    A port that runs ``scenario_inputs`` declares ``dispatches_scenarios = True``. One that runs each
    scenario as its own root execution also declares ``one_root_per_scenario = True``, so a caller that
    cannot count several root executions per arm refuses it.
    """

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome: ...


@runtime_checkable
class AdasScenarioDispatchingPort(Protocol):
    """Marker of a root execution port that runs ``scenario_inputs``."""

    dispatches_scenarios: bool


@runtime_checkable
class AdasPerScenarioRootPort(Protocol):
    """Marker of a port whose arm over N scenarios is N root executions."""

    one_root_per_scenario: bool


class AdasExperimentBridge:
    """Record experiment identity and effective configuration for ADAS."""

    def __init__(self, execution_port: AdasRootExecutionPort) -> None:
        self._port = execution_port

    @property
    def dispatches_scenarios(self) -> bool:
        return isinstance(self._port, AdasScenarioDispatchingPort) and self._port.dispatches_scenarios is True

    @property
    def one_root_per_scenario(self) -> bool:
        return isinstance(self._port, AdasPerScenarioRootPort) and self._port.one_root_per_scenario is True

    async def run_configuration_arm(
        self,
        request: AdasRootExecutionRequest,
    ) -> AdasRootExecutionOutcome:
        outcome = await self._port.execute_root(request)
        if outcome.execution_id:
            validate_execution_id(outcome.execution_id)
        for scenario in outcome.scenario_outputs:
            if scenario.execution_id:
                validate_execution_id(scenario.execution_id)
        if (
            outcome.effective_merge_strategy != request.merge_strategy
            or outcome.effective_max_parallel_nodes != request.max_parallel_nodes
        ):
            # The observed strategy stays on the outcome; it is never replaced with the requested one.
            return replace(outcome, succeeded=False, failure_reason="effective configuration mismatch")
        if outcome.succeeded and sorted(item.scenario_id for item in outcome.scenario_outputs) != sorted(
            item.scenario_id for item in request.scenario_inputs
        ):
            return replace(outcome, succeeded=False, failure_reason="scenario outputs incomplete")
        return outcome
