# © Artur Czarnecki. All rights reserved.

"""ADAS adapter over the Execution-owned root execution port (AHS-XP-01).

Default production path for ADAS arms: no execution logic lives here, only the mapping
between the ADAS request and outcome and the Execution-owned port.

An arm over a multi-task dataset is one Execution-owned root execution per scenario, each with its own
nonce, run id and the same configuration digest (AHS-W7-02). Scenarios run one after another and
none is child work of another. The arm grant is split over the scenarios. The arm fails when any of
its root executions fails; all scenarios are still dispatched, so every arm of a search spends the
same number of executions and no arm is scored on a partial dataset.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

from intergrax.contracts.execution_identity import validate_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
    AdasScenarioResult,
)
from intergrax.runtime.task.root_execution_port import (
    BUDGET_ENFORCEMENT_ABORT,
    CanonicalRootExecutionPort,
    RootExecutionOutcome,
    RootExecutionRequest,
    effective_configuration_digest,
    is_production_root_execution_port,
)

_DEADLINE_REFUSAL = "admission_rejected_deadline"


def adas_effective_configuration(request: AdasRootExecutionRequest) -> dict[str, object]:
    """The candidate configuration an arm binds into its execution identity."""
    configuration: dict[str, object] = {"merge_strategy": request.merge_strategy.value}
    if request.max_parallel_nodes is not None:
        # An unset limit is the engine default and is not a field to apply.
        configuration["max_parallel_nodes"] = request.max_parallel_nodes
    return configuration


class CanonicalAdasRootExecutionAdapter:
    """AdasRootExecutionPort backed by the Execution-owned canonical port only."""

    dispatches_scenarios = True
    one_root_per_scenario = True

    def __init__(
        self,
        port: CanonicalRootExecutionPort,
        *,
        agent_id: str,
        user_id: str,
        per_call_token_ceiling: int | None = None,
    ) -> None:
        if not is_production_root_execution_port(port):
            raise TypeError("ADAS production execution requires a port minted by the Execution owner")
        self._port = port
        self._agent_id = agent_id
        self._user_id = user_id
        # Worst-case tokens of one model call. None: the grant left at the moment of the call, so
        # an arm may make several calls and each one is still bounded by what is left.
        self._per_call_token_ceiling = per_call_token_ceiling

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        if not request.scenario_inputs:
            return await self._execute_one(request)
        return await self._execute_scenarios(request)

    async def _execute_scenarios(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        budget = _split_budget(request, len(request.scenario_inputs))
        results: list[AdasScenarioResult] = []
        failures: list[str] = []
        applied_merge = request.merge_strategy
        applied_width = request.max_parallel_nodes
        for scenario in request.scenario_inputs:
            if request.deadline_at is not None and request.clock is not None:
                # Recomputed per scenario: the grant of the arm holds the time left before its first one.
                remaining = (request.deadline_at - request.clock()).total_seconds()
                if remaining <= 0:
                    # Never dispatched: nothing was spent, which is not the same as unknown.
                    results.append(
                        AdasScenarioResult(
                            scenario.scenario_id, "", tokens=0, cost=0.0, succeeded=False, dispatched=False
                        )
                    )
                    failures.append(f"{scenario.scenario_id}: {_DEADLINE_REFUSAL}")
                    continue
                budget = replace(budget, max_wall_time_seconds=remaining)
            started = time.perf_counter()
            try:
                outcome = await self._execute_one(
                    replace(request, task_input=scenario.task_input, admitted_run_budget=budget, scenario_inputs=())
                )
            except Exception as exc:
                # Only the exception type is evidence. Nothing is known about what was spent.
                results.append(AdasScenarioResult(scenario.scenario_id, "", succeeded=False))
                failures.append(f"{scenario.scenario_id}: {type(exc).__name__}")
                continue
            latency_ms = (time.perf_counter() - started) * 1000.0
            tokens = outcome.tokens_consumed
            results.append(
                AdasScenarioResult(
                    scenario_id=scenario.scenario_id,
                    final_response=outcome.final_response,
                    tokens=None if tokens is None else int(tokens),
                    cost=outcome.monetary_consumed,
                    latency_ms=latency_ms,
                    execution_id=outcome.execution_id,
                    succeeded=outcome.succeeded,
                    monetary_upper_bound=outcome.monetary_upper_bound,
                )
            )
            if not outcome.succeeded:
                failures.append(f"{scenario.scenario_id}: {outcome.failure_reason or 'unknown'}")
            # The first observed deviation stays on the arm; the bridge fails the arm on it.
            if outcome.effective_merge_strategy != request.merge_strategy and applied_merge == request.merge_strategy:
                applied_merge = outcome.effective_merge_strategy
            if (
                outcome.effective_max_parallel_nodes != request.max_parallel_nodes
                and applied_width == request.max_parallel_nodes
            ):
                applied_width = outcome.effective_max_parallel_nodes
        ids = tuple(item.execution_id for item in results if item.execution_id)
        return AdasRootExecutionOutcome(
            execution_id=_arm_execution_id(ids) if ids else "",
            # An arm over scenarios has no single answer; the outputs are per scenario.
            final_response="",
            effective_merge_strategy=applied_merge,
            effective_max_parallel_nodes=applied_width,
            tokens_consumed=_total(tuple(None if item.tokens is None else float(item.tokens) for item in results)),
            monetary_consumed=_total(tuple(item.cost for item in results)),
            monetary_upper_bound=_total(
                tuple(item.cost if item.cost is not None else item.monetary_upper_bound for item in results)
            )
            if _total(tuple(item.cost for item in results)) is None
            else None,
            succeeded=not failures,
            failure_reason="; ".join(failures) or None,
            scenario_outputs=tuple(results),
        )

    async def _execute_one(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        configuration = adas_effective_configuration(request)
        grant_tokens = request.admitted_run_budget.max_total_tokens
        ceiling = None
        if grant_tokens is not None and self._per_call_token_ceiling is not None:
            ceiling = min(grant_tokens, self._per_call_token_ceiling)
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
                # An ADAS arm always runs under the hard per-call bound and ABORT.
                per_call_token_ceiling=ceiling,
                budget_enforcement=BUDGET_ENFORCEMENT_ABORT,
                priced_routes=request.priced_routes,
                call_parallelism=request.max_parallel_nodes,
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
        # Effective configuration is what the runner attested; a failed arm that never applied
        # anything falls back to the request so the stage-specific failure reason survives.
        applied = outcome.applied_configuration
        applied_strategy = applied.get("merge_strategy")
        if applied_strategy is not None:
            effective_strategy = MergeStrategy(str(applied_strategy))
            effective_parallel = applied.get("max_parallel_nodes")
        else:
            effective_strategy = request.merge_strategy
            effective_parallel = request.max_parallel_nodes
        return AdasRootExecutionOutcome(
            # A refused admission never dispatched: no execution exists to reference or reconcile.
            execution_id=identity.execution_id if outcome.dispatched else "",
            final_response=outcome.answer if succeeded else "",
            effective_merge_strategy=effective_strategy,
            tokens_consumed=None if outcome.tokens is None else float(outcome.tokens),
            monetary_consumed=_measured_cost(outcome),
            monetary_upper_bound=None if succeeded else _cost_upper_bound(outcome, request),
            succeeded=succeeded,
            failure_reason=reason,
            effective_max_parallel_nodes=effective_parallel,
        )


def _split_budget(request: AdasRootExecutionRequest, count: int) -> RunBudget:
    """One scenario's share of the arm grant; the shares never add up to more than the grant."""
    budget = request.admitted_run_budget
    tokens = budget.max_total_tokens
    if tokens is None:
        return budget  # unbounded stays unbounded, and the port's admission refuses it
    return replace(budget, max_total_tokens=int(tokens) // count)


def _arm_execution_id(scenario_execution_ids: Sequence[str]) -> str:
    """The arm's own identity, derived from all its executions; never one scenario's id."""
    seed = "adas-arm:" + ",".join(scenario_execution_ids)
    return validate_execution_id(f"exec_{hashlib.sha256(seed.encode()).hexdigest()[:32]}")


def _total(values: tuple[float | None, ...]) -> float | None:
    """Sum of measured amounts; one unknown amount makes the total unknown."""
    known = tuple(value for value in values if value is not None)
    return math.fsum(known) if values and len(known) == len(values) else None


def _measured_cost(outcome: RootExecutionOutcome) -> float | None:
    """The measured cost; unknown stays None. An arm that never dispatched cost exactly nothing."""
    if outcome.cost is not None:
        return outcome.cost
    return 0.0 if (not outcome.dispatched and outcome.tokens == 0) else None


def _cost_upper_bound(outcome: RootExecutionOutcome, request: AdasRootExecutionRequest) -> float | None:
    """For a failed or refused arm without a measured cost: the tokens charged at the highest price.

    Only a labelled bound: the highest known cost per token of the declared routes times the tokens
    the canonical ledger charged. Without a declared price, or without known tokens, it is None.
    """
    per_token = request.max_cost_per_token
    if outcome.cost is not None or outcome.tokens is None or per_token is None:
        return None
    return float(outcome.tokens) * per_token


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
        if not is_production_root_execution_port(self.port):
            raise TypeError("production execution requires a port minted by the Execution owner")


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
