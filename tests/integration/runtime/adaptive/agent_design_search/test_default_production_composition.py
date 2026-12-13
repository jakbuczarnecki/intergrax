# © Artur Czarnecki. All rights reserved.

"""AHS-XP-01: the default production composition runs baseline and candidate end to end."""

from __future__ import annotations

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    AdasProductionExecution,
    build_production_experiment_bridge,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionRequest
from intergrax.runtime.execution.root_execution_production_composition import (
    ENGINE_SUPPORTED_FIELDS,
    NexusRootRunnerFactory,
    build_production_root_execution_port,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.root_execution_port import (
    STAGE_ADMISSION,
    RootExecutionRequest,
    is_production_root_execution_port,
)

from echo.echo_agent import EchoAgent


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    return registry


def _request(strategy: MergeStrategy, label: str, parallel: int | None) -> AdasRootExecutionRequest:
    return AdasRootExecutionRequest(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_input="hello",
        merge_strategy=strategy,
        search_run_id="search-1",
        objective_id="obj-1",
        label=label,
        admitted_run_budget=RunBudget(max_total_tokens=5_000),
        max_parallel_nodes=parallel,
    )


@pytest.mark.asyncio
async def test_baseline_and_candidate_run_end_to_end_with_their_configuration_applied() -> None:
    port = build_production_root_execution_port(_registry())
    assert is_production_root_execution_port(port)
    AdasProductionExecution(port, agent_id="echo", user_id="user-1")
    bridge = build_production_experiment_bridge(port, agent_id="echo", user_id="user-1")
    baseline = await bridge.run_configuration_arm(_request(MergeStrategy.LAST_WINS, "baseline", None))
    candidate = await bridge.run_configuration_arm(_request(MergeStrategy.CONCAT, "candidate", 2))
    assert baseline.succeeded and candidate.succeeded, (baseline.failure_reason, candidate.failure_reason)
    assert baseline.final_response == candidate.final_response == "echo: hello"
    assert baseline.execution_id != candidate.execution_id
    # Applied configuration is read back from the engine each arm ran on.
    assert (baseline.effective_merge_strategy, baseline.effective_max_parallel_nodes) == (MergeStrategy.LAST_WINS, None)
    assert (candidate.effective_merge_strategy, candidate.effective_max_parallel_nodes) == (MergeStrategy.CONCAT, 2)


def test_the_engine_is_built_with_the_requested_fields() -> None:
    factory = NexusRootRunnerFactory(_registry())
    assert factory.supported_configuration_fields == ENGINE_SUPPORTED_FIELDS
    runner = factory(RunBudget(max_total_tokens=100), {"merge_strategy": "last_wins", "max_parallel_nodes": 3})
    loop = runner._loop
    # Drift guard: the attestation must equal what the engine reports through its public accessors.
    assert loop.graph_executor.max_parallel_nodes == 3
    assert loop.final_response_merge_strategy is MergeStrategy.LAST_WINS
    assert runner.applied_configuration == {"merge_strategy": "last_wins", "max_parallel_nodes": 3}


@pytest.mark.asyncio
async def test_a_field_the_engine_cannot_apply_is_refused_on_the_default_composition() -> None:
    port = build_production_root_execution_port(_registry())
    outcome = await port.execute(
        RootExecutionRequest(
            tenant_id="t",
            user_id="u",
            agent_id="echo",
            message="hello",
            effective_configuration={"merge_strategy": "concat", "temperature": 0.2},
            run_budget=RunBudget(max_total_tokens=100),
            workspace_id="ws",
        )
    )
    assert not outcome.succeeded and not outcome.dispatched
    assert (outcome.failure_stage, outcome.failure_reason) == (STAGE_ADMISSION, "configuration_unsupported:temperature")
