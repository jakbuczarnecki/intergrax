# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.nexus.response.final_response_composer import FinalResponseComposer


class FinalResponseLabRootPort:
    """Canonical composition path via FinalResponseComposer (Â§5.30)."""

    def __init__(
        self,
        *,
        empty_response: bool = False,
        force_mismatch: bool = False,
    ) -> None:
        self._empty = empty_response
        self._force_mismatch = force_mismatch
        self.execution_ids: list[str] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        if self._empty:
            return AdasRootExecutionOutcome(
                execution_id=mint_execution_id(),
                final_response="",
                effective_merge_strategy=request.merge_strategy,
                tokens_consumed=1.0,
                monetary_consumed=0.0,
                succeeded=True,
            )
        run_id = "run_0123456789abcdef0123456789abcdef"
        results = [
            AgentExecutionResult(
                agent_id="adas_lab_agent_a",
                run_id=run_id,
                status=AgentExecutionStatus.COMPLETED,
                summary="ADAS_MARKER_A",
            ),
            AgentExecutionResult(
                agent_id="adas_lab_agent_b",
                run_id=run_id,
                status=AgentExecutionStatus.COMPLETED,
                summary="ADAS_MARKER_B",
            ),
        ]
        composer = FinalResponseComposer(merge_strategy=request.merge_strategy)
        final = composer.compose_summary(results)
        execution_id = mint_execution_id()
        self.execution_ids.append(execution_id)
        effective = MergeStrategy.CONCAT if self._force_mismatch else request.merge_strategy
        return AdasRootExecutionOutcome(
            execution_id=execution_id,
            final_response=final,
            effective_merge_strategy=effective,
            tokens_consumed=10.0,
            monetary_consumed=0.01,
            succeeded=True,
        )


@pytest.mark.asyncio
async def test_bridge_returns_composed_response() -> None:
    port = FinalResponseLabRootPort()
    bridge = AdasExperimentBridge(port)
    req = AdasRootExecutionRequest(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_input="lab",
        merge_strategy=MergeStrategy.CONCAT,
        search_run_id="run-1",
        objective_id="obj-1",
        label="candidate",
        admitted_run_budget=RunBudget(max_total_tokens=10_000),
    )
    outcome = await bridge.run_configuration_arm(req)
    assert outcome.succeeded
    assert "ADAS_MARKER_A" in outcome.final_response
    assert "ADAS_MARKER_B" in outcome.final_response
    assert outcome.effective_merge_strategy is MergeStrategy.CONCAT


@pytest.mark.asyncio
async def test_bridge_rejects_configuration_mismatch() -> None:
    port = FinalResponseLabRootPort(force_mismatch=True)
    bridge = AdasExperimentBridge(port)
    req = AdasRootExecutionRequest(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_input="lab",
        merge_strategy=MergeStrategy.LAST_WINS,
        search_run_id="run-1",
        objective_id="obj-1",
        label="baseline",
        admitted_run_budget=RunBudget(max_total_tokens=10_000),
    )
    outcome = await bridge.run_configuration_arm(req)
    assert not outcome.succeeded
    assert outcome.failure_reason == "effective configuration mismatch"
