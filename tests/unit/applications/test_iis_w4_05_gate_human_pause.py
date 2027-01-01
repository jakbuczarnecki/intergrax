# © Artur Czarnecki. All rights reserved.

"""A graph-final Decision gate that ends at a human pauses a host run instead of failing it."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.harness_host_composition import resolve_harness_host_plugin_bootstrap_target
from intergrax.applications.contracts.manifest import AgentBinding
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, HumanRequest
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.decision_flow import CanonicalDecisionFlowGate
from intergrax.runtime.task.task import TaskResult, TaskState
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent
from tests.unit.applications.test_iis_w4_05_host_council import _HostRunAdapter, _pipeline_task, _planned_host
from tests.unit.runtime.nexus.orchestration._decision_revision_stages import (
    ChallengedStage,
    RecordingHumanReviewPort,
)
from tests.unit.runtime.nexus.orchestration.test_graph_runner_decision_revision_loop import (
    _ChallengeUntilRevised,
    _gate,
)

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _AsksOnRevisionAgent(UaepPipelineStubAgent, EchoAgent):
    """Echo roster agent that completes its first run and asks a human on the revision run."""

    def __init__(self) -> None:
        super().__init__(agent_id="echo", capability="echo.basic")
        self.decisions = 0

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        self.decisions += 1
        if self.decisions == 1:
            return super().decide_after_step(step, output, ctx)
        return AgentDecision(
            type=AgentDecisionType.REQUEST_HUMAN,
            reason="revision needs a person",
            human_request=HumanRequest(request_id="hr_revision_1", prompt="Which fix?", options=["a", "b"]),
        )


async def _run_gated(tmp_path: Path, gate: CanonicalDecisionFlowGate, agent: UaepPipelineStubAgent) -> TaskResult:
    # No host configuration composes a pausing gate, so it is attached on the host's public plugin target.
    runtime = _planned_host(
        tmp_path,
        _HostRunAdapter(architect="", other="", steps=(("echo", "echo.basic"),), group=None),
        bindings=(
            AgentBinding.mount(
                EchoAgent,
                contract_id="echo",
                capabilities=["echo.basic"],
                factory=lambda _context, _binding: agent,
            ),
        ),
    )
    try:
        resolve_harness_host_plugin_bootstrap_target(runtime).apply_decision_flow_gate(gate)
        return await runtime.execution.execute(_pipeline_task())
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_exhausted_revisions_that_ask_for_a_human_pause_the_run(tmp_path: Path) -> None:
    port = RecordingHumanReviewPort()

    result = await _run_gated(
        tmp_path,
        _gate(ChallengedStage(kind="test.stage"), max_revisions=0, human_port=port),
        _AsksOnRevisionAgent(),
    )

    assert port.pending is not None
    assert result.state is TaskState.WAITING_FOR_HUMAN
    assert result.execution_result is not None and result.execution_result.human_request is not None
    assert result.execution_result.human_request.request_id == str(port.pending.request.request_id)


@pytest.mark.asyncio
async def test_a_revision_run_that_asks_for_a_human_pauses_the_run(tmp_path: Path) -> None:
    agent = _AsksOnRevisionAgent()

    result = await _run_gated(tmp_path, _gate(_ChallengeUntilRevised(), max_revisions=1), agent)

    assert agent.decisions == 2
    assert result.state is TaskState.WAITING_FOR_HUMAN
    assert result.execution_result is not None and result.execution_result.human_request is not None
    assert result.execution_result.human_request.options == ["a", "b"]
