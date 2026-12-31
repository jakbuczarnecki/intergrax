# © Artur Czarnecki. All rights reserved.

"""Declarative contract of the baseline agent; the host resolves it before the agent is built."""

from __future__ import annotations

from benchmarks.intelligence_x.harness.tools import tool_id
from benchmarks.intelligence_x.vocabulary import ToolName
from intergrax.contracts.agent_contract_meta import AgentContract, AgentRiskLevel
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState

AGENT_ID = "ixbench_baseline"
CAPABILITY = "ixbench.baseline"


def build_agent_contract() -> AgentContract:
    """The widest contract of the fixture; one task narrows ``allowed_tools`` to its own."""
    return AgentContract(
        id=AGENT_ID,
        name="INTELLIGENCE-X baseline agent",
        description="Benchmark reference loop over catalog sandbox tools",
        version="0.1.0",
        capabilities=[CAPABILITY],
        skills=[],
        extra_tools=[],
        allowed_tools=[tool_id(t) for t in ToolName],
        risk_level=AgentRiskLevel.LOW,
        lifecycle_state=AgentLifecycleState.DEVELOPMENT,
        production_eligible=False,
        owner_team="qualification",
        owner_contact="qualification@intergrax",
        on_call_contact="qualification@intergrax",
        runbook_ref="docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_BASELINE_RUNNER.md",
        input_schema={"type": "object"},
        output_schema={"type": "object"},
        validation_rules=["structured_output"],
        failure_modes=["tool_invoke_failed"],
        max_steps=1,
    )
