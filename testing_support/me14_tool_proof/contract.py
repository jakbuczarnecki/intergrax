# © Artur Czarnecki. All rights reserved.

"""Declarative contract of the ME-14 tool proof agent."""

from __future__ import annotations

from intergrax.contracts.agent_contract_meta import AgentContract, AgentRiskLevel
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState

from testing_support.canonical_me14_echo_tool import ME14_TOOL_LOGICAL_ID

ME14_PROOF_AGENT_ID = "me14_tool_proof"
ME14_PROOF_CAPABILITY = "me14.tool.invoke"


def build_agent_contract() -> AgentContract:
    return AgentContract(
        id=ME14_PROOF_AGENT_ID,
        name="ME-14 Tool Proof Agent",
        description="Invokes activated marketplace tool via UAEP",
        version="0.1.0",
        capabilities=[ME14_PROOF_CAPABILITY],
        skills=[],
        extra_tools=[],
        allowed_tools=[ME14_TOOL_LOGICAL_ID],
        risk_level=AgentRiskLevel.LOW,
        lifecycle_state=AgentLifecycleState.PRODUCTION,
        production_eligible=True,
        owner_team="platform",
        owner_contact="harness@intergrax",
        on_call_contact="harness@intergrax",
        runbook_ref="docs/project/architecture/TOOLS.md",
        modality_profile_id="me14.tool_proof",
        input_schema={"type": "object", "properties": {"message": {"type": "string"}}},
        output_schema={"type": "object", "properties": {"answer": {"type": "string"}}},
        validation_rules=["structured_output"],
        failure_modes=["tool_invoke_failed"],
        max_steps=1,
    )
