# © Artur Czarnecki. All rights reserved.

"""Explicit platform AgentContract of the discovery agent: lifecycle STAGING."""

from __future__ import annotations

from intergrax.agents.authoring.patterns.base import PATTERN_VERSION
from intergrax.contracts.agent_contract_meta import AgentContract, AgentRiskLevel
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_run_enums import CognitivePattern

AGENT_ID = "sfx_discovery"
CAPABILITY = "sfx.discovery.interview"


def build_agent_contract() -> AgentContract:
    return AgentContract(
        id=AGENT_ID,
        name="ScenarioDiscoveryAgent",
        description="Goal-first discovery interview of the Scenario Factory (proposal only, L1).",
        version="0.1.0",
        capabilities=[CAPABILITY],
        skills=[],
        extra_tools=[],
        risk_level=AgentRiskLevel.LOW,
        lifecycle_state=AgentLifecycleState.STAGING,
        production_eligible=False,
        owner_team="platform",
        max_steps=1,
        cognitive_pattern=CognitivePattern.REFLEX,
        pattern_version=PATTERN_VERSION,
    )
