# © Artur Czarnecki. All rights reserved.

"""Lab mock agents answer capability routing from the canonical task envelope."""

from __future__ import annotations

import pytest
from intergrax.contracts.task_envelope import task_envelope_for_capability_routing

from lab.mock_agents import (
    ComposerMockAgent,
    DocumentMockAgent,
    ResearchMockAgent,
    ValidatorMockAgent,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("agent_type", "agent_id", "capability"),
    [
        (ResearchMockAgent, "research_mock", "lab.research_mock"),
        (DocumentMockAgent, "document_mock", "lab.document_mock"),
        (ValidatorMockAgent, "validator_mock", "lab.validator_mock"),
        (ComposerMockAgent, "composer_mock", "lab.composer_mock"),
    ],
)
def test_lab_mock_agent_routes_on_envelope_capability(agent_type, agent_id: str, capability: str) -> None:
    agent = agent_type()

    own = agent.can_handle(task_envelope_for_capability_routing(capability=capability))
    unrouted = agent.can_handle(task_envelope_for_capability_routing())
    foreign = agent.can_handle(task_envelope_for_capability_routing(capability="lab.other"))

    assert own.matched and own.agent_id == agent_id and own.matched_capabilities == [capability]
    assert unrouted.matched
    assert not foreign.matched
