# © Artur Czarnecki. All rights reserved.

"""Type-keyed Tier-3 agent factories for the legal application."""

from __future__ import annotations

from intergrax.agents.agent_contract import Agent
from intergrax.applications.contracts.factory import AgentFactory

from legal.legal_agent import LegalAgent
from legal_application.host.agent_factories import build_legal_agent_from_context
from legal_application.host.settings import LegalBackendSettings

LEGAL_AGENT_BUILDERS: dict[type[Agent], AgentFactory[LegalBackendSettings]] = {
    LegalAgent: build_legal_agent_from_context,
}

__all__ = ["LEGAL_AGENT_BUILDERS"]
