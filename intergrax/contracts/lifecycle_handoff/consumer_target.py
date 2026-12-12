# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Neutral handoff consumer target shared by marketplace and domain contracts."""

from __future__ import annotations

from enum import StrEnum


class CapabilityHandoffConsumerTarget(StrEnum):
    """Downstream bounded context — not an execution grant."""

    AGENT_DOMAIN = "agent_domain"
    TOOL_DOMAIN = "tool_domain"
    SKILL_DOMAIN = "skill_domain"


__all__ = ["CapabilityHandoffConsumerTarget"]
