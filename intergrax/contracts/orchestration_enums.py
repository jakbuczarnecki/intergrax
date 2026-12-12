# © Artur Czarnecki. All rights reserved.

"""Orchestration profile enums (Phase FLOW)."""

from __future__ import annotations

from enum import Enum


class MergeStrategy(str, Enum):  # noqa: UP042 - keep str() output unchanged
    """Final response composition strategy for multi-agent graph runs."""

    CONCAT = "concat"
    LAST_WINS = "last_wins"
    STRUCTURED_JSON = "structured_json"
    CITATION_PRESERVING = "citation_preserving"


class MultiAgentOrder(str, Enum):  # noqa: UP042 - keep str() output unchanged
    """Deterministic ordering for auto-generated multi-agent plans."""

    REGISTRY = "registry"
    STABLE_ALPHA = "stable_alpha"
    PRIORITY = "priority"


class NexusPlannerKind(str, Enum):  # noqa: UP042
    """Planner selected by an orchestration profile."""

    DEFAULT = "default"
    ENGINE = "engine"


class NexusClassifierKind(str, Enum):  # noqa: UP042
    """Task classifier selected by an orchestration profile."""

    DEFAULT = "default"
    RULES = "rules"
    LLM = "llm"
