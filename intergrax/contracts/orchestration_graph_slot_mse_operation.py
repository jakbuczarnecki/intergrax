# © Artur Czarnecki. All rights reserved.

"""Canonical MSE action prefix for orchestration graph slots and legacy bare operation ids (AFS-W3-22-P9).

The enforcement gate compares ``operation_id`` with the side-effect action, so the enforcement
operation id of a graph slot is its action ``orchestration.graph_slot:<operation>``. Before that,
builders passed the bare ``<operation>``; state stored under it (continuations, grants, effect
records) must stay recognisable.
"""

from __future__ import annotations

from typing import Final

from intergrax.contracts.orchestration_tool_invocation_mse_operation import (
    CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID,
)

ORCHESTRATION_GRAPH_SLOT_ACTION_PREFIX: Final = "orchestration.graph_slot"


def graph_slot_bare_operation_id(action: str) -> str | None:
    """Bare slot operation of a graph-slot action, or None when ``action`` is not one."""
    prefix = f"{ORCHESTRATION_GRAPH_SLOT_ACTION_PREFIX}:"
    if not action.startswith(prefix):
        return None
    bare = action[len(prefix) :]
    return bare or None


def legacy_bare_operation_ids(*, operation_id: str, side_effect_action: str | None) -> frozenset[str]:
    """Pre-upgrade operation ids that stood for the current per-tool / per-slot proposal.

    Non-empty only when the current enforcement operation id equals the side-effect action (the
    gate contract) and is a per-tool or per-slot action.
    """
    normalized = operation_id.strip()
    if not normalized or side_effect_action != normalized:
        return frozenset()
    if normalized.startswith(f"{CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID}:"):
        return frozenset({CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID})
    bare = graph_slot_bare_operation_id(normalized)
    if bare is not None:
        return frozenset({bare})
    return frozenset()


__all__ = [
    "ORCHESTRATION_GRAPH_SLOT_ACTION_PREFIX",
    "graph_slot_bare_operation_id",
    "legacy_bare_operation_ids",
]
