# © Artur Czarnecki. All rights reserved.

"""Budget reaction hook protocol (architecture §25.5.3 · ACP-TOK-3)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from intergrax.contracts.structured_json_value import JsonObject


@runtime_checkable
class BudgetReactionHook(Protocol):
    """Optional Tier-3 host callback for budget threshold / exceed events."""

    async def on_budget_threshold(self, payload: JsonObject) -> None: ...

    async def on_budget_exceeded(self, payload: JsonObject) -> None: ...


@runtime_checkable
class CustomBudgetReactionHook(Protocol):
    """Host callback for ``BudgetExceededReaction.CUSTOM_HOOK`` (non-standard hook surface)."""

    async def on_custom_budget_hook(self, hook_id: str, payload: JsonObject) -> None: ...
