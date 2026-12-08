# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

from pydantic import BaseModel

from intergrax.tools.execution_models import ToolExecutionResult
from intergrax.utils import attribute_access

if TYPE_CHECKING:
    from intergrax.runtime.background_execution.bootstrap import BackgroundExecutionIdentity

BACKGROUND_TASK_DECLARES_EXTERNAL_SIDE_EFFECTS = "__intergrax_background_declares_external_side_effects__"
BACKGROUND_TASK_EXTERNAL_EFFECTS_VIA_RUNTIME_TOOL_INVOKER = (
    "__intergrax_background_external_effects_via_runtime_tool_invoker__"
)


class _ExternalEffectMarkedHandler(Protocol):
    """Marker attributes named by the two ``BACKGROUND_TASK_*`` constants."""

    __intergrax_background_declares_external_side_effects__: bool
    __intergrax_background_external_effects_via_runtime_tool_invoker__: bool


def mark_background_task_declares_external_side_effects[HandlerT](handler: HandlerT) -> HandlerT:
    """The handler mutates systems outside the platform's own state."""
    marked = cast(_ExternalEffectMarkedHandler, handler)
    marked.__intergrax_background_declares_external_side_effects__ = True
    return handler


def mark_background_task_without_external_side_effects[HandlerT](handler: HandlerT) -> HandlerT:
    """The handler mutates only the platform's own state; running it again repeats no external effect."""
    marked = cast(_ExternalEffectMarkedHandler, handler)
    marked.__intergrax_background_declares_external_side_effects__ = False
    return handler


def mark_background_task_external_effects_via_runtime_tool_invoker[HandlerT](handler: HandlerT) -> HandlerT:
    marked = cast(_ExternalEffectMarkedHandler, handler)
    marked.__intergrax_background_external_effects_via_runtime_tool_invoker__ = True
    return handler


def background_task_handler_declares_external_side_effects(handler: object) -> bool:
    """True unless the handler explicitly declared that it causes no external effect."""
    return attribute_access.optional(handler, BACKGROUND_TASK_DECLARES_EXTERNAL_SIDE_EFFECTS, None) is not False


def assert_background_task_external_effects_use_runtime_tool_invoker(handler: object) -> None:
    declared = attribute_access.optional(handler, BACKGROUND_TASK_DECLARES_EXTERNAL_SIDE_EFFECTS, None)
    if declared is None:
        raise ValueError(
            "Background logical task handlers must declare whether they cause external side effects.",
        )
    if declared and not attribute_access.optional(
        handler, BACKGROUND_TASK_EXTERNAL_EFFECTS_VIA_RUNTIME_TOOL_INVOKER, False
    ):
        raise ValueError(
            "Background logical tasks that declare external side effects must route "
            "provider mutations through RuntimeToolInvoker.",
        )


class BackgroundTaskHandler(Protocol):
    """Canonical handler contract for supported background logical tasks."""

    def __call__(
        self,
        *,
        tenant_id: str,
        run_id: str,
        payload: bytes,
        idempotency_key: str | None,
        execution_identity: BackgroundExecutionIdentity,
    ) -> ToolExecutionResult[BaseModel]: ...


class TaskExecutionRegistry:
    """
    Registry for logical task handlers executed by worker.

    Maps logical task names to canonical BackgroundTaskHandler callables.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, BackgroundTaskHandler] = {}

    def register(
        self,
        task_name: str,
        handler: BackgroundTaskHandler,
    ) -> None:
        assert_background_task_external_effects_use_runtime_tool_invoker(handler)
        if task_name in self._handlers:
            raise ValueError(f"Task '{task_name}' is already registered.")

        self._handlers[task_name] = handler

    def get_handler(
        self,
        task_name: str,
    ) -> BackgroundTaskHandler:
        if task_name not in self._handlers:
            raise ValueError(f"Task '{task_name}' is not registered.")

        return self._handlers[task_name]

    def unregister(self, task_name: str) -> bool:
        """Remove a task handler and report whether it was registered."""
        return self._handlers.pop(task_name, None) is not None
