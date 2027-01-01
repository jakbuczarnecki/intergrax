# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Tool planning contract for ToolsStep (Phase Q+-L.2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from intergrax.llm.messages import ChatMessage
from intergrax.runtime.nexus.tools.native_planner_action_context import (
    NativePlannerProtocolConfig,
    NativePlannerRound,
)
from intergrax.runtime.nexus.tools.tool_planning_policy import NativeToolChoice
from intergrax.tools.core.tool_plan_decision import ToolPlanDecision


@runtime_checkable
class ToolPlannerProtocol(Protocol):
    """Plans catalog tool calls; execution stays in :class:`RuntimeToolInvoker`."""

    def plan_tools(
        self,
        input_data: str | list[ChatMessage],
        context: Any | None = None,
        *,
        run_id: str,
        allowed_tool_ids: Sequence[str] | None = None,
        tool_choice: NativeToolChoice | None = None,
    ) -> ToolPlanDecision: ...


@runtime_checkable
class IterativeToolPlannerProtocol(ToolPlannerProtocol, Protocol):
    """Planner capable of native iterative tool rounds (bounded ReAct)."""

    def plan_native_round(
        self,
        messages: list[ChatMessage],
        *,
        allowed_tool_ids: Sequence[str] | None = None,
        run_id: str,
        tool_choice: NativeToolChoice | None = None,
        protocol_config: NativePlannerProtocolConfig | None = None,
    ) -> NativePlannerRound: ...
