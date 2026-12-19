# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Catalog-backed tool planner (Phase Q+-L.2, T-Ops.5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.prompts.registry.yaml_registry import YamlPromptRegistry
from intergrax.runtime.nexus.tools.native_planner_action_context import (
    NativePlannerProtocolConfig,
    NativePlannerRound,
)
from intergrax.runtime.nexus.tools.tool_planner_trackable import ToolPlannerTrackable
from intergrax.runtime.nexus.tools.tool_planning_policy import NativeToolChoice
from intergrax.runtime.nexus.tools.tool_planning_service import ToolPlanningService
from intergrax.tools.core.tool_plan_decision import ToolPlanDecision
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.registry.factory import build_registry_from_profile
from intergrax.tools.registry.profile import ToolProfile
from intergrax.tools.registry.wiring import ToolWiringContext


@dataclass
class CatalogToolPlanner(ToolPlannerTrackable):
    """
    Tier-1 catalog planner implementing :class:`ToolPlannerProtocol`.

    Uses :class:`~intergrax.runtime.nexus.tools.tool_planning_service.ToolPlanningService`.
    """

    _service: ToolPlanningService

    @property
    def llm(self) -> LLMAdapter:
        return self._service.llm

    def attach_routing_runtime_config(self, config: object) -> None:
        """Wire live routing snapshot refresh before planner LLM calls."""
        self._service.attach_routing_runtime_config(config)

    @classmethod
    def from_registry(
        cls,
        *,
        llm: LLMAdapter,
        registry: ToolRegistry,
        prompt_registry: YamlPromptRegistry | None = None,
        prompt_catalog_path: str | None = None,
        planner_prompt_id: str = "tools_agent_planner",
        investigation_prompt_id: str = "tools_investigation_policy",
    ) -> CatalogToolPlanner:
        from intergrax.runtime.nexus.tools.tool_planning_config import (
            ToolPlanningConfig,
        )

        config = ToolPlanningConfig.default(
            planner_prompt_id=planner_prompt_id,
            investigation_prompt_id=investigation_prompt_id,
            registry=prompt_registry,
            catalog_path=prompt_catalog_path,
        )
        return cls(_service=ToolPlanningService(llm=llm, tools=registry, config=config))

    @classmethod
    def from_profile(
        cls,
        *,
        llm: LLMAdapter,
        profile: ToolProfile,
        wiring: ToolWiringContext | None = None,
        prompt_registry: YamlPromptRegistry | None = None,
        prompt_catalog_path: str | None = None,
    ) -> CatalogToolPlanner:
        registry = build_registry_from_profile(profile, wiring_context=wiring)
        return cls.from_registry(
            llm=llm,
            registry=registry,
            prompt_registry=prompt_registry,
            prompt_catalog_path=prompt_catalog_path,
        )

    def plan_tools(
        self,
        input_data: str | list[ChatMessage],
        context: Any | None = None,
        *,
        run_id: str,
        allowed_tool_ids: Sequence[str] | None = None,
    ) -> ToolPlanDecision:
        return self._service.plan_tools(
            input_data=input_data,
            context=context,
            run_id=run_id,
            allowed_tool_ids=allowed_tool_ids,
        )

    def plan_native_round(
        self,
        messages: list[ChatMessage],
        *,
        allowed_tool_ids: Sequence[str] | None = None,
        run_id: str,
        tool_choice: NativeToolChoice | None = None,
        protocol_config: NativePlannerProtocolConfig | None = None,
    ) -> NativePlannerRound:
        return self._service.plan_native_round(
            messages,
            allowed_tool_ids=allowed_tool_ids,
            run_id=run_id,
            tool_choice=tool_choice,
            protocol_config=protocol_config,
        )
