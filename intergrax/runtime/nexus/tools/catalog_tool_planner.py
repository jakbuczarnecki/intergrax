# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Catalog-backed tool planner (Phase Q+-L.2, T-Ops.5)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
from intergrax.runtime.nexus.tools.tool_selection import ToolAbstentionReason, tool_candidate_evidence
from intergrax.tools.core.tool_plan import ToolCallPlan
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
    decision_sink: Callable[[Mapping[str, object]], None] | None = None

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
        tool_choice: NativeToolChoice | None = None,
    ) -> ToolPlanDecision:
        """Abstain without a model call when no permitted tool is bound in the registry."""
        if allowed_tool_ids is not None and not any(self._service.tools.has(item) for item in allowed_tool_ids):
            self._record_decision(run_id, allowed_tool_ids, (), model_consulted=False)
            return ToolPlanDecision(final_answer=None, tool_plan=ToolCallPlan(calls=[]), messages=[])
        decision = self._service.plan_tools(
            input_data=input_data,
            context=context,
            run_id=run_id,
            allowed_tool_ids=allowed_tool_ids,
            tool_choice=tool_choice,
        )
        self._record_decision(run_id, allowed_tool_ids, _planned_tool_ids(decision.tool_plan))
        return decision

    def plan_native_round(
        self,
        messages: list[ChatMessage],
        *,
        allowed_tool_ids: Sequence[str] | None = None,
        run_id: str,
        tool_choice: NativeToolChoice | None = None,
        protocol_config: NativePlannerProtocolConfig | None = None,
    ) -> NativePlannerRound:
        planner_round = self._service.plan_native_round(
            messages,
            allowed_tool_ids=allowed_tool_ids,
            run_id=run_id,
            tool_choice=tool_choice,
            protocol_config=protocol_config,
        )
        self._record_decision(
            run_id,
            allowed_tool_ids,
            _planned_tool_ids(planner_round.tool_plan),
            proposed_tool_ids=tuple(call.name for call in planner_round.response.tool_calls or ()),
        )
        return planner_round

    def _record_decision(
        self,
        run_id: str,
        allowed_tool_ids: Sequence[str] | None,
        chosen_tool_ids: Sequence[str],
        *,
        model_consulted: bool = True,
        proposed_tool_ids: Sequence[str] = (),
    ) -> None:
        """Send the planner's chosen and rejected tools to ``decision_sink``, if one is set."""
        if self.decision_sink is None:
            return
        registry = self._service.tools
        registered = frozenset(item.contract.tool_id for item in registry.list())
        permitted = registered if allowed_tool_ids is None else frozenset(allowed_tool_ids)
        chosen = tuple(chosen_tool_ids)
        candidates: list[dict[str, object]] = []
        for tool_id in sorted(registered | permitted):
            if tool_id not in registered:
                eligibility, reason = "unavailable", "permitted_but_not_bound_in_registry"
            elif tool_id not in permitted:
                proposed = tool_id in proposed_tool_ids
                eligibility = "not_permitted"
                reason = "proposed_outside_planner_allow_list" if proposed else "outside_planner_allow_list"
            elif tool_id in chosen:
                eligibility, reason = "eligible", "chosen_by_planner_model"
            else:
                eligibility, reason = "eligible", "not_chosen_by_planner_model"
            candidates.append(
                tool_candidate_evidence(
                    registry,
                    tool_id,
                    eligibility=eligibility,
                    chosen=tool_id in chosen,
                    reason=reason,
                )
            )

        abstention: ToolAbstentionReason | None = None
        if not chosen:
            if permitted & registered:
                abstention = ToolAbstentionReason.PLANNER_CHOSE_NONE
            elif permitted:
                abstention = ToolAbstentionReason.PERMITTED_TOOL_UNAVAILABLE
            else:
                abstention = ToolAbstentionReason.NO_PERMITTED_TOOL
        self.decision_sink(
            {
                "source": "planner",
                "run_id": run_id,
                "ranking_dependency": f"llm:{type(self.llm).__name__}" if model_consulted else None,
                "chosen_tool_ids": list(chosen),
                "abstention_reason": None if abstention is None else abstention.value,
                "candidates": candidates,
            }
        )


def _planned_tool_ids(plan: ToolCallPlan | None) -> tuple[str, ...]:
    return () if plan is None else tuple(call.tool_id for call in plan.calls)
