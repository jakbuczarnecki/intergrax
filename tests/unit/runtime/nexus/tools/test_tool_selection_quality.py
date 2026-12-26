# © Artur Czarnecki. All rights reserved.

"""IIS-W5-01 — tool selection ranking, abstention and decision evidence."""

from __future__ import annotations

from collections.abc import Mapping
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.modality_profile import ModalityPlane, ModalityProfile
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.tool_call import LLMToolCall
from intergrax.runtime.nexus.config_types import ToolSelectionMode
from intergrax.runtime.nexus.tools.catalog_tool_planner import CatalogToolPlanner
from intergrax.runtime.nexus.tools.hierarchical_tool_selector import rank_categories, select_tools_hierarchical
from intergrax.runtime.nexus.tools.tool_planning_service import ToolPlanningService
from intergrax.runtime.nexus.tools.tool_selection import (
    ToolSelectionContext,
    resolve_planner_allowed_tool_ids,
)
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import tools_agent_make_contract

pytestmark = pytest.mark.unit


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    result: int = 0


class _EchoHandler:
    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        _ = request
        return _Out(result=1)


def _registry_with(*tool_ids: str) -> ToolRegistry:
    registry = ToolRegistry()
    for tool_id in tool_ids:
        registry.register(tools_agent_make_contract(tool_id, _In, _Out), _EchoHandler())
    return registry


def _resolve(
    records: list[Mapping[str, object]],
    *,
    registry: ToolRegistry,
    query: str,
    plan: tuple[str, ...] | None = None,
    modality: ModalityProfile | None = None,
    mode: ToolSelectionMode = ToolSelectionMode.RETRIEVAL_TOP_K,
) -> object:
    ctx = ToolSelectionContext(
        registry=registry,
        query=query,
        plan_allowed_tool_ids=plan,
        modality_profile=modality,
        decision_sink=records.append,
    )
    return resolve_planner_allowed_tool_ids(mode, ctx)


def _candidate(record: Mapping[str, object], tool_id: str) -> Mapping[str, object]:
    return next(item for item in record["candidates"] if item["tool_id"] == tool_id)


def test_relevant_permitted_tool_is_selected_and_distractors_rejected() -> None:
    records: list[Mapping[str, object]] = []
    registry = _registry_with("jira.search", "notify.send", "vault.read")
    ids = _resolve(records, registry=registry, query="search jira.", plan=("jira.search", "notify.send"))

    assert ids == ("jira.search",)
    record = records[0]
    assert record["abstention_reason"] is None
    assert _candidate(record, "jira.search")["selection"] == "chosen"
    assert _candidate(record, "jira.search")["admission"] == "not_evaluated"
    assert _candidate(record, "notify.send")["reason"] == "no_goal_term_match"
    assert _candidate(record, "vault.read")["eligibility"] == "not_permitted"


def test_unauthorized_relevant_tool_is_rejected_never_returned() -> None:
    records: list[Mapping[str, object]] = []
    registry = _registry_with("jira.search", "notify.send")
    ids = _resolve(records, registry=registry, query="search jira", plan=("notify.send",))

    assert ids == ()
    assert records[0]["abstention_reason"] == "no_goal_relevant_tool"
    assert _candidate(records[0], "jira.search")["selection"] == "rejected"


@pytest.mark.parametrize(
    "mode",
    [ToolSelectionMode.RETRIEVAL_TOP_K, ToolSelectionMode.HIERARCHICAL],
)
def test_lexical_modes_abstain_when_nothing_is_relevant(mode: ToolSelectionMode) -> None:
    records: list[Mapping[str, object]] = []
    registry = _registry_with("jira.search", "notify.send")

    assert _resolve(records, registry=registry, query="translate invoice", mode=mode) == ()
    assert records[0]["abstention_reason"] == "no_goal_relevant_tool"


def test_wrong_modality_tool_is_refused() -> None:
    records: list[Mapping[str, object]] = []
    registry = _registry_with("vision.detect", "websearch.query")
    profile = ModalityProfile(profile_id="text", allowed_planes={ModalityPlane.GENERATIVE_LLM})

    ids = _resolve(records, registry=registry, query="detect vision", modality=profile)

    assert ids == ()
    assert _candidate(records[0], "vision.detect")["eligibility"] == "wrong_modality"


def test_modality_applies_to_unranked_full_catalog() -> None:
    records: list[Mapping[str, object]] = []
    registry = _registry_with("vision.detect", "websearch.query")
    profile = ModalityProfile(profile_id="text", allowed_planes={ModalityPlane.GENERATIVE_LLM})

    ids = _resolve(
        records,
        registry=registry,
        query="anything",
        modality=profile,
        mode=ToolSelectionMode.FULL_CATALOG,
    )

    assert ids == ("websearch.query",)


def test_unbound_permitted_tool_is_recorded_and_not_returned() -> None:
    records: list[Mapping[str, object]] = []
    registry = _registry_with("notify.send")
    ids = _resolve(
        records, registry=registry, query="search jira", plan=("jira.search",), mode=ToolSelectionMode.STATIC
    )

    assert ids == ()
    assert records[0]["abstention_reason"] == "permitted_tool_unavailable"
    assert _candidate(records[0], "jira.search")["eligibility"] == "unavailable"


def test_same_inputs_give_same_ranking_regardless_of_registration_order() -> None:
    query = "search tool description"
    first = _resolve([], registry=_registry_with("b.search", "a.search"), query=query)
    second = _resolve([], registry=_registry_with("a.search", "b.search"), query=query)

    assert first == second == ("a.search", "b.search")


def _planner(registry: ToolRegistry, records: list[Mapping[str, object]]) -> tuple[CatalogToolPlanner, MagicMock]:
    service = MagicMock(spec=ToolPlanningService)
    service.tools = registry
    return CatalogToolPlanner(_service=service, decision_sink=records.append), service


@pytest.mark.parametrize(
    ("allowed", "reason"),
    [((), "no_permitted_tool"), (("gone.tool",), "permitted_tool_unavailable")],
)
def test_planner_abstains_without_model_call(allowed: tuple[str, ...], reason: str) -> None:
    records: list[Mapping[str, object]] = []
    planner, service = _planner(_registry_with("jira.search"), records)

    decision = planner.plan_tools("search jira", run_id="run-1", allowed_tool_ids=allowed)

    service.plan_tools.assert_not_called()
    assert decision.tool_plan is not None
    assert decision.tool_plan.calls == []
    assert records[0]["abstention_reason"] == reason
    assert records[0]["ranking_dependency"] is None
    assert _candidate(records[0], "jira.search")["selection"] == "rejected"


def test_empty_allow_list_allows_nothing_in_hierarchical_selector() -> None:
    registry = _registry_with("jira.search")

    assert rank_categories(registry, "search jira", allowed_tool_ids=()) == ()
    assert select_tools_hierarchical(registry, "search jira", top_k=5, allowed_tool_ids=()) == ()
    assert select_tools_hierarchical(registry, "search jira", top_k=5, allowed_tool_ids=None) == ("jira.search",)


def test_native_round_keeps_disallowed_calls_out_of_the_transcript_and_records_them() -> None:
    registry = _registry_with("jira.search", "notify.send")
    llm = MagicMock()
    llm.supports_tools.return_value = True
    llm.generate_with_tools.return_value = LLMAdapterResponse(
        content="",
        tool_calls=(
            LLMToolCall(id="call-1", name="jira.search", arguments_json='{"value": 1}'),
            LLMToolCall(id="call-2", name="notify.send", arguments_json='{"value": 1}'),
        ),
    )
    records: list[Mapping[str, object]] = []
    planner = CatalogToolPlanner.from_registry(llm=llm, registry=registry)
    planner.decision_sink = records.append

    planner_round = planner.plan_native_round(
        [ChatMessage(role="user", content="search jira")],
        run_id="run-1",
        allowed_tool_ids=("jira.search",),
    )

    assert [call.name for call in planner_round.materialized_tool_calls] == ["jira.search"]
    assert [call.tool_id for call in planner_round.tool_plan.calls] == ["jira.search"]
    rejected = _candidate(records[0], "notify.send")
    assert rejected["selection"] == "rejected"
    assert rejected["reason"] == "proposed_outside_planner_allow_list"
