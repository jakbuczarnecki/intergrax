# © Artur Czarnecki. All rights reserved.

"""TOOL-ENG-5 — ToolSelectionStrategy acceptance tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.execution_identity import peek_active_execution_id
from intergrax.prompts.registry.yaml_registry import YamlPromptRegistry
from intergrax.runtime.nexus.config_types import ToolSelectionMode
from intergrax.runtime.nexus.tools.tool_selection import (
    ToolSelectionContext,
    resolve_planner_allowed_tool_ids,
    strategy_for_mode,
)
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.skills.core.contracts import SkillManifest
from intergrax.skills.execution_binding import InMemorySkillExecutionPinningStore
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import canonical_governed_execution_scope, tools_agent_make_contract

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
        registry.register(
            tools_agent_make_contract(tool_id, _In, _Out),
            _EchoHandler(),
        )
    return registry


def test_static_mode_uses_plan_tool_ids() -> None:
    registry = _registry_with("alpha.tool", "beta.tool")
    ctx = ToolSelectionContext(
        registry=registry,
        query="alpha",
        plan_allowed_tool_ids=("alpha.tool",),
    )
    ids = resolve_planner_allowed_tool_ids(ToolSelectionMode.STATIC, ctx)
    assert ids == ("alpha.tool",)


def test_keyword_top_k_alias_matches_retrieval_top_k() -> None:
    registry = _registry_with("rag.retrieve", "jira.search_tasks", "notify.send")
    ctx = ToolSelectionContext(registry=registry, query="search jira tasks", top_k=1)
    retrieval = strategy_for_mode(ToolSelectionMode.RETRIEVAL_TOP_K).select_tool_ids(ctx)
    keyword = strategy_for_mode(ToolSelectionMode.KEYWORD_TOP_K).select_tool_ids(ctx)
    assert retrieval == keyword == ("jira.search_tasks",)


def test_retrieval_top_k_ranks_by_query_overlap() -> None:
    registry = _registry_with("rag.retrieve", "jira.search_tasks", "notify.send")
    ctx = ToolSelectionContext(registry=registry, query="search jira tasks", top_k=1)
    ids = strategy_for_mode(ToolSelectionMode.RETRIEVAL_TOP_K).select_tool_ids(ctx)
    assert ids == ("jira.search_tasks",)


def test_full_catalog_mode_returns_no_filter() -> None:
    registry = _registry_with("rag.retrieve")
    ctx = ToolSelectionContext(registry=registry, query="anything")
    ids = strategy_for_mode(ToolSelectionMode.FULL_CATALOG).select_tool_ids(ctx)
    assert ids is None


def test_plan_and_strategy_intersection() -> None:
    registry = _registry_with("alpha.tool", "beta.tool", "gamma.tool")
    ctx = ToolSelectionContext(
        registry=registry,
        query="gamma search",
        plan_allowed_tool_ids=("alpha.tool", "gamma.tool"),
        top_k=1,
    )
    ids = resolve_planner_allowed_tool_ids(ToolSelectionMode.RETRIEVAL_TOP_K, ctx)
    assert ids == ("gamma.tool",)


def test_empty_plan_restriction_blocks_strategy_candidates() -> None:
    registry = _registry_with("alpha.tool", "beta.tool")
    ctx = ToolSelectionContext(
        registry=registry,
        query="alpha search",
        plan_allowed_tool_ids=(),
        top_k=1,
    )
    ids = resolve_planner_allowed_tool_ids(ToolSelectionMode.RETRIEVAL_TOP_K, ctx)
    assert ids == ()


def test_skill_pack_mode_pins_prompt_and_policy_from_host_catalogs(tmp_path: Path) -> None:
    prompt_dir = tmp_path / "demo.prompt"
    prompt_dir.mkdir()
    (prompt_dir / "1.yaml").write_text(
        """
id: demo.prompt
version: 1
locales:
  en:
    content:
      system: "demo"
      developer: null
      user_template: null
meta:
  model_family: generic
  output_schema_id: test.v1
  tags: [test]
""",
        encoding="utf-8",
    )
    (prompt_dir / "stable.yaml").write_text("stable: 1\n", encoding="utf-8")
    prompts = YamlPromptRegistry(catalog_dir=tmp_path)
    prompts.load_all()
    skills = SkillRegistry()
    skills.register(
        SkillManifest(
            skill_id="skill.bridge",
            description="bridge",
            tool_ids=("alpha.tool",),
            prompt_instruction_ids=("demo.prompt",),
            policy_fragment_id="demo.fragment",
        ),
    )
    store = InMemorySkillExecutionPinningStore()
    ctx = ToolSelectionContext(
        registry=_registry_with("alpha.tool", "beta.tool"),
        query="demo",
        tenant_id="t1",
        skill_profile=SkillProfile(enabled=["skill.bridge"]),
        skill_registry=skills,
        skill_pinning_store=store,
        prompt_registry=prompts,
        host_policy_bundle=RuntimePolicyBundle(domain_fragments={"demo.fragment": {"note": "x"}}),
    )
    with canonical_governed_execution_scope("skill-bridge-selection"):
        execution_id = peek_active_execution_id()
        first = resolve_planner_allowed_tool_ids(ToolSelectionMode.SKILL_PACK, ctx)
        resumed = resolve_planner_allowed_tool_ids(ToolSelectionMode.SKILL_PACK, ctx)

    assert execution_id is not None
    assert first == resumed == ("alpha.tool",)
    binding = store.get(tenant_id="t1", execution_id=execution_id)
    assert binding is not None
    assert [pin.prompt_id for pin in binding.pinned_prompt_instructions] == ["demo.prompt"]
    assert [pin.fragment_id for pin in binding.pinned_policy_fragments] == ["demo.fragment"]
