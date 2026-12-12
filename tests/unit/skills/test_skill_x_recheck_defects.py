# © Artur Czarnecki. All rights reserved.

"""Negative tests for the SKILL-X independent re-review findings N1, N2 and D3 (ECS-S5-34)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.applications._shared.capability_dependency.composition import (
    validate_capability_dependencies_for_environment,
)
from intergrax.applications._shared.skill_wiring import build_application_skill_wiring
from intergrax.applications.contracts.environment_profile.presets import lab_skill_profile
from intergrax.context.bootstrap import materialize_context_plugin_registry
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    reset_active_execution_identity,
)
from intergrax.llm.messages import ChatMessage
from intergrax.prompts.registry.yaml_registry import YamlPromptRegistry
from intergrax.runtime.nexus.config_types import ToolSelectionMode
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.tools import plan_context_invocation
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.skills.execution_binding import (
    InMemorySkillExecutionPinningStore,
    bind_resolved_skill_pack,
)
from intergrax.skills.registry.bootstrap import register_default_skills, reset_default_skills_for_tests
from intergrax.skills.registry.factory import build_registry_from_profile
from intergrax.skills.registry.profile import SkillProfile
from intergrax.tools.core.tool_plan import ToolCallPlan
from intergrax.tools.core.tool_plan_decision import ToolPlanDecision
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.registry.bootstrap import register_default_tools, reset_default_tools_bootstrap
from intergrax.tools.registry.catalog import clear_tool_catalog
from testing_support.builder import FakeLLMAdapter, build_runtime_state_for_tests

from research_application.host.environment_profile import build_research_environment_profile
from research_application.host.settings import ResearchBackendSettings

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "tenant-recheck"
_PROMPT_CATALOG = Path(__file__).resolve().parents[3] / "prompts"


@pytest.fixture(autouse=True)
def _shipped_catalogs() -> Iterator[None]:
    reset_default_skills_for_tests()
    clear_tool_catalog()
    reset_default_tools_bootstrap()
    register_default_skills()
    register_default_tools()
    yield
    reset_default_skills_for_tests()
    clear_tool_catalog()
    reset_default_tools_bootstrap()


def _shipped_prompts() -> YamlPromptRegistry:
    registry = YamlPromptRegistry(catalog_dir=_PROMPT_CATALOG)
    registry.load_all()
    return registry


# --- N1


def test_n1_research_host_enables_only_its_selected_skill() -> None:
    env = build_research_environment_profile(ResearchBackendSettings())
    wiring = build_application_skill_wiring(env.skill_profile)

    assert wiring.registry.skill_ids() == ["research.literature_scan"]
    validate_capability_dependencies_for_environment(env, skill_registry=wiring.registry)


# --- N2


def test_n2_every_shipped_skill_binds_with_the_shipped_prompt_catalog() -> None:
    skills = build_registry_from_profile(SkillProfile(register_all_catalog_bundles=True))
    prompts = _shipped_prompts()
    manifests = [skills.get(skill_id).manifest for skill_id in skills.skill_ids()]
    policy = RuntimePolicyBundle(domain_fragments={m.policy_fragment_id: {} for m in manifests if m.policy_fragment_id})
    assert manifests

    unbound: list[str] = []
    for manifest in manifests:
        try:
            binding = bind_resolved_skill_pack(
                tenant_id=_TENANT,
                execution_id=mint_execution_id(),
                skill_profile=SkillProfile(enabled=[manifest.skill_id]),
                skill_registry=skills,
                pinning_store=InMemorySkillExecutionPinningStore(),
                prompt_registry=prompts,
                host_policy_bundle=policy,
            )
        except Exception as exc:
            unbound.append(f"{manifest.skill_id}: {exc}")
            continue
        assert binding.pinned_prompt_instructions or not manifest.prompt_instruction_ids

    assert unbound == []


# --- D3: the default budget (max_tool_iterations == 1) through the real tool step


class _RecordingPlanner:
    def __init__(self) -> None:
        self.inputs: list[str | list[ChatMessage]] = []

    def plan_tools(self, input_data: str | list[ChatMessage], **kwargs: object) -> ToolPlanDecision:
        self.inputs.append(input_data)
        return ToolPlanDecision(final_answer=None, tool_plan=ToolCallPlan(calls=[]), messages=[])


@pytest.mark.asyncio
async def test_d3_pinned_instructions_reach_the_single_pass_planner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real shipped lab skills and prompts, through ``run_tools_context``."""
    profile = lab_skill_profile()
    skills = build_registry_from_profile(profile)
    prompts = _shipped_prompts()
    manifests = [skills.get(skill_id).manifest for skill_id in skills.skill_ids()]
    planner = _RecordingPlanner()
    state = build_runtime_state_for_tests(run_id="run-skill-single-pass")
    state.request.message = "use tool"
    state.context.prompt_registry = prompts
    state.context.policy_bundle = RuntimePolicyBundle(
        domain_fragments={m.policy_fragment_id: {} for m in manifests if m.policy_fragment_id}
    )
    config = state.context.config
    config.context_engine = DefaultNexusContextEngine(
        registry=materialize_context_plugin_registry(["intergrax.builtin"])
    )
    config.llm_adapter = FakeLLMAdapter()
    config.tools_mode = "auto"
    config.tool_selection_mode = ToolSelectionMode.SKILL_PACK
    config.tool_invoker = object()
    config.tool_planner = planner
    config.skill_profile = profile
    config.skill_registry = skills
    config.skill_pinning_store = InMemorySkillExecutionPinningStore()
    monkeypatch.setattr(plan_context_invocation, "resolve_tool_registry", lambda _: ToolRegistry())
    assert config.max_tool_iterations == 1

    token = bind_active_execution_identity(
        run_id=state.run_id, attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
    )
    try:
        await plan_context_invocation.run_tools_context(state)
    finally:
        reset_active_execution_identity(token)

    assert len(planner.inputs) == 1
    planner_input = planner.inputs[0]
    assert isinstance(planner_input, list)
    text = "\n".join(message.content for message in planner_input)
    assert "use tool" in text
    missing = [
        instruction_id
        for manifest in manifests
        for instruction_id in manifest.prompt_instruction_ids
        if prompts.resolve_localized(instruction_id).system.strip() not in text
    ]
    assert missing == []
