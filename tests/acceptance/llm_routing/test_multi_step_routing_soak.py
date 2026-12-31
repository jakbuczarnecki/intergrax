# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import pytest
from intergrax.agents.reference_harness import default_reference_harness
from intergrax.applications._shared.lab_environment_profile import build_lab_environment_profile
from intergrax.applications._shared.routing_evaluating_adapter import RoutingEvaluatingLLMAdapter
from intergrax.applications._shared.runtime_config_bridge import materialize_runtime_config
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider
from intergrax.llm_adapters.registry.profile import LLMProfile
from intergrax.llm_adapters.routing import BudgetBelowRule, LLMRoutingProfile, RoutingContext
from intergrax.runtime.llm.model_call_runtime_evidence_adapter import (
    ModelCallRuntimeEvidenceAdapter,
)
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from testing_support.builder import (
    FakeLLMAdapter,
    build_in_memory_session_manager,
    build_runtime_request_for_tests,
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)

from lab_application.host.settings import LabApplicationSettings


@pytest.mark.integration
@pytest.mark.gate
def test_multi_step_routing_soak_budget_burn_and_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = LLMProfile(provider=LLMProvider.OPENAI, model="gpt-4o-mini")
    local = LLMProfile(provider=LLMProvider.VLLM, model="meta-llama/Llama-3.1-8B")
    env = build_lab_environment_profile(LabApplicationSettings())
    env.llm_profile = primary
    env.llm_routing_profile = LLMRoutingProfile(
        default_profile=primary,
        allowed_profiles=(primary, local),
        rules=(BudgetBelowRule(threshold=0.2, profile=local),),
    )

    inner_primary = FakeLLMAdapter(fixed_text="primary")
    inner_primary.model = "gpt-4o-mini"
    inner_local = FakeLLMAdapter(fixed_text="local")
    inner_local.model = "meta-llama/Llama-3.1-8B"

    def _fake_base(
        _env: object, profile: LLMProfile, hint: str | None = None, task_class: str | None = None
    ) -> FakeLLMAdapter:
        if profile.model == "meta-llama/Llama-3.1-8B":
            return inner_local
        return inner_primary

    # Adapter construction is owned by the canonical resolver (initial adapter and routing swaps).
    monkeypatch.setattr(
        "intergrax.runtime.wiring.llm_resolver._create_base_llm_adapter",
        _fake_base,
    )

    soak_seed = "routing-soak"
    soak_run_id = str(canonical_run_id_for_tests(soak_seed))
    request = build_runtime_request_for_tests(
        seed=soak_seed,
        agent_id="lab-agent",
        user_id="user-1",
        session_id="sess-1",
        tenant_id="lab-tenant",
        message="hello",
        metadata={
            "task_class": "lab_routing",
            "agent_id": "lab-agent",
            "run_id": soak_run_id,
        },
    )
    config = materialize_runtime_config(request, default_reference_harness(), env)
    assert isinstance(config.llm_adapter, ModelCallRuntimeEvidenceAdapter)
    evaluating = config.llm_adapter.inner_adapter
    assert isinstance(evaluating, RoutingEvaluatingLLMAdapter)

    with canonical_governed_execution_scope(soak_seed):
        runtime_context = RuntimeContext.build(
            config=config,
            session_manager=build_in_memory_session_manager(),
        )
        state = RuntimeState(context=runtime_context, request=request, run_id=soak_run_id)
        state.configure_llm_tracker()

        ratios = iter([0.85, 0.18, 0.05])
        models: list[str] = []

        def _provider() -> RoutingContext:
            return RoutingContext(budget_remaining_ratio=next(ratios))

        evaluating.set_context_provider(_provider)
        evaluations: list[object] = []
        evaluating.set_on_evaluated(evaluations.append)

        for idx in range(3):
            evaluating.generate_messages(
                [ChatMessage(role="user", content=f"step-{idx}")],
                run_id=soak_run_id,
            )
            models.append(evaluating.model)

        assert len(evaluations) == 3

        assert models[0] == "gpt-4o-mini"
        assert models[1] == "meta-llama/Llama-3.1-8B"
        assert models[2] == "meta-llama/Llama-3.1-8B"

        report = state.llm_usage_tracker.build_report() if state.llm_usage_tracker else None
        assert report is not None
        assert report.total.calls == 3
