# © Artur Czarnecki. All rights reserved.

"""Routing trace hooks must reach the evaluating adapter behind the model-call evidence wrapper."""

from __future__ import annotations

import pytest
from intergrax.llm_adapters.routing.evaluating_adapter import RoutingEvaluatingLLMAdapter
from intergrax.runtime.execution.lab_reference_agent_runtime import materialize_agent_runtime_context
from intergrax.runtime.llm.model_call_runtime_evidence_adapter import (
    ModelCallRuntimeEvidenceAdapter,
    unwrap_model_call_runtime_evidence,
    wrap_model_call_runtime_evidence,
)
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from testing_support.builder import FakeLLMAdapter, build_runtime_request_for_tests

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _HookedAdapter(FakeLLMAdapter):
    """Evaluating-wrapper hook surface, recording which observers get wired."""

    def __init__(self) -> None:
        super().__init__(fixed_text="ok")
        self.wired: list[str] = []

    @property
    def inner_adapter(self) -> FakeLLMAdapter:
        return self

    def set_on_evaluated(self, observer: object) -> None:
        self.wired.append("evaluated")

    def set_on_allowlist_violation(self, observer: object) -> None:
        self.wired.append("allowlist")

    def set_on_inner_swapped(self, observer: object) -> None:
        self.wired.append("swapped")


def test_configure_llm_tracker_wires_hooks_behind_evidence_wrapper() -> None:
    adapter = _HookedAdapter()
    config = RuntimeConfig(
        llm_adapter=wrap_model_call_runtime_evidence(adapter),
        enable_rag=False,
        enable_websearch=False,
        production_mode=False,
        tenant_id="tenant-hooks",
    )
    state = RuntimeState(
        context=materialize_agent_runtime_context(config),
        request=build_runtime_request_for_tests(
            seed="routing-hooks",
            tenant_id="tenant-hooks",
            agent_id="echo",
            user_id="user-1",
            session_id="session-1",
            message="hi",
        ),
        run_id="run-routing-hooks",
        tool_traces=[],
    )

    state.configure_llm_tracker()

    assert adapter.wired == ["evaluated", "allowlist", "swapped"]


def test_unwrap_returns_inner_adapter_and_leaves_others() -> None:
    adapter = FakeLLMAdapter()
    assert unwrap_model_call_runtime_evidence(ModelCallRuntimeEvidenceAdapter(adapter)) is adapter
    assert unwrap_model_call_runtime_evidence(adapter) is adapter
    assert not isinstance(adapter, RoutingEvaluatingLLMAdapter)
