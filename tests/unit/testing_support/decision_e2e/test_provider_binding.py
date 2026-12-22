# © Artur Czarnecki. All rights reserved.

"""Unit tests for DS-E2E qualification provider binding."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider
from intergrax.llm_adapters.registry.catalog_capabilities import (
    CatalogCapabilityAdapter,
    unwrap_catalog_capability_adapter,
)
from intergrax.llm_adapters.registry.model_catalog import ModelRecord
from platform_proofs.scenarios.ai_incident_investigation.application.runtime_composition import (
    build_scenario_environment_profile,
)
from testing_support.decision_e2e import provider_binding
from testing_support.decision_e2e.provider_binding import (
    bind_qualification_llm_profile,
)
from testing_support.strict_tool_contract_validator import STRICT_CAPABILITY_BLOCK_REASON

pytestmark = pytest.mark.unit


class _StrictlessStubAdapter(BaseLLMAdapter):
    provider = LLMProvider.OLLAMA
    model = "qwen2.5:32b"

    @property
    def context_window_tokens(self) -> int:
        return 128_000

    def generate_messages(self, messages, *, temperature=None, max_tokens=None, run_id=None):
        from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response

        return build_adapter_response(content="ok")


class _StubAdapter(BaseLLMAdapter):
    provider = LLMProvider.OPENAI
    model = "gpt-4.1"

    @property
    def context_window_tokens(self) -> int:
        return 128_000

    def supports_strict_tool_argument_conformance(self) -> bool:
        return True

    def generate_messages(self, messages, *, temperature=None, max_tokens=None, run_id=None):
        from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response

        return build_adapter_response(content="ok")


def _resolver(_environment: ApplicationEnvironmentProfile) -> LLMAdapter:
    return _StubAdapter()


def test_wrapped_adapter_identity_uses_unwrapped_llm_adapter_fields() -> None:
    inner = _StubAdapter()
    inner.provider = LLMProvider.OPENAI
    inner.model = "gpt-4.1"
    wrapped = CatalogCapabilityAdapter(
        inner,
        ModelRecord(model_id="gpt-4.1", context_window_tokens=128_000),
    )

    assert unwrap_catalog_capability_adapter(wrapped) is inner

    environment = build_scenario_environment_profile()
    with patch.dict(
        "os.environ",
        {
            "INTERGRAX_LLM_PROVIDER": "openai",
            "INTERGRAX_LLM_MODEL": "gpt-4.1",
            "OPENAI_API_KEY": "test-key",
        },
        clear=False,
    ):
        with patch.object(provider_binding, "create_adapter", return_value=wrapped):
            binding, block_reason = bind_qualification_llm_profile(
                environment,
                adapter_resolver=lambda _env: wrapped,
            )

    assert block_reason is None
    assert binding is not None
    assert binding.resolved_provider == "openai"
    assert binding.resolved_model == "gpt-4.1"


def test_bind_openai_gpt41_resolves_requested_and_resolved_identity() -> None:
    environment = build_scenario_environment_profile()
    with patch.dict(
        "os.environ",
        {
            "INTERGRAX_LLM_PROVIDER": "openai",
            "INTERGRAX_LLM_MODEL": "gpt-4.1",
            "OPENAI_API_KEY": "test-key",
        },
        clear=False,
    ):
        with patch.object(provider_binding, "create_adapter", return_value=_StubAdapter()):
            binding, block_reason = bind_qualification_llm_profile(
                environment,
                adapter_resolver=_resolver,
            )

    assert block_reason is None
    assert binding is not None
    assert binding.requested_provider == "openai"
    assert binding.requested_model == "gpt-4.1"
    assert binding.resolved_provider == "openai"
    assert binding.resolved_model == "gpt-4.1"
    assert binding.binding_source == "application_environment_profile.llm_profile"
    assert environment.llm_profile is not None
    assert environment.llm_profile.model == "gpt-4.1"


def test_bind_ollama_qwen32_blocks_without_strict_capability() -> None:
    environment = build_scenario_environment_profile()
    adapter = _StrictlessStubAdapter()

    with patch.dict(
        "os.environ",
        {
            "INTERGRAX_LLM_PROVIDER": "ollama",
            "INTERGRAX_LLM_MODEL": "qwen2.5:32b",
        },
        clear=False,
    ):
        with patch.object(provider_binding, "create_adapter", return_value=adapter):
            binding, block_reason = bind_qualification_llm_profile(
                environment,
                adapter_resolver=lambda _env: adapter,
            )

    assert binding is None
    assert block_reason == STRICT_CAPABILITY_BLOCK_REASON


def test_explicit_model_differs_from_lab_default_blocks_without_strict_capability() -> None:
    environment = build_scenario_environment_profile()
    adapter = _StrictlessStubAdapter()

    with patch.dict(
        "os.environ",
        {"INTERGRAX_LLM_PROVIDER": "ollama", "INTERGRAX_LLM_MODEL": "qwen2.5:32b"},
        clear=False,
    ):
        with patch.object(provider_binding, "create_adapter", return_value=adapter):
            binding, block_reason = bind_qualification_llm_profile(
                environment,
                adapter_resolver=lambda _env: adapter,
            )

    assert binding is None
    assert block_reason == STRICT_CAPABILITY_BLOCK_REASON


def test_invalid_explicit_provider_fails_closed() -> None:
    environment = build_scenario_environment_profile()
    with patch.dict(
        "os.environ",
        {"INTERGRAX_LLM_PROVIDER": "not_registered_slug_env"},
        clear=False,
    ):
        resolver = MagicMock(side_effect=_resolver)
        binding, block_reason = bind_qualification_llm_profile(
            environment,
            adapter_resolver=resolver,
        )

    # The profile accepts registry slugs, so an unregistered one is refused at adapter creation.
    assert binding is None
    assert block_reason == "explicit qualification provider/model could not be resolved: ValueError"
    resolver.assert_not_called()


def test_invalid_explicit_adapter_resolution_fails_closed() -> None:
    environment = build_scenario_environment_profile()
    with patch.dict(
        "os.environ",
        {
            "INTERGRAX_LLM_PROVIDER": "openai",
            "INTERGRAX_LLM_MODEL": "gpt-4.1",
        },
        clear=False,
    ):
        with patch.object(
            provider_binding,
            "create_adapter",
            side_effect=RuntimeError("missing credentials"),
        ):
            binding, block_reason = bind_qualification_llm_profile(
                environment,
                adapter_resolver=_resolver,
            )

    assert binding is None
    assert block_reason is not None
    assert "explicit qualification provider/model could not be resolved" in block_reason


def test_bind_qualification_llm_profile_consumes_prepared_environment() -> None:
    """Binding reads caller-prepared ``os.environ``; it does not bootstrap dotenv."""
    environment = build_scenario_environment_profile()
    with patch.dict(
        "os.environ",
        {
            "INTERGRAX_LLM_PROVIDER": "openai",
            "INTERGRAX_LLM_MODEL": "gpt-4.1",
            "OPENAI_API_KEY": "test-key",
        },
        clear=True,
    ):
        with patch.object(provider_binding, "create_adapter", return_value=_StubAdapter()):
            binding, block_reason = bind_qualification_llm_profile(
                environment,
                adapter_resolver=_resolver,
            )

    assert block_reason is None
    assert binding is not None
    assert binding.resolved_provider == "openai"
    assert binding.resolved_model == "gpt-4.1"
