# © Artur Czarnecki. All rights reserved.

"""T-IGX-198-A: guardrail engine errors block; a missing endpoint is a configuration error."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
from intergrax.applications._shared.guardrail_runtime_bridge import resolve_guardrail_backend
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile, GuardrailProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.integrations.contracts.base import IntegrationConfigurationError, LabSelectorOptIn
from intergrax.integrations.providers.llm_guardrail._factory import create_guardrail_backend
from intergrax.integrations.providers.llm_guardrail.bedrock_guardrails.opens import bedrock_apply_guardrail
from intergrax.integrations.registry.presets import harness_guardrail_stack

pytestmark = pytest.mark.unit

_HTTP_SLUGS = {
    "lakera": "INTERGRAX_LAKERA",
    "openguardrails": "INTERGRAX_OPENGUARDRAILS",
    "azure_content_safety": "INTERGRAX_AZURE_CONTENT_SAFETY",
}
_POSTURES = ("product", "strict")


def _env(slug: str, posture: str) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"t198.{posture}")
    update: dict[str, object] = {
        # No options: the preset would otherwise chain a second guardrail behind the one under test.
        "integration_profile": harness_guardrail_stack(primary=slug).model_copy(update={"options": {}}),
        "guardrail_profile": GuardrailProfile(enabled=True),
    }
    if posture == "strict":
        update["meta"] = env.meta.model_copy(update={"execution_mode": ExecutionMode.STRICT})
    else:
        update["meta"] = env.meta.model_copy(update={"application_profile": ApplicationProfile.PRODUCT})
    return env.model_copy(update=update)


def _assert_blocked_on_error(posture: str, slug: str) -> None:
    env = _env(slug, posture)
    assert (env.application_profile is ApplicationProfile.PRODUCT) == (posture == "product")
    backend = resolve_guardrail_backend(env)
    assert backend is not None
    for result in (backend.scan_input("hello"), backend.scan_output("hello")):
        assert result.allowed is False
        assert result.engine_degraded is True


@pytest.mark.parametrize("slug", sorted(_HTTP_SLUGS))
def test_api_key_without_endpoint_is_configuration_error(slug: str, monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = _HTTP_SLUGS[slug]
    monkeypatch.setenv(f"{prefix}_API_KEY", "test-key")
    monkeypatch.delenv(f"{prefix}_BASE_URL", raising=False)
    opt_in = LabSelectorOptIn(selector=slug, reason="T-IGX-198-A")
    with patch("httpx.post") as post:
        with pytest.raises(IntegrationConfigurationError):
            create_guardrail_backend(slug)
        with pytest.raises(IntegrationConfigurationError):
            create_guardrail_backend(slug, lab_opt_in=opt_in).scan_input("secret text")
    post.assert_not_called()


@pytest.mark.parametrize("posture", _POSTURES)
def test_http_engine_error_blocks(posture: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_LAKERA_BASE_URL", "http://guard.invalid")
    with patch("httpx.post", side_effect=RuntimeError("boom")):
        _assert_blocked_on_error(posture, "lakera")


@pytest.mark.parametrize("posture", _POSTURES)
def test_bedrock_engine_error_blocks(posture: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_BEDROCK_GUARDRAIL_POLICY_ID", "policy-test")
    with patch(
        "intergrax.integrations.providers.llm_guardrail.bedrock_guardrails.opens.bedrock_apply_guardrail",
        side_effect=RuntimeError("boom"),
    ):
        _assert_blocked_on_error(posture, "bedrock_guardrails")


@pytest.mark.parametrize("failing", ("config", "generate"))
@pytest.mark.parametrize("posture", _POSTURES)
def test_nemo_engine_error_blocks(posture: str, failing: str, monkeypatch: pytest.MonkeyPatch) -> None:
    root = ModuleType("nemoguardrails")
    llmrails = ModuleType("nemoguardrails.rails.llm.llmrails")
    root.RailsConfig = MagicMock()
    llmrails.LLMRails = MagicMock()
    if failing == "config":
        root.RailsConfig.from_path.side_effect = RuntimeError("boom")
    else:
        llmrails.LLMRails.return_value.generate.side_effect = RuntimeError("boom")
    for name, module in (
        ("nemoguardrails", root),
        ("nemoguardrails.rails", ModuleType("nemoguardrails.rails")),
        ("nemoguardrails.rails.llm", ModuleType("nemoguardrails.rails.llm")),
        ("nemoguardrails.rails.llm.llmrails", llmrails),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("INTERGRAX_NEMO_COLANG_CONFIG_PATH", "colang-test")
    _assert_blocked_on_error(posture, "nemo_guardrails")


def test_llama_guard_dedicated_inference_url_is_the_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_LLAMA_GUARD_INFERENCE_URL", "http://llama.invalid")
    monkeypatch.delenv("INTERGRAX_LLAMA_GUARD_BASE_URL", raising=False)
    monkeypatch.setenv("INTERGRAX_LLAMA_GUARD_API_KEY", "test-key")
    with patch("httpx.post", side_effect=RuntimeError("boom")) as post:
        result = create_guardrail_backend("llama_guard").scan_input("hello")
    assert post.call_args.args[0] == "http://llama.invalid/v1/classify"
    assert result.allowed is False


@pytest.mark.parametrize("body", ({}, {"categories": []}, {"allowed": "false"}, {"safe": None}, []))
@pytest.mark.parametrize("posture", _POSTURES)
def test_http_reply_without_verdict_blocks(posture: str, body: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_LAKERA_BASE_URL", "http://guard.invalid")
    response = MagicMock()
    response.json.return_value = body
    with patch("httpx.post", return_value=response):
        _assert_blocked_on_error(posture, "lakera")


def test_bedrock_uses_runtime_client(monkeypatch: pytest.MonkeyPatch) -> None:
    boto3 = ModuleType("boto3")
    boto3.client = MagicMock()
    boto3.client.return_value.apply_guardrail.return_value = {"action": "NONE"}
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    assert bedrock_apply_guardrail("hello", policy_id="policy-test", mode="input") == {"action": "NONE"}
    boto3.client.assert_called_once_with("bedrock-runtime")
