# © Artur Czarnecki. All rights reserved.

"""Where text may go, what may stand for a key, and what is said about a failure (SFP-S13-09)."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.llm_adapters.contracts.provider_error import LLMProviderAuthenticationError

from agents.scenario_factory.model_configuration.contracts import ModelConnection
from agents.scenario_factory.model_configuration.errors import ModelConfigurationError
from agents.scenario_factory.model_configuration.platform import failure_of
from agents.scenario_factory.model_configuration.rules import check_connection, is_local, require_data_class

pytestmark = pytest.mark.unit


def _connection(**members: Any) -> ModelConnection:
    return ModelConnection(**({"connection_id": "c", "provider": "ollama", "data_classes": ["INTERNAL"]} | members))


@pytest.mark.parametrize(
    ("members", "model", "environment", "local"),
    [
        ({}, "llama3.1:8b", {}, True),
        ({"endpoint": "http://localhost:11434"}, "llama3.1:8b", {}, True),
        ({"endpoint": "http://10.0.0.5:11434"}, "llama3.1:8b", {}, False),
        ({"endpoint": "http://127.0.0.1.example.com"}, "llama3.1:8b", {}, False),
        ({}, "llama3.1:8b", {"OLLAMA_HOST": "http://models.example.com:11434"}, False),
        ({}, "llama3.1:8b", {"OLLAMA_HOST": "127.0.0.1:11434"}, True),
        ({}, "gpt-oss:120b-cloud", {}, False),
        ({"provider": "openai"}, "gpt-4.1", {}, False),
        ({"provider": "vllm"}, "m", {"INTERGRAX_DEFAULT_VLLM_BASE_URL": "https://gpu.example.com/v1"}, False),
    ],
)
def test_local_means_the_text_stays_on_this_machine(
    members: dict[str, Any], model: str, environment: dict[str, str], local: bool
) -> None:
    assert is_local(_connection(**members), model, environment) is local


def test_confidential_data_goes_to_a_local_model_only_even_when_the_connection_lists_it() -> None:
    connection = _connection(data_classes=["CONFIDENTIAL"])

    require_data_class(connection, "llama3.1:8b", "CONFIDENTIAL", {})
    with pytest.raises(ModelConfigurationError) as refused:
        require_data_class(connection, "qwen:cloud", "CONFIDENTIAL", {})

    assert refused.value.code == "sfx.model.data_class_not_allowed"


@pytest.mark.parametrize("reference", ["OPENAI_API_KEY", "TEAM_MODEL_API_KEY", "secret:llm/openai/api_key"])
def test_a_name_of_a_key_is_taken(reference: str) -> None:
    check_connection(_connection(provider="openai", key_reference=reference), {})


@pytest.mark.parametrize(
    "reference",
    ["abc123", "HOME", "INTERGRAX_HARNESS_API_KEY", "secret:db/password", "secret:llm/UPPER", "env:OPENAI_API_KEY"],
)
def test_anything_else_is_not_a_reference_and_is_not_repeated(reference: str) -> None:
    with pytest.raises(ModelConfigurationError) as refused:
        check_connection(_connection(provider="openai", key_reference=reference), {})

    assert refused.value.code == "sfx.model.key_not_a_reference"
    assert reference not in str(refused.value)


def test_the_cause_comes_from_the_typed_error_never_from_its_text() -> None:
    typed = LLMProviderAuthenticationError(provider="openai", model="m", retriable=False)

    assert failure_of(typed) == "AUTHENTICATION"
    assert failure_of(ValueError("model not found, authentication failed")) == "UNKNOWN"
