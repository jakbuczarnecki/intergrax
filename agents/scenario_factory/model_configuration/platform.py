# © Artur Czarnecki. All rights reserved.

"""Adapters of the platform registry for a choice, and the connection test with a named cause."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from intergrax.integrations.contracts.secrets_store import SecretsStore
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.contracts.llm_profile import LLMProfile
from intergrax.llm_adapters.contracts.provider_error import LLMProviderError
from intergrax.llm_adapters.contracts.serialized_value import JsonValue
from intergrax.llm_adapters.registry.failover_adapter import FailoverLLMAdapter
from intergrax.llm_adapters.registry.failover_policy import default_failover_policy
from intergrax.llm_adapters.registry.profile import create_adapter
from intergrax.llm_adapters.registry.registration_contract import LLMAdapterDependencyError
from intergrax.llm_adapters.registry.secrets import api_key_env_for_provider

from ..contracts.intent import ModelFailure
from ..intake.masking import masked_logger
from .contracts import ModelConnection
from .errors import ModelConfigurationError
from .rules import SECRET_PREFIX

#: The whole text of a connection test; it never carries data of a scenario.
_TEST_QUESTION: Final = "Reply with the word OK."
_LOGGER = masked_logger(__name__)

#: What the person does about each cause.
ADVICE: Final[dict[ModelFailure, str]] = {
    "KEY_MISSING": "set the key in the named variable or secret on the host",
    "DEPENDENCY_MISSING": "install the platform extra of this provider on the host",
    "AUTHENTICATION": "the provider refused the key; check the key behind the reference",
    "PERMISSION": "the key may not use this model",
    "MODEL_NOT_FOUND": "the provider has no such model; check the model name",
    "CONNECTION": "the provider cannot be reached; check the address and that the server runs",
    "TIMEOUT": "the provider did not answer in time; check it or raise the timeout",
    "RATE_LIMIT": "the provider limits the calls; try again later",
    "QUOTA_EXHAUSTED": "the quota of the provider account is used up",
    "OVERLOADED": "the provider is overloaded; try again later",
    "SERVER_ERROR": "the provider failed; try again later",
    "INVALID_REQUEST": "the provider refused the request; check the model supports chat",
    "UNKNOWN": "see the host log for the type of the failure",
}

AdapterFactory = Callable[[LLMProfile, Mapping[str, str] | None], LLMAdapter]


def platform_adapter(profile: LLMProfile, secrets: Mapping[str, str] | None) -> LLMAdapter:
    return create_adapter(profile, secrets=secrets)


@dataclass(frozen=True)
class KeySources:
    environment: Mapping[str, str]
    secrets_store: SecretsStore | None = None


def failure_of(error: Exception) -> ModelFailure:
    """The cause of a platform or provider error; its message may quote a key and is never read."""
    if isinstance(error, ModelConfigurationError):
        return "KEY_MISSING"
    if isinstance(error, LLMAdapterDependencyError):
        return "DEPENDENCY_MISSING"
    if isinstance(error, LLMProviderError):
        return _CATEGORIES.get(error.category.value, "UNKNOWN")
    if isinstance(error, TimeoutError):
        return "TIMEOUT"
    if isinstance(error, ConnectionError):
        return "CONNECTION"
    return "UNKNOWN"


_CATEGORIES: Final[dict[str, ModelFailure]] = {item.lower(): item for item in ADVICE}


def _key(connection: ModelConnection, keys: KeySources) -> Mapping[str, str] | None:
    """The key behind the reference, only for the moment of building the adapter."""
    reference = connection.key_reference
    if reference is None:
        reference = api_key_env_for_provider(connection.provider)
        if reference is None:
            return None
    if reference.startswith(SECRET_PREFIX):
        if keys.secrets_store is None:
            raise ModelConfigurationError(
                "sfx.model.secret_store_unbound",
                "this host has no secrets store; name an environment variable instead",
            )
        value = keys.secrets_store.get_secret(reference.removeprefix(SECRET_PREFIX))
    else:
        value = keys.environment.get(reference)
    if value is None or not str(value).strip():
        raise ModelConfigurationError("sfx.model.key_missing", f"no key is behind {reference}; {ADVICE['KEY_MISSING']}")
    return {"api_key": str(value).strip()}


def build_adapter(connection: ModelConnection, model: str, keys: KeySources, factory: AdapterFactory) -> LLMAdapter:
    options: dict[str, JsonValue] = {
        "timeout_sec": float(connection.timeout_seconds),
        "max_retries": connection.max_retries,
    }
    if connection.endpoint is not None:
        options["base_url"] = connection.endpoint
    profile = LLMProfile(provider=connection.provider, model=model, options=options)
    return factory(profile, _key(connection, keys))


def build_chain(
    choices: Sequence[tuple[ModelConnection, str]], keys: KeySources, factory: AdapterFactory
) -> LLMAdapter:
    """The first choice; with replacements, the platform failover adapter in the stated order."""
    adapters: list[LLMAdapter] = []
    for connection, model in choices:
        try:
            adapters.append(build_adapter(connection, model, keys, factory))
        except ModelConfigurationError:
            raise
        except Exception as error:  # a provider's constructor may quote the key it was given
            cause = failure_of(error)
            raise ModelConfigurationError(
                "sfx.model.unusable",
                f"{connection.provider} model {model} cannot be used: {cause}; {ADVICE[cause]}",
            ) from None
    if len(adapters) == 1:
        return adapters[0]
    names = [f"{item.provider}:{model}" for item, model in choices]
    return FailoverLLMAdapter(adapters, profile_ids=names, failover_policy=default_failover_policy())


@dataclass(frozen=True)
class ConnectionTest:
    passed: bool
    cause: ModelFailure | None = None


def test_connection(
    connection: ModelConnection, model: str, keys: KeySources, factory: AdapterFactory
) -> ConnectionTest:
    """One fixed short question, no data of any scenario; no retry and no replacement."""
    try:
        adapter = build_adapter(connection.model_copy(update={"max_retries": 0}), model, keys, factory)
        adapter.generate_messages([ChatMessage(role="user", content=_TEST_QUESTION)], max_tokens=16)
    except Exception as error:  # every provider failure becomes a named cause
        cause = failure_of(error)
        _LOGGER.warning(
            "model connection test failed: provider=%s model=%s cause=%s error=%s",
            connection.provider,
            model,
            cause,
            type(error).__name__,
        )
        return ConnectionTest(False, cause)
    return ConnectionTest(True)
