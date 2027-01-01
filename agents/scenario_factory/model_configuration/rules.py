# © Artur Czarnecki. All rights reserved.

"""What a connection may say: a catalog provider, a reference instead of a key, allowed data classes."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final, get_args
from urllib.parse import urlsplit

from intergrax.contracts.data_classification import DataClassification as PlatformClassification
from intergrax.llm_adapters.llm_provider_registry import LLMAdapterRegistry
from intergrax.runtime.architecture.data_classification_enforcement import (
    DataClassificationPolicyError,
    assert_data_export_allowed,
)

from ..contracts import DataClassification
from .contracts import ModelConnection
from .errors import ModelConfigurationError

#: Providers the operator runs; only these take a server address.
LOCAL_PROVIDERS: Final = frozenset({"ollama", "vllm", "llama_cpp"})
#: The variables the platform adapters read the address of a local server from.
ENDPOINT_VARIABLES: Final = {
    "ollama": "OLLAMA_HOST",
    "vllm": "INTERGRAX_DEFAULT_VLLM_BASE_URL",
    "llama_cpp": "INTERGRAX_DEFAULT_LLAMA_CPP_BASE_URL",
}
_LOOPBACK: Final = frozenset({"localhost", "127.0.0.1", "::1"})
#: An ``_API_KEY`` variable only, so that no other secret of the host can be sent to a provider.
_VARIABLE: Final = re.compile(r"(?!INTERGRAX_)[A-Z][A-Z0-9_]{0,119}_API_KEY")
SECRET_PREFIX: Final = "secret:"
_SECRET_PATH: Final = re.compile(r"llm/[a-z0-9_-]{1,64}(?:/[a-z0-9_-]{1,64}){0,3}")


def catalog_providers() -> tuple[str, ...]:
    return tuple(LLMAdapterRegistry.registered_providers())


def _endpoint_host(endpoint: str) -> str | None:
    """The host of an ``http(s)`` address without user, query or fragment; else ``None``."""
    try:
        parts = urlsplit(endpoint if "//" in endpoint else f"http://{endpoint}")
        host, _ = parts.hostname, parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or "@" in parts.netloc or parts.query or parts.fragment:
        return None
    return host


def is_local(connection: ModelConnection, model: str, environment: Mapping[str, str]) -> bool:
    """Whether the text stays on this machine: a local provider on a loopback address."""
    if connection.provider not in LOCAL_PROVIDERS or model.endswith("cloud"):
        return False
    address = connection.endpoint or environment.get(ENDPOINT_VARIABLES[connection.provider], "").strip()
    return not address or _endpoint_host(address) in _LOOPBACK


def require_data_class(
    connection: ModelConnection, model: str, data_class: DataClassification, environment: Mapping[str, str]
) -> None:
    """Refuse before any text is sent: the connection's own list, then the platform export rule."""
    where = f"{connection.connection_id} ({connection.provider}, model {model})"
    if data_class not in connection.data_classes:
        raise ModelConfigurationError(
            "sfx.model.data_class_not_allowed",
            f"{data_class} data may not be sent to {where}; allow the class on that provider or assign another",
        )
    try:
        assert_data_export_allowed(
            PlatformClassification(data_class.lower()), external_llm=not is_local(connection, model, environment)
        )
    except DataClassificationPolicyError:
        raise ModelConfigurationError(
            "sfx.model.data_class_not_allowed",
            f"{data_class} data may not leave this machine, and {where} is external; assign a local model",
        ) from None


def check_connection(connection: ModelConnection, environment: Mapping[str, str]) -> None:
    """Refuse a connection that cannot be stored; a refused value is never echoed."""
    if connection.provider not in catalog_providers():
        raise ModelConfigurationError(
            "sfx.model.provider_unknown", "the platform catalog has no such provider; choose one of the list"
        )
    reference = connection.key_reference
    if reference is not None:
        secret = reference.removeprefix(SECRET_PREFIX)
        named = _SECRET_PATH.fullmatch(secret) if reference.startswith(SECRET_PREFIX) else None
        if named is None and _VARIABLE.fullmatch(reference) is None:
            raise ModelConfigurationError(
                "sfx.model.key_not_a_reference",
                "the key field takes the name of an environment variable ending in _API_KEY, or secret:llm/..., "
                "never a key itself; put the key into that variable on the host",
            )
    if connection.endpoint is not None:
        if connection.provider not in LOCAL_PROVIDERS:
            raise ModelConfigurationError(
                "sfx.model.endpoint_not_supported",
                f"only {', '.join(sorted(LOCAL_PROVIDERS))} take a server address; leave it empty",
            )
        if _endpoint_host(connection.endpoint) is None:
            raise ModelConfigurationError(
                "sfx.model.endpoint_invalid", "give an http or https address without user, query or fragment"
            )
        if reference is not None:
            raise ModelConfigurationError(
                "sfx.model.key_with_endpoint",
                "a key is not sent to an address typed here; leave the key or the address empty",
            )
    if not connection.data_classes:
        raise ModelConfigurationError("sfx.model.data_class_missing", "name at least one data class")


def require_storable_classes(connection: ModelConnection, environment: Mapping[str, str]) -> None:
    """An external connection may not even be declared open to data the platform keeps inside."""
    for data_class in get_args(DataClassification):
        if data_class in connection.data_classes:
            require_data_class(connection, "unassigned", data_class, environment)
