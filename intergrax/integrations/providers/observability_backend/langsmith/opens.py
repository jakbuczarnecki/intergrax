# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""LangSmith openers."""

from __future__ import annotations

from intergrax.integrations.contracts.observability_backend import ObservabilityBackend
from intergrax.integrations.providers.observability_backend._http_contract import (
    ObservabilityHttpClient,
    ObservabilityHttpClientFactory,
    ObservabilityHttpxClientAdapter,
)
from intergrax.integrations.providers.observability_backend.langsmith.client import LangSmithRestClient
from intergrax.integrations.providers.observability_backend.langsmith.config import (
    DEFAULT_TIMEOUT_SECONDS,
    LangSmithIntegrationConfig,
)
from intergrax.integrations.providers.observability_backend.langsmith.integration import (
    LangsmithObservabilityIntegration,
)


def _create_http_client(config: LangSmithIntegrationConfig) -> ObservabilityHttpClient:
    from intergrax.utils.egress_http_clients import build_egress_client

    timeout = float(config.timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
    return ObservabilityHttpxClientAdapter(
        build_egress_client(
            base_url=config.base_url.rstrip("/"),
            headers={"x-api-key": config.api_key, "Accept": "application/json"},
            timeout=timeout,
        )
    )


def open_langsmith_rest_client(
    config: LangSmithIntegrationConfig,
    *,
    http_client: ObservabilityHttpClient | None = None,
    http_client_factory: ObservabilityHttpClientFactory[LangSmithIntegrationConfig] | None = None,
) -> LangSmithRestClient:
    if http_client is None:
        factory = http_client_factory or _create_http_client
        http_client = factory(config)
    return LangSmithRestClient(config, http_client=http_client)


def open_langsmith_observability_backend(
    config: LangSmithIntegrationConfig,
    *,
    implementation: ObservabilityBackend | None = None,
    client: LangSmithRestClient | None = None,
    http_client: ObservabilityHttpClient | None = None,
    http_client_factory: ObservabilityHttpClientFactory[LangSmithIntegrationConfig] | None = None,
) -> ObservabilityBackend:
    if implementation is not None:
        return implementation
    rest_client = client or open_langsmith_rest_client(
        config,
        http_client=http_client,
        http_client_factory=http_client_factory,
    )
    return LangsmithObservabilityIntegration.from_client(rest_client)
