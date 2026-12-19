# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Braintrust openers."""

from __future__ import annotations

from intergrax.integrations.contracts.observability_backend import ObservabilityBackend
from intergrax.integrations.providers.observability_backend._http_contract import (
    ObservabilityHttpClient,
    ObservabilityHttpClientFactory,
    ObservabilityHttpxClientAdapter,
)
from intergrax.integrations.providers.observability_backend.braintrust.client import BraintrustRestClient
from intergrax.integrations.providers.observability_backend.braintrust.config import BraintrustIntegrationConfig
from intergrax.integrations.providers.observability_backend.braintrust.integration import (
    BraintrustObservabilityIntegration,
)


def _create_http_client(config: BraintrustIntegrationConfig) -> ObservabilityHttpClient:
    from intergrax.utils.egress_http_clients import build_egress_client

    timeout = float(config.timeout_seconds or 30.0)
    return ObservabilityHttpxClientAdapter(
        build_egress_client(
            base_url=config.base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {config.api_key}", "Accept": "application/json"},
            timeout=timeout,
        )
    )


def open_braintrust_rest_client(
    config: BraintrustIntegrationConfig,
    *,
    http_client: ObservabilityHttpClient | None = None,
    http_client_factory: ObservabilityHttpClientFactory[BraintrustIntegrationConfig] | None = None,
) -> BraintrustRestClient:
    if http_client is None:
        factory = http_client_factory or _create_http_client
        http_client = factory(config)
    return BraintrustRestClient(config, http_client=http_client)


def open_braintrust_observability_backend(
    config: BraintrustIntegrationConfig,
    *,
    implementation: ObservabilityBackend | None = None,
    client: BraintrustRestClient | None = None,
    http_client: ObservabilityHttpClient | None = None,
    http_client_factory: ObservabilityHttpClientFactory[BraintrustIntegrationConfig] | None = None,
) -> ObservabilityBackend:
    if implementation is not None:
        return implementation
    rest_client = client or open_braintrust_rest_client(
        config,
        http_client=http_client,
        http_client_factory=http_client_factory,
    )
    return BraintrustObservabilityIntegration.from_client(rest_client)
