# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Elasticsearch observability vendor integration (INTEGRATIONS-2C · INTEGRATIONS-2E runtime cutover)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import PrivateAttr

from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.observability_backend import (
    LogSearchBackend,
    LogSearchRequest,
    LogSearchResult,
    MetricQueryResult,
    TraceQueryResult,
)
from intergrax.integrations.providers.observability_backend._catalog_client import (
    ObservabilityCatalogClient,
    require_observability_catalog_client,
)
from intergrax.runtime.integrations.observability import (
    ObservabilityVendorIntegrationConfig,
    ObservabilityVendorIntegrationContract,
    ObservabilityVendorPayload,
    ObservabilityVendorSignal,
)

ELASTICSEARCH_OBSERVABILITY_PROVIDER_ID = "elasticsearch"

_ELASTICSEARCH_SUPPORTED_SIGNALS: tuple[ObservabilityVendorSignal, ...] = (
    ObservabilityVendorSignal.EVENTS,
    ObservabilityVendorSignal.LOGS,
    ObservabilityVendorSignal.TRACES,
    ObservabilityVendorSignal.METRICS,
    ObservabilityVendorSignal.PROBLEMS,
)

ELASTICSEARCH_SUPPORTED_SIGNALS = _ELASTICSEARCH_SUPPORTED_SIGNALS


class ElasticsearchObservabilityIntegrationConfig(ObservabilityVendorIntegrationConfig):
    """Typed config for Elasticsearch observability vendor integration."""

    pass


@runtime_checkable
class ElasticsearchObservabilityTransport(Protocol):
    """Injectable delivery facade — no vendor SDK or network I/O in the integration class."""

    async def send_observability_payload(self, payload: ObservabilityVendorPayload) -> None:
        """Deliver a policy-sanitized vendor payload to Elasticsearch."""


class ElasticsearchObservabilityIntegration(
    ObservabilityVendorIntegrationContract[ElasticsearchObservabilityIntegrationConfig]
):
    """
    Single public Elasticsearch observability entrypoint.

    Legacy catalog factory (create_elasticsearch_integration) owns catalog query behavior;
    legacy factories use from_client().
    """

    config: ElasticsearchObservabilityIntegrationConfig = ElasticsearchObservabilityIntegrationConfig()
    _transport: ElasticsearchObservabilityTransport | None = PrivateAttr(default=None)
    _client: ObservabilityCatalogClient | None = PrivateAttr(default=None)

    @classmethod
    def from_client(
        cls,
        client: ObservabilityCatalogClient,
        *,
        enabled: bool = True,
        supported_signals: tuple[ObservabilityVendorSignal, ...] | None = None,
    ) -> ElasticsearchObservabilityIntegration:
        signals = supported_signals or ELASTICSEARCH_SUPPORTED_SIGNALS
        integration = cls.for_provider(
            provider_id=ELASTICSEARCH_OBSERVABILITY_PROVIDER_ID,
            supported_signals=signals,
            display_name="Elasticsearch",
            config=ElasticsearchObservabilityIntegrationConfig(enabled=enabled),
        )
        integration._client = client
        return integration

    @property
    def client(self) -> ObservabilityCatalogClient | None:
        return self._client

    def query_instant(self, query: str, *, eval_time: float | None = None) -> MetricQueryResult:
        return self._require_client().query_instant(query, eval_time=eval_time)

    def query_range(
        self,
        query: str,
        *,
        start: float,
        end: float,
        step: str = "15s",
    ) -> MetricQueryResult:
        return self._require_client().query_range(
            query,
            start=start,
            end=end,
            step=step,
        )

    def query_traces(
        self,
        *,
        limit: int = 20,
        name: str | None = None,
    ) -> TraceQueryResult:
        return self._require_client().query_traces(limit=limit, name=name)

    def search_logs(self, request: LogSearchRequest) -> LogSearchResult:
        client = self._require_client()
        if not isinstance(client, LogSearchBackend):
            raise IntegrationConfigurationError(
                f"{type(self).__name__} catalog client does not support search_logs",
            )
        return client.search_logs(request)

    @property
    def rest_client(self) -> ObservabilityCatalogClient:
        return self._require_client()

    def _require_client(self) -> ObservabilityCatalogClient:
        return require_observability_catalog_client(self, self._client)

    @classmethod
    def from_transport(
        cls,
        transport: ElasticsearchObservabilityTransport,
        *,
        enabled: bool = False,
        supported_signals: tuple[ObservabilityVendorSignal, ...] | None = None,
    ) -> ElasticsearchObservabilityIntegration:
        integration = cls.for_provider(
            provider_id=ELASTICSEARCH_OBSERVABILITY_PROVIDER_ID,
            supported_signals=supported_signals or ELASTICSEARCH_SUPPORTED_SIGNALS,
            display_name="Elasticsearch",
            config=ElasticsearchObservabilityIntegrationConfig(enabled=enabled),
        )
        integration._transport = transport
        return integration

    @property
    def transport(self) -> ElasticsearchObservabilityTransport | None:
        return self._transport

    async def deliver_payload(self, payload: ObservabilityVendorPayload) -> None:
        if self._transport is None:
            msg = "ElasticsearchObservabilityIntegration requires an injected transport for delivery"
            raise RuntimeError(msg)
        await self._transport.send_observability_payload(payload)
