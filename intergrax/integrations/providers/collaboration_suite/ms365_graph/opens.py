# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""
Low-level MS365 Graph openers — internal to the ms365_graph integration package.

Only this module may construct ``httpx.Client`` / ``GraphRestClient`` for Graph.
All composition roots use ``bundle.create_ms365_graph_*`` or
``profile.resolve(COLLABORATION_SUITE)``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from intergrax.contracts.background_egress_guard import assert_outbound_egress_permitted
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.collaboration_suite import CollaborationSuite
from intergrax.integrations.providers.collaboration_suite.ms365_graph.adapter import _Ms365GraphCollaborationSuite
from intergrax.integrations.providers.collaboration_suite.ms365_graph.client import GraphRestClient
from intergrax.integrations.providers.collaboration_suite.ms365_graph.config import (
    DEFAULT_TIMEOUT_SECONDS,
    Ms365GraphIntegrationConfig,
)
from intergrax.integrations.providers.collaboration_suite.ms365_graph.integration import (
    Ms365GraphCollaborationSuiteIntegration,
)


def _fetch_access_token(config: Ms365GraphIntegrationConfig) -> str:
    import httpx

    timeout = float(config.timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
    assert_outbound_egress_permitted(config.token_url)
    response = httpx.post(
        config.token_url,
        data={
            "client_id": config.client_id,
            "client_secret": config.client_secret,
            "scope": "https://graph.microsoft.com/.default",
            "grant_type": "client_credentials",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise IntegrationConfigurationError("Unexpected MS365 token response")
    token = payload.get("access_token")
    if not isinstance(token, str) or not token:
        raise IntegrationConfigurationError("MS365 token response missing access_token")
    return token


def _create_http_client(config: Ms365GraphIntegrationConfig) -> Any:
    from intergrax.utils.egress_http_clients import build_egress_client

    token = _fetch_access_token(config)
    timeout = float(config.timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
    return build_egress_client(
        base_url=config.graph_base_url.rstrip("/"),
        timeout=timeout,
        follow_redirects=False,
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )


def _create_download_http_client(config: Ms365GraphIntegrationConfig) -> Any:
    from intergrax.utils.egress_http_clients import build_egress_client

    timeout = float(config.timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
    return build_egress_client(
        timeout=timeout,
        follow_redirects=False,
        headers={
            "Accept": "application/octet-stream",
        },
    )


def open_graph_rest_client(
    config: Ms365GraphIntegrationConfig,
    *,
    http_client: Any | None = None,
    http_client_factory: Callable[[Ms365GraphIntegrationConfig], Any] | None = None,
    access_token: str | None = None,
    download_http_client: Any | None = None,
    download_http_client_factory: Callable[[Ms365GraphIntegrationConfig], Any] | None = None,
) -> GraphRestClient:
    created_graph_client = False
    if http_client is None:
        created_graph_client = True
        if access_token is not None:
            from intergrax.utils.egress_http_clients import build_egress_client

            timeout = float(config.timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
            http_client = build_egress_client(
                base_url=config.graph_base_url.rstrip("/"),
                timeout=timeout,
                follow_redirects=False,
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {access_token}",
                },
            )
        else:
            factory = http_client_factory or _create_http_client
            http_client = factory(config)
    if created_graph_client and download_http_client is None:
        download_factory = download_http_client_factory or _create_download_http_client
        download_http_client = download_factory(config)
    return GraphRestClient(
        config,
        http_client=http_client,
        download_http_client=download_http_client,
    )


def open_ms365_graph_collaboration_suite(
    config: Ms365GraphIntegrationConfig,
    *,
    implementation: CollaborationSuite | None = None,
    client: GraphRestClient | None = None,
    http_client: Any | None = None,
    http_client_factory: Callable[[Ms365GraphIntegrationConfig], Any] | None = None,
    access_token: str | None = None,
    download_http_client: Any | None = None,
    download_http_client_factory: Callable[[Ms365GraphIntegrationConfig], Any] | None = None,
) -> Ms365GraphCollaborationSuiteIntegration:
    if implementation is not None:
        if isinstance(implementation, Ms365GraphCollaborationSuiteIntegration):
            return implementation
        return Ms365GraphCollaborationSuiteIntegration.from_client(implementation)
    rest_client = client or open_graph_rest_client(
        config,
        http_client=http_client,
        http_client_factory=http_client_factory,
        access_token=access_token,
        download_http_client=download_http_client,
        download_http_client_factory=download_http_client_factory,
    )
    return Ms365GraphCollaborationSuiteIntegration.from_client(_Ms365GraphCollaborationSuite(rest_client))
