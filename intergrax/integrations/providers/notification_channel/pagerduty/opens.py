# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""PagerDuty openers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from intergrax.integrations.contracts.notification_channel import NotificationChannel
from intergrax.integrations.providers.notification_channel.pagerduty.adapter import _PagerDutyNotificationChannel
from intergrax.integrations.providers.notification_channel.pagerduty.client import PagerDutyEventsClient
from intergrax.integrations.providers.notification_channel.pagerduty.config import PagerDutyIntegrationConfig
from intergrax.integrations.providers.notification_channel.pagerduty.integration import (
    PagerdutyNotificationChannelIntegration,
)


def _create_http_client(config: PagerDutyIntegrationConfig) -> Any:
    from intergrax.utils.egress_http_clients import build_egress_client

    timeout = float(config.timeout_seconds or 30.0)
    return build_egress_client(base_url=config.base_url.rstrip("/"), timeout=timeout)


def open_pagerduty_events_client(
    config: PagerDutyIntegrationConfig,
    *,
    http_client: Any | None = None,
    http_client_factory: Callable[[PagerDutyIntegrationConfig], Any] | None = None,
) -> PagerDutyEventsClient:
    if http_client is None:
        factory = http_client_factory or _create_http_client
        http_client = factory(config)
    return PagerDutyEventsClient(config, http_client=http_client)


def open_pagerduty_notification_channel(
    config: PagerDutyIntegrationConfig,
    *,
    implementation: NotificationChannel | None = None,
    client: PagerDutyEventsClient | None = None,
    http_client: Any | None = None,
    http_client_factory: Callable[[PagerDutyIntegrationConfig], Any] | None = None,
) -> PagerdutyNotificationChannelIntegration:
    if implementation is not None:
        if isinstance(implementation, PagerdutyNotificationChannelIntegration):
            return implementation
        return PagerdutyNotificationChannelIntegration.from_client(implementation)
    events_client = client or open_pagerduty_events_client(
        config,
        http_client=http_client,
        http_client_factory=http_client_factory,
    )
    return PagerdutyNotificationChannelIntegration.from_client(_PagerDutyNotificationChannel(events_client))
