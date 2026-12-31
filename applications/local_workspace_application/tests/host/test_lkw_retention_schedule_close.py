# © Artur Czarnecki. All rights reserved.

"""The background worker's retention schedule stops cleanly over the Kafka bus (FIXP)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from local_workspace_application.host.artifact_retention import ArtifactRetentionSweepSchedule
from local_workspace_application.host.message_bus_wiring import create_local_workspace_kafka_message_bus
from local_workspace_application.tests.host.test_lkw_background_foreign_tenant import _DurableKV

pytestmark = pytest.mark.unit

_OPENS = "intergrax.integrations.providers.message_bus.kafka.opens"


class _Producer:
    def publish(self, topic: str, payload: bytes) -> None:
        return None


def test_started_schedule_over_the_kafka_bus_closes_more_than_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(f"{_OPENS}.open_kafka_producer", lambda _config, **_k: _Producer())
    monkeypatch.setattr(f"{_OPENS}.open_kafka_consumer", MagicMock())
    schedule = ArtifactRetentionSweepSchedule(
        lambda: create_local_workspace_kafka_message_bus(tenant_id="host-tenant", kv_store=_DurableKV()),
        tenant_ids=("host-tenant",),
    )

    schedule.start()
    schedule.close()
    schedule.close()
