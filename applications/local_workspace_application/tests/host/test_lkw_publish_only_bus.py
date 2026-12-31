# © Artur Czarnecki. All rights reserved.

"""A bus that only publishes joins no consumer group (FIXM-F7)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.queueing.contracts.task_queue import TaskRequest

from local_workspace_application.host.message_bus_wiring import create_local_workspace_kafka_message_bus
from local_workspace_application.tests.host.test_lkw_background_foreign_tenant import _DurableKV

pytestmark = pytest.mark.unit

_OPENS = "intergrax.integrations.providers.message_bus.kafka.opens"
_BUNDLE = "intergrax.integrations.providers.message_bus.kafka.bundle"


def test_the_bus_of_a_host_publishes_without_opening_a_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    producer = MagicMock()
    opened: list[object] = []

    def _open_consumer(*args: object, **kwargs: object) -> MagicMock:
        opened.append((args, kwargs))
        return MagicMock()

    for module in (_OPENS, _BUNDLE):
        monkeypatch.setattr(f"{module}.open_kafka_producer", lambda _config, **_k: producer)
        monkeypatch.setattr(f"{module}.open_kafka_consumer", _open_consumer)

    bus = create_local_workspace_kafka_message_bus(tenant_id="host-tenant", kv_store=_DurableKV())
    bus.enqueue(TaskRequest(tenant_id="host-tenant", run_id="r", task_name="t", payload=b""))

    assert producer.publish.called
    assert opened == []
