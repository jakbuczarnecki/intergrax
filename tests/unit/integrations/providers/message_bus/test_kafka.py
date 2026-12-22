# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Unit tests for Kafka integration provider (Phase M.4)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations._shared.conformance import assert_message_bus
from intergrax.integrations.contracts.base import IntegrationCategory, IntegrationConfigurationError
from intergrax.integrations.providers.message_bus.kafka.bundle import (
    KafkaIntegrationBundle,
    create_kafka_integration,
    create_kafka_message_bus,
)
from intergrax.integrations.providers.message_bus.kafka.integration import (
    KafkaMessageBusIntegration,
)
from intergrax.integrations.providers.message_bus.kafka.register import register_kafka_integration
from intergrax.integrations.registry.bootstrap import register_default_integrations, reset_default_integrations_state
from intergrax.integrations.registry.catalog import clear_catalog
from intergrax.integrations.registry.factory import resolve
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.queueing.contracts.task_queue import TaskRequest

pytestmark = pytest.mark.unit


def _assert_kafka_message_bus(bus: object) -> None:
    assert_message_bus(bus)
    handle = bus.enqueue(
        TaskRequest(
            tenant_id="t1",
            run_id="r1",
            task_name="x",
            payload=b"p",
            idempotency_key=None,
        )
    )
    assert handle.provider == "kafka"


class InMemoryKVStore(DistributedKVStore):
    def __init__(self) -> None:
        self._data: dict[tuple[str, str], bytes] = {}

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return self._data.get((tenant_id, key))

    def set(
        self,
        tenant_id: str,
        key: str,
        value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        self._data[(tenant_id, key)] = value

    def delete(self, tenant_id: str, key: str) -> None:
        self._data.pop((tenant_id, key), None)

    def compare_and_set(
        self,
        tenant_id: str,
        key: str,
        expected: bytes | None,
        new_value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        current = self.get(tenant_id, key)
        if expected is None and current is not None:
            return False
        if expected is not None and current != expected:
            return False
        self.set(tenant_id, key, new_value, ttl_seconds=ttl_seconds)
        return True


@pytest.fixture(autouse=True)
def _clean_catalog() -> None:
    clear_catalog()
    reset_default_integrations_state()
    yield
    clear_catalog()
    reset_default_integrations_state()


@pytest.fixture
def kv_store() -> InMemoryKVStore:
    return InMemoryKVStore()


@pytest.fixture
def mock_producer() -> MagicMock:
    return MagicMock()


def test_create_kafka_integration_bundle(kv_store: InMemoryKVStore, mock_producer: MagicMock) -> None:
    bundle = create_kafka_integration(
        kv_store=kv_store,
        topic="lab-tasks",
        producer=mock_producer,
        consumer=MagicMock(),
    )

    assert isinstance(bundle, KafkaIntegrationBundle)
    _assert_kafka_message_bus(bundle.message_bus)
    assert bundle.config.topic == "lab-tasks"
    assert bundle.kv_store is kv_store


def test_create_kafka_message_bus_requires_kv_store(mock_producer: MagicMock) -> None:
    with pytest.raises(ValueError, match="kv_store"):
        create_kafka_integration(producer=mock_producer)

    bus = create_kafka_message_bus(producer=mock_producer)

    assert isinstance(bus, KafkaMessageBusIntegration)
    assert bus.config.enabled is False
    assert bus.client is None
    with pytest.raises(IntegrationConfigurationError, match="catalog client"):
        bus.publish("topic", b"p")
    mock_producer.assert_not_called()
    assert mock_producer.method_calls == []


def test_register_and_resolve_via_profile(
    kv_store: InMemoryKVStore,
    mock_producer: MagicMock,
) -> None:
    register_kafka_integration()
    profile = IntegrationProfile(message_bus="kafka")

    bus = resolve(
        IntegrationCategory.MESSAGE_BUS,
        profile=profile,
        config={"kv_store": kv_store, "producer": mock_producer, "consumer": MagicMock(), "topic": "test-topic"},
    )

    _assert_kafka_message_bus(bus)


def test_register_default_integrations_includes_kafka(
    kv_store: InMemoryKVStore,
    mock_producer: MagicMock,
) -> None:
    register_default_integrations()
    profile = IntegrationProfile(message_bus="kafka")

    bus = resolve(
        IntegrationCategory.MESSAGE_BUS,
        profile=profile,
        config={"kv_store": kv_store, "producer": mock_producer, "consumer": MagicMock()},
    )

    _assert_kafka_message_bus(bus)
