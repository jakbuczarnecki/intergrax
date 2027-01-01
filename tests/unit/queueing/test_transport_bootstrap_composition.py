# © Artur Czarnecki. All rights reserved.

"""``build_transport`` composition forwards the caller's causal evidence authority."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from intergrax.queueing.worker.registry import TaskExecutionRegistry
from intergrax.runtime.transport.bootstrap import build_transport
from intergrax.runtime.transport.config import (
    KafkaTransportConfig,
    RabbitMQTransportConfig,
    TransportConfig,
)
from tests.unit.queueing.worker.dispatcher_test_kv import (
    DispatcherTestKVStore,
    dispatcher_test_causal_persistence,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("config", "builder"),
    [
        (
            TransportConfig(
                backend="kafka",
                kafka=KafkaTransportConfig(bootstrap_servers="localhost:9092"),
            ),
            "intergrax.integrations.providers.message_bus.kafka.bundle.build_kafka_transport",
        ),
        (
            TransportConfig(
                backend="rabbitmq",
                rabbitmq=RabbitMQTransportConfig(
                    host="localhost",
                    username="user",
                    password="unused",
                ),
            ),
            "intergrax.integrations.providers.message_bus.rabbitmq.bundle.build_rabbitmq_transport",
        ),
    ],
    ids=["kafka", "rabbitmq"],
)
def test_build_transport_forwards_causal_evidence_persistence(
    config: TransportConfig,
    builder: str,
) -> None:
    causal_evidence = dispatcher_test_causal_persistence()
    bundle = MagicMock()

    with patch(builder, autospec=True, return_value=bundle) as provider_builder:
        built = build_transport(
            config=config,
            execution_registry=TaskExecutionRegistry(),
            kv_store=DispatcherTestKVStore(),
            idempotency_store=None,
            queue_name="queue",
            causal_evidence_persistence=causal_evidence,
            tenant_coverage=None,
        )

    assert built is bundle
    assert provider_builder.call_args.kwargs["causal_evidence_persistence"] is causal_evidence
