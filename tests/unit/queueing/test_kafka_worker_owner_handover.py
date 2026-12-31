# © Artur Czarnecki. All rights reserved.

"""A Kafka worker hands a message it must not serve to its owner's topic (FIXJ-J1)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.integrations.providers.message_bus.kafka.config import KafkaIntegrationConfig
from intergrax.queueing.providers.kafka.kafka_worker import KafkaWorker

pytestmark = pytest.mark.unit

_MESSAGE = json.dumps(
    {"task_id": "t", "tenant_id": "owner", "run_id": "r", "task_name": "job", "payload": "%not-base64%"}
).encode()


def _worker(consumer: Any, producer: Any, kv: Any, **kwargs: Any) -> KafkaWorker:
    return KafkaWorker(
        consumer=consumer,
        registry=MagicMock(),
        kv_store=kv,
        config=KafkaIntegrationConfig(),
        identity_persistence=MagicMock(),
        causal_evidence_persistence=MagicMock(),
        attempt_lifecycle=MagicMock(),
        execution_terminal=MagicMock(),
        producer=producer,
        owner_topic=lambda tenant_id, task_name: f"tasks-of-{tenant_id}-{task_name}",
        **kwargs,
    )


def test_handover_publishes_before_commit_and_records_nothing() -> None:
    calls = MagicMock()
    worker = _worker(calls.consumer, calls.producer, calls.kv)

    worker._handle(_MESSAGE)

    handover = [name for name, _args, _kwargs in calls.mock_calls if name.split(".")[0] in ("producer", "kv")]
    assert handover == ["producer.publish"]
    calls.producer.publish.assert_called_once_with(topic="tasks-of-owner-job", payload=_MESSAGE)
    calls.consumer.commit.assert_called_once_with()


def test_failed_handover_does_not_commit() -> None:
    consumer, producer, kv = MagicMock(), MagicMock(), MagicMock()
    producer.publish.side_effect = RuntimeError("broker_unavailable")

    with pytest.raises(RuntimeError, match="broker_unavailable"):
        _worker(consumer, producer, kv)._handle(_MESSAGE)

    consumer.commit.assert_not_called()
    assert kv.mock_calls == []


def test_handover_without_a_producer_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="needs a producer"):
        _worker(MagicMock(), None, MagicMock())
