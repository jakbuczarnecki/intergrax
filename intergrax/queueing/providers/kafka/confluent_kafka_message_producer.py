# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import logging

from confluent_kafka import KafkaError, KafkaException, Message, Producer

from intergrax.queueing.contracts.message_producer import MessageProducer, MessageRejectedError

logger = logging.getLogger(__name__)

_FLUSH_TIMEOUT_SECONDS = 10.0

# Refusals that belong to the record. Anything else (outage, timeout, ACL, missing topic)
# can be fixed around the same record, so it stays a plain RuntimeError.
_RECORD_REJECTED_ERRORS = frozenset(
    {
        "INVALID_MSG",
        "INVALID_MSG_SIZE",
        "INVALID_RECORD",
        "MSG_SIZE_TOO_LARGE",
        "POLICY_VIOLATION",
        "RECORD_LIST_TOO_LARGE",
    }
)


def _delivery_failure(topic: str, error: KafkaError) -> RuntimeError:
    """Name the broker's error without the payload and without a vendor type."""
    name = error.name()
    text = f"Kafka producer failed to deliver to topic {topic}: {name} (code {error.code()})"
    if name in _RECORD_REJECTED_ERRORS:
        return MessageRejectedError(text, topic=topic)
    return RuntimeError(text)


class ConfluentKafkaMessageProducer(MessageProducer):
    """
    Production-grade Kafka MessageProducer implementation
    based on confluent-kafka (librdkafka).

    This adapter:
    - isolates vendor API
    - ensures deterministic publish (flush after produce)
    - does not expose confluent types outside
    """

    def __init__(
        self,
        *,
        bootstrap_servers: str,
        extra_config: dict[str, str] | None = None,
    ) -> None:
        config: dict[str, str] = {
            "bootstrap.servers": bootstrap_servers,
            "acks": "all",
            "retries": "3",
        }

        if extra_config:
            config.update(extra_config)

        self._producer: Producer = Producer(config)

    def publish(
        self,
        topic: str,
        payload: bytes,
    ) -> None:
        """
        Publish one message and return only when the broker has confirmed it.

        librdkafka drops a permanently refused message from its queue, so an empty
        queue proves nothing: only this call's delivery callback does. Raises
        RuntimeError (MessageRejectedError when the record itself is refused).
        """

        # One list per call: a late callback of an earlier publish cannot answer this one.
        reports: list[KafkaError | None] = []

        def on_delivery(error: KafkaError | None, message: Message) -> None:
            reports.append(error)

        try:
            self._producer.produce(
                topic=topic,
                value=payload,
                on_delivery=on_delivery,
            )
        except KafkaException as exc:
            raise _delivery_failure(topic, exc.args[0]) from None

        # Serve delivery callbacks (non-blocking)
        self._producer.poll(0)

        # Ensure message is delivered
        remaining: int = self._producer.flush(timeout=_FLUSH_TIMEOUT_SECONDS)

        if not reports:
            raise RuntimeError(
                f"Kafka producer got no delivery report for topic {topic}; {remaining} message(s) still queued"
            )
        if reports[0] is not None:
            raise _delivery_failure(topic, reports[0])

    def flush_pending(self) -> None:
        """
        Send what is still buffered, waiting a bounded time.

        Does not raise for leftovers: the caller is shutting down, and each publish
        has already reported its own failure.
        """
        remaining: int = self._producer.flush(timeout=_FLUSH_TIMEOUT_SECONDS)
        if remaining:
            logger.warning("Kafka producer closed with %s message(s) still queued", remaining)
