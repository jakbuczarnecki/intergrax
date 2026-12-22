# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from confluent_kafka import Consumer, KafkaError, KafkaException, Message

from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.providers.kafka.kafka_delivery import KafkaMessagePosition

_LOGGER = logging.getLogger(__name__)

# Broker conditions that resolve on their own (topic being auto-created, leader or
# coordinator moving, connection lost). librdkafka sets retriable() only on
# transactional producer errors, so consumer errors have to be listed by code.
_TRANSIENT_ERROR_CODES = frozenset(
    {
        KafkaError.UNKNOWN_TOPIC_OR_PART,
        KafkaError.LEADER_NOT_AVAILABLE,
        KafkaError.NOT_COORDINATOR,
        KafkaError.COORDINATOR_NOT_AVAILABLE,
        KafkaError.COORDINATOR_LOAD_IN_PROGRESS,
        KafkaError.REQUEST_TIMED_OUT,
        KafkaError.NETWORK_EXCEPTION,
        KafkaError._TRANSPORT,
        KafkaError._ALL_BROKERS_DOWN,
        KafkaError._TIMED_OUT,
    }
)
_DEFAULT_TRANSIENT_GRACE_SECONDS = 30.0
_METADATA_TIMEOUT_SECONDS = 5.0


def _is_transient(error: KafkaError) -> bool:
    if error.fatal():
        return False
    return error.retriable() or error.code() in _TRANSIENT_ERROR_CODES


class ConfluentKafkaMessageConsumer(MessageConsumer):
    """
    Production-grade Kafka MessageConsumer implementation
    based on confluent-kafka (librdkafka).

    This adapter:
    - isolates vendor API
    - returns raw bytes only
    - does not expose confluent types outside
    """

    def __init__(
        self,
        *,
        bootstrap_servers: str,
        group_id: str,
        topic: str,
        extra_config: dict[str, str] | None = None,
        transient_grace_seconds: float = _DEFAULT_TRANSIENT_GRACE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        config: dict[str, str] = {
            "bootstrap.servers": bootstrap_servers,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": "false",
        }

        if extra_config:
            config.update(extra_config)

        self._consumer: Consumer = Consumer(config)
        self._topic: str = topic
        self._last_message: Message | None = None
        self._transient_grace_seconds = transient_grace_seconds
        self._clock = clock
        self._sleep = sleep
        self._transient_error: KafkaError | None = None
        self._transient_since = 0.0
        self._transient_warned_at: float | None = None

        self._consumer.subscribe([self._topic])

    def poll(self, *, timeout_seconds: float) -> bytes | None:
        """
        Retrieve next message payload from Kafka.

        Args:
            timeout_seconds: Maximum time to wait for a message.

        Returns:
            - bytes payload if message available
            - None if no message available, including while a transient
              broker condition is within its grace period

        Raises:
            KafkaException: on any non-transient error, or when a transient
                condition outlasts the grace period and the topic is still
                not available.
        """

        deadline = self._clock() + timeout_seconds
        msg = self._consumer.poll(timeout=timeout_seconds)

        if msg is None:
            self._enforce_transient_grace()
            return None

        error = msg.error()
        if error:
            if not _is_transient(error):
                raise KafkaException(error)
            self._record_transient_error(error)
            self._enforce_transient_grace()
            # The error returns at once: spend the rest of the poll budget here
            # so the caller's loop does not spin.
            remaining = deadline - self._clock()
            if remaining > 0:
                self._sleep(remaining)
            return None

        self._transient_error = None
        self._last_message = msg
        value: bytes | None = msg.value()

        return value

    def _record_transient_error(self, error: KafkaError) -> None:
        now = self._clock()
        if self._transient_error is None:
            self._transient_since = now
        self._transient_error = error
        if self._transient_warned_at is None or now - self._transient_warned_at >= self._transient_grace_seconds:
            self._transient_warned_at = now
            _LOGGER.warning(
                "Kafka consumer poll hit transient error %s; retrying for up to %.0f s",
                error.name(),
                self._transient_grace_seconds,
            )

    def _enforce_transient_grace(self) -> None:
        # librdkafka reports an unavailable subscribed topic only once and then
        # returns empty polls, so the grace period has to be checked against
        # broker metadata rather than by waiting for the error to repeat.
        error = self._transient_error
        if error is None or self._clock() - self._transient_since < self._transient_grace_seconds:
            return
        # All-topics request: naming the topic could auto-create it.
        topic = self._consumer.list_topics(timeout=_METADATA_TIMEOUT_SECONDS).topics.get(self._topic)
        if topic is None or topic.error is not None:
            raise KafkaException(error)
        self._transient_error = None

    def last_message_position(self) -> KafkaMessagePosition | None:
        """Position of the polled, not yet committed message; for logs."""
        msg = self._last_message
        if msg is None:
            return None
        return KafkaMessagePosition(topic=msg.topic(), partition=msg.partition(), offset=msg.offset())

    def commit(self) -> None:
        """Commit the last polled message offset after terminal task handling."""
        if self._last_message is None:
            return
        self._consumer.commit(message=self._last_message, asynchronous=False)
        self._last_message = None

    def close(self) -> None:
        self._consumer.close()
