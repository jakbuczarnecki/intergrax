# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import threading

import pika
from pika.adapters.blocking_connection import BlockingChannel

from intergrax.queueing.contracts.message_producer import MessageProducer
from intergrax.queueing.providers.rabbitmq.rabbitmq_channel import (
    RabbitMQChannelSlot,
    rabbitmq_parameters,
)

# Longer than one connection bring-up and one blocked-broker wait.
_LOCK_WAIT_SECONDS = 60.0

# The connection was gone already; a queue declaration can be repeated on a new one.
_STALE_ERRORS = (
    pika.exceptions.AMQPConnectionError,
    pika.exceptions.ChannelWrongStateError,
)


class RabbitMQMessageProducer(MessageProducer):
    """
    Production-grade RabbitMQ MessageProducer implementation
    based on pika.

    This adapter:
    - isolates vendor API
    - publishes raw bytes only
    - does not expose pika types outside
    - opens a new connection when the previous one is gone
    - never sends a payload a second time by itself
    - may be shared between threads
    """

    def __init__(
        self,
        *,
        host: str,
        port: int = 5672,
        virtual_host: str = "/",
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        # pika connections are not thread safe.
        self._lock = threading.Lock()
        self._closed = False
        self._slot = RabbitMQChannelSlot(
            rabbitmq_parameters(
                host=host,
                port=port,
                virtual_host=virtual_host,
                username=username,
                password=password,
            ),
            prepare=lambda channel: channel.confirm_delivery(),
        )

    def publish(
        self,
        topic: str,
        payload: bytes,
    ) -> None:
        """
        Publish raw bytes payload to a given queue
        with publisher confirm (deterministic).
        """
        if not self._lock.acquire(timeout=_LOCK_WAIT_SECONDS):
            raise RuntimeError("RabbitMQ producer is busy; nothing was sent")
        try:
            if self._closed:
                raise RuntimeError("RabbitMQ producer is closed")
            # Ensure queue exists and is durable
            channel = self._declared_channel(topic)

            try:
                channel.basic_publish(
                    exchange="",
                    routing_key=topic,
                    body=payload,
                    properties=pika.BasicProperties(delivery_mode=2),
                )
            except Exception as exc:
                # The broker may or may not hold the message: the caller decides.
                self._slot.discard()
                raise RuntimeError("RabbitMQ producer failed to confirm message delivery") from exc
        finally:
            self._lock.release()

    def close(self) -> None:
        """Close the connection for good. Safe to call more than once."""
        with self._lock:
            self._closed = True
            self._slot.discard()

    def _declared_channel(self, topic: str) -> BlockingChannel:
        channel, reused = self._slot.channel()
        try:
            channel.queue_declare(queue=topic, durable=True)
            return channel
        except _STALE_ERRORS:
            self._slot.discard()
            if not reused:
                raise
        except Exception:
            self._slot.discard()
            raise
        # Nothing was published yet, so one more try on a new connection cannot duplicate.
        channel, _ = self._slot.channel()
        try:
            channel.queue_declare(queue=topic, durable=True)
        except Exception:
            self._slot.discard()
            raise
        return channel
