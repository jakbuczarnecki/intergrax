# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import threading

from pika.adapters.blocking_connection import BlockingChannel

from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.providers.rabbitmq.rabbitmq_channel import (
    RabbitMQChannelSlot,
    rabbitmq_parameters,
)


class RabbitMQMessageConsumer(MessageConsumer):
    """
    Production-grade RabbitMQ MessageConsumer implementation
    based on pika.

    This adapter:
    - isolates vendor API
    - returns raw bytes only
    - does not expose pika types outside
    - a failed poll drops the connection; the next poll opens a new one
    """

    def __init__(
        self,
        *,
        host: str,
        port: int = 5672,
        virtual_host: str = "/",
        queue: str,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        self._queue: str = queue
        # pika connections are not thread safe; close() may come from another thread.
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
            prepare=self._declare_queue,
        )

    def _declare_queue(self, channel: BlockingChannel) -> None:
        # Ensure queue exists (idempotent declaration)
        channel.queue_declare(queue=self._queue, durable=True)

    def poll(self, *, timeout_seconds: float) -> bytes | None:
        """
        Poll RabbitMQ queue for a single message.

        Uses basic_get (non-streaming pull model). A failed get is not repeated here.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("RabbitMQ consumer is closed")
            channel, _ = self._slot.channel()
            try:
                method_frame, properties, body = channel.basic_get(
                    queue=self._queue,
                    auto_ack=True,
                )
            except Exception:
                self._slot.discard()
                raise

        if method_frame is None:
            return None

        return body

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._slot.discard()
