# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from pika.adapters.blocking_connection import BlockingChannel

from intergrax.queueing.contracts.message_consumer import MessageConsumer
from intergrax.queueing.providers.rabbitmq.rabbitmq_channel import (
    RabbitMQChannelSlot,
    rabbitmq_parameters,
)

# How often an empty queue is read again while a poll waits.
_IDLE_READ_INTERVAL_SECONDS = 0.1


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
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], object] | None = None,
    ) -> None:
        self._queue: str = queue
        self._clock = clock
        # The default wait ends as soon as close() is called.
        self._close_requested = threading.Event()
        self._sleep = sleep or self._close_requested.wait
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

        Uses basic_get (non-streaming pull model) and reads an empty queue again until
        ``timeout_seconds`` is over; each read also serves the connection's heartbeats.
        The lock is free while waiting. close() ends the wait with None. A failed get is
        not repeated here.
        """
        deadline = self._clock() + timeout_seconds
        body = self._get()
        while body is None:
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            self._sleep(min(_IDLE_READ_INTERVAL_SECONDS, remaining))
            if self._close_requested.is_set():
                break
            body = self._get()
        return body

    def _get(self) -> bytes | None:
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
        self._close_requested.set()
        with self._lock:
            self._closed = True
            self._slot.discard()
