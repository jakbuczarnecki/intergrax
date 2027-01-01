# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import TypeVar

from pika.adapters.blocking_connection import BlockingChannel

from intergrax.queueing.contracts.message_consumer import MessageConsumer, ReceivedMessage
from intergrax.queueing.providers.rabbitmq.rabbitmq_channel import (
    RabbitMQChannelSlot,
    rabbitmq_parameters,
)

_LOGGER = logging.getLogger(__name__)
_Read = TypeVar("_Read")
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
    - a failed read drops the connection; the next read opens a new one

    ``poll`` acknowledges on receipt (at most once: a message of a caller that dies is lost).
    ``receive`` with ``acknowledge`` or ``release`` leaves the message with the broker until
    the caller settles it.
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
        # The channel and delivery tag of the message that is received and not settled.
        self._unsettled: tuple[BlockingChannel, int] | None = None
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
        Poll RabbitMQ queue for a single message, acknowledged on receipt.

        Uses basic_get (non-streaming pull model) and reads an empty queue again until
        ``timeout_seconds`` is over; each read also serves the connection's heartbeats.
        The lock is free while waiting. close() ends the wait with None. A failed get is
        not repeated here. The broker forgets the message at once, so it is never delivered
        again; a caller that must not lose it uses ``receive``.
        """
        return self._wait(timeout_seconds, self._get_acknowledged)

    def receive(self, *, timeout_seconds: float) -> ReceivedMessage | None:
        """As ``poll``, but the message stays unacknowledged until it is settled."""
        with self._lock:
            if self._unsettled is not None:
                raise RuntimeError("a received RabbitMQ message is still unsettled")
        return self._wait(timeout_seconds, self._get_unsettled)

    def acknowledge(self) -> None:
        self._settle("acknowledge", lambda channel, tag: channel.basic_ack(delivery_tag=tag))

    def release(self) -> None:
        self._settle("release", lambda channel, tag: channel.basic_nack(delivery_tag=tag, requeue=True))

    def _wait(self, timeout_seconds: float, read: Callable[[], _Read | None]) -> _Read | None:
        deadline = self._clock() + timeout_seconds
        message = read()
        while message is None:
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            self._sleep(min(_IDLE_READ_INTERVAL_SECONDS, remaining))
            if self._close_requested.is_set():
                break
            message = read()
        return message

    def _get_acknowledged(self) -> bytes | None:
        with self._lock:
            method_frame, body, _ = self._get(auto_ack=True)
        return None if method_frame is None else body

    def _get_unsettled(self) -> ReceivedMessage | None:
        with self._lock:
            method_frame, body, channel = self._get(auto_ack=False)
            if method_frame is None:
                return None
            self._unsettled = (channel, method_frame.delivery_tag)
        return ReceivedMessage(payload=body, redelivered=method_frame.redelivered)

    def _get(self, *, auto_ack: bool):
        """One basic_get on an open channel; the caller holds the lock."""
        if self._closed:
            raise RuntimeError("RabbitMQ consumer is closed")
        channel, _ = self._slot.channel()
        try:
            method_frame, _, body = channel.basic_get(queue=self._queue, auto_ack=auto_ack)
        except Exception:
            self._slot.discard()
            raise
        return method_frame, body, channel

    def _settle(self, action: str, send: Callable[[BlockingChannel, int], object]) -> None:
        with self._lock:
            unsettled, self._unsettled = self._unsettled, None
            if unsettled is None:
                return
            channel, delivery_tag = unsettled
            # A delivery tag belongs to its channel. Without it the broker delivers the message again.
            if not channel.is_open:
                _LOGGER.warning("RabbitMQ cannot %s: the connection of the message is gone", action)
                return
            try:
                send(channel, delivery_tag)
            except Exception as exc:
                _LOGGER.warning("RabbitMQ could not %s a message: %s", action, type(exc).__name__)
                self._slot.discard()

    def close(self) -> None:
        """Release the connection; an unsettled message goes back to the queue."""
        self._close_requested.set()
        with self._lock:
            self._closed = True
            self._unsettled = None
            self._slot.discard()
