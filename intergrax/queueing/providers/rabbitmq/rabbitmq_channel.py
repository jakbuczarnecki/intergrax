# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""One replaceable RabbitMQ connection and channel, shared by the producer and the consumer."""

from __future__ import annotations

import logging
from collections.abc import Callable

import pika
from pika.adapters.blocking_connection import BlockingChannel

_logger = logging.getLogger(__name__)

# pika waits without limit on a broker that has blocked the connection. Connecting is
# already bounded by the pika defaults (one attempt, socket 10 s, whole bring-up 15 s).
_BLOCKED_CONNECTION_TIMEOUT_SECONDS = 30.0


def rabbitmq_parameters(
    *,
    host: str,
    port: int,
    virtual_host: str,
    username: str | None,
    password: str | None,
) -> pika.ConnectionParameters:
    parameters = pika.ConnectionParameters(
        host=host,
        port=port,
        virtual_host=virtual_host,
        blocked_connection_timeout=_BLOCKED_CONNECTION_TIMEOUT_SECONDS,
    )
    if username is not None and password is not None:
        parameters.credentials = pika.PlainCredentials(username, password)
    return parameters


class RabbitMQChannelSlot:
    """
    Holds the current connection and channel and opens new ones when they are gone.

    Not thread safe: the owner serialises every call.
    """

    def __init__(
        self,
        parameters: pika.ConnectionParameters,
        *,
        prepare: Callable[[BlockingChannel], None],
    ) -> None:
        self._parameters = parameters
        self._prepare = prepare
        self._connection: pika.BlockingConnection | None = None
        self._channel: BlockingChannel | None = None
        self._open()

    def channel(self) -> tuple[BlockingChannel, bool]:
        """Return an open channel and whether it was already held before this call."""
        if (
            self._connection is not None
            and self._connection.is_open
            and self._channel is not None
            and self._channel.is_open
        ):
            return self._channel, True
        self.discard()
        try:
            return self._open(), False
        except Exception as exc:
            raise RuntimeError("RabbitMQ connection could not be opened") from exc

    def discard(self) -> None:
        """Drop the held connection; a failure while closing a broken one is only logged."""
        connection, self._connection, self._channel = self._connection, None, None
        if connection is None or not connection.is_open:
            return
        try:
            connection.close()
        except Exception as exc:
            _logger.debug("RabbitMQ connection close failed: %s", type(exc).__name__)

    def _open(self) -> BlockingChannel:
        self._connection = pika.BlockingConnection(self._parameters)
        try:
            self._channel = self._connection.channel()
            self._prepare(self._channel)
        except Exception:
            self.discard()
            raise
        return self._channel
