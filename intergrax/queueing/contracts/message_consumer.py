# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class MessageConsumer(ABC):
    """
    Transport-level message consumer abstraction.

    This contract represents broker consumption capability only.
    It does NOT define:
    - execution model
    - retry semantics
    - status backend
    - acknowledgement strategy (backend dependent)

    Implementations may wrap:
    - Kafka consumer
    - RabbitMQ consumer
    - any other broker transport
    """

    @abstractmethod
    def close(self) -> None:
        """Release broker consumer resources (offset commit policy unchanged)."""
        raise NotImplementedError

    @abstractmethod
    def poll(self, *, timeout_seconds: float) -> bytes | None:
        """
        Poll broker for a single message.

        Args:
            timeout_seconds: Maximum time to wait for a message.

        Returns:
            Raw payload bytes if message is available,
            None if no message was received within timeout.

        The caller gets no settle step here. A backend that can also hand out a message
        to be settled offers ``SettlingMessageConsumer``.
        """
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class ReceivedMessage:
    """One message that the broker keeps until it is settled."""

    payload: bytes
    #: The broker delivered this message before.
    redelivered: bool


@runtime_checkable
class SettlingMessageConsumer(Protocol):
    """
    A consumer whose caller says when a message is done with.

    At most one message is unsettled. A message that is never settled (the process ends,
    the connection is lost, ``close()``) is delivered again.
    """

    def receive(self, *, timeout_seconds: float) -> ReceivedMessage | None:
        """As ``poll``, but the broker keeps the message until it is settled."""
        ...

    def acknowledge(self) -> None:
        """The received message is done with. A lost connection is not an error here."""
        ...

    def release(self) -> None:
        """Give the received message back for redelivery. A lost connection is not an error here."""
        ...
