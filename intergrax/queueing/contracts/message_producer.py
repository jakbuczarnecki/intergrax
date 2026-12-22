# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from abc import ABC, abstractmethod


class MessageRejectedError(RuntimeError):
    """The broker refused this record itself; publishing the same record again cannot succeed."""

    def __init__(self, message: str, *, topic: str) -> None:
        super().__init__(message)
        self.topic = topic


class MessageProducer(ABC):
    """
    Transport-level message producer abstraction.

    This contract represents a broker transport capability only.
    It does NOT define:
    - status backend
    - retry semantics
    - execution model

    Implementations may wrap:
    - Kafka producer
    - RabbitMQ publisher
    - any other broker transport
    """

    @abstractmethod
    def publish(
        self,
        topic: str,
        payload: bytes,
    ) -> None:
        """
        Publish raw bytes payload to a given topic/queue.

        Must be crash-safe according to backend guarantees.
        """
        ...
