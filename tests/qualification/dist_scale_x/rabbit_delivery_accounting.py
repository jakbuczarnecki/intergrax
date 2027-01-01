# © Artur Czarnecki. All rights reserved.

"""Confirmed compared with delivered, by task id, for the RabbitMQ outage case (pure, no broker)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from intergrax.queueing.contracts.message_consumer import SettlingMessageConsumer


@dataclass(frozen=True, slots=True)
class DeliveryAccounting:
    confirmed: int
    delivered_confirmed: int
    #: Confirmed by the broker and never delivered: a loss.
    missing: tuple[str, ...]
    #: Deliveries beyond the first of an id; allowed under at-least-once, so counted only.
    duplicates: int
    #: Delivered although the publish was not confirmed; allowed, the broker may have taken it.
    unconfirmed_delivered: int


def account_delivery(confirmed_ids: Sequence[str], delivered_ids: Sequence[str]) -> DeliveryAccounting:
    confirmed = set(confirmed_ids)
    delivered = set(delivered_ids)
    return DeliveryAccounting(
        confirmed=len(confirmed),
        delivered_confirmed=len(confirmed & delivered),
        missing=tuple(sorted(confirmed - delivered)),
        duplicates=len(delivered_ids) - len(delivered),
        unconfirmed_delivered=len(delivered - confirmed),
    )


def drain_deliveries(
    consumer: SettlingMessageConsumer,
    delivered: list[str],
    *,
    until: Callable[[], bool],
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    handling_seconds: float = 0.0,
) -> None:
    """Receive, record the task id, then acknowledge, until ``until()`` or the deadline.

    A read error means the broker is away; the consumer reconnects on a later read.
    ``handling_seconds`` between receipt and acknowledgement keeps a message unsettled, so an outage can hit it.
    """
    while not until() and clock() < deadline:
        try:
            message = consumer.receive(timeout_seconds=0.5)
        except Exception:
            sleep(0.5)
            continue
        if message is None:
            sleep(0.05)
            continue
        delivered.append(str(json.loads(message.payload)["task_id"]))
        if handling_seconds:
            sleep(handling_seconds)
        consumer.acknowledge()
