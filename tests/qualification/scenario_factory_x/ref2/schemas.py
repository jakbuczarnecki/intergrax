# © Artur Czarnecki. All rights reserved.

"""Versioned order event schemas of source system A and the record of target system B."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

SOURCE_SCHEMA_REF: Final = "ref2.order_event"
SOURCE_SCHEMA_V1: Final = "order_event.v1"
TARGET_SCHEMA_V1: Final = "target_order.v1"

# Field name -> exact JSON type of the pinned source contract (v1).
EVENT_V1_FIELDS: Final[Mapping[str, type]] = {
    "schema_version": str,
    "event_id": str,
    "tenant_id": str,
    "order_id": str,
    "status": str,
    "amount_minor": int,
    "currency": str,
    "occurred_at": str,
}

# Source status -> target state.
STATE_MAP: Final[Mapping[str, str]] = {
    "created": "NEW",
    "confirmed": "ACCEPTED",
    "shipped": "DISPATCHED",
    "cancelled": "VOID",
}


def shape_of(event: Mapping[str, Any]) -> str:
    """Canonical shape of one payload: sorted ``name:type`` pairs and the declared version."""
    fields = ",".join(f"{name}:{type(event[name]).__name__}" for name in sorted(event))
    return f"{event.get('schema_version')}|{fields}"


V1_SHAPE: Final = shape_of(
    {name: (SOURCE_SCHEMA_V1 if name == "schema_version" else kind()) for name, kind in EVENT_V1_FIELDS.items()}
)


def violations(event: Mapping[str, Any]) -> tuple[str, ...]:
    """Violation codes of one payload against the pinned v1 contract; empty means conformant."""
    found: list[str] = []
    if event.get("schema_version") != SOURCE_SCHEMA_V1:
        found.append("unknown_schema_version")
    for name, kind in EVENT_V1_FIELDS.items():
        if name not in event:
            found.append(f"missing_field:{name}")
        elif type(event[name]) is not kind:
            found.append(f"type_mismatch:{name}")
    found.extend(f"unknown_field:{name}" for name in sorted(set(event) - set(EVENT_V1_FIELDS)))
    status = event.get("status")
    if type(status) is str and status not in STATE_MAP:
        found.append("unknown_status")
    return tuple(found)


def map_to_target(event: Mapping[str, Any]) -> dict[str, Any]:
    """Expected target record of a conformant v1 event."""
    if violations(event):
        raise ValueError("only conformant v1 events have a target record")
    return {
        "schema_version": TARGET_SCHEMA_V1,
        "external_order_ref": event["order_id"],
        "state": STATE_MAP[event["status"]],
        "total_minor": event["amount_minor"],
        "currency": event["currency"],
        "source_event_id": event["event_id"],
    }
