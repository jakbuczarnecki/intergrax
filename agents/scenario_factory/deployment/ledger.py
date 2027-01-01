# © Artur Czarnecki. All rights reserved.

"""Start facts of one deployment on the platform ``ConditionalDocumentStore``; put-if-absent decides."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from intergrax.integrations.contracts.document_store import ConditionalDocumentStore, DocumentRecord
from intergrax.integrations.contracts.document_store_process_durability import (
    document_store_survives_process_restart,
)

from .contracts import TriggerKind
from .errors import DeploymentRefused

AnomalyKind = Literal[
    "DOUBLE_DELIVERY", "MISSED_START", "LATE_DELIVERY", "REFUSED_START", "CLOCK_WENT_BACK", "CLOCK_ACCEPTED"
]
_PAGE = 500
_CAS_ATTEMPTS = 100
#: Rows holding one instant: the highest time seen and how far the schedule was examined.
CLOCK_ROW = "clock"
WATERMARK_ROW = "watermark"


def start_digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def instant(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class StartLedger:
    def __init__(self, store: ConditionalDocumentStore) -> None:
        if not document_store_survives_process_restart(store):
            raise DeploymentRefused(
                "sfx.deployment.store_not_durable",
                "starts would be forgotten by a restart; hand in a document store that survives it",
            )
        self._store = store

    def claim(self, partition: str, key: str, trigger: TriggerKind, at: datetime, *, missed: bool) -> bool:
        """True for the one writer that states this start first."""
        data = {"trigger": trigger, "key": key, "at": instant(at), "missed": missed}
        return self._put(partition, f"start:{start_digest(key)}", data)

    def fact(self, partition: str, key: str) -> Mapping[str, Any] | None:
        row = self._store.get(partition, f"start:{start_digest(key)}")
        return None if row is None else row.data

    def mark_admitted(self, partition: str, key: str, task_id: str) -> None:
        self._put(partition, f"admitted:{start_digest(key)}", {"task_id": task_id})

    def admitted(self, partition: str, key: str) -> bool:
        return self._store.get(partition, f"admitted:{start_digest(key)}") is not None

    def mark_missed(self, partition: str, key: str, at: datetime, detail: str) -> bool:
        """Record a missed start once, however often it is found."""
        if not self._put(partition, f"missed:{start_digest(key)}", {"at": instant(at)}):
            return False
        self.anomaly(partition, "MISSED_START", key, at, detail)
        return True

    def missed(self, partition: str, key: str) -> bool:
        return self._store.get(partition, f"missed:{start_digest(key)}") is not None

    def anomaly(self, partition: str, kind: AnomalyKind, key: str, at: datetime, detail: str) -> None:
        data = {"kind": kind, "key": key, "at": instant(at), "detail": detail}
        self._put(partition, f"anomaly:{instant(at)}:{uuid4().hex}", data)

    def anomalies(self, partition: str) -> list[Mapping[str, Any]]:
        return self._rows(partition, "anomaly:")

    def starts(self, partition: str) -> list[Mapping[str, Any]]:
        return self._rows(partition, "start:")

    def read_instant(self, partition: str, row_key: str) -> datetime | None:
        row = self._store.get(partition, row_key)
        return None if row is None else datetime.fromisoformat(str(row.data["at"]))

    def advance(self, partition: str, row_key: str, value: datetime) -> None:
        """Move the instant forward; an earlier value never replaces a later one."""
        replacement = DocumentRecord(partition_key=partition, row_key=row_key, data={"at": instant(value)})
        for _ in range(_CAS_ATTEMPTS):
            current = self._store.get(partition, row_key)
            if current is None:
                if self._store.put_if_absent(replacement):
                    return
            elif datetime.fromisoformat(str(current.data["at"])) >= value:
                return
            elif self._store.replace_if_match(expected=current, replacement=replacement):
                return
        raise DeploymentRefused("sfx.deployment.contention", f"{row_key} kept changing; run the call again")

    def reset(self, partition: str, row_key: str, value: datetime) -> None:
        self._store.put(DocumentRecord(partition_key=partition, row_key=row_key, data={"at": instant(value)}))

    def _put(self, partition: str, row_key: str, data: Mapping[str, Any]) -> bool:
        return self._store.put_if_absent(DocumentRecord(partition_key=partition, row_key=row_key, data=dict(data)))

    def _rows(self, partition: str, prefix: str) -> list[Mapping[str, Any]]:
        found: list[Mapping[str, Any]] = []
        cursor: str | None = None
        while True:
            page = self._store.query(partition, limit=_PAGE, row_key_prefix=prefix, cursor=cursor)
            found.extend(row.data for row in page.documents)
            cursor = page.next_cursor
            if cursor is None:
                return found
