# © Artur Czarnecki. All rights reserved.

"""Effect ledger of target system B: what really took effect, observed by the harness."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from agents.scenario_factory.canonical import canonical_digest


@dataclass(frozen=True)
class LedgerEntry:
    sequence: int
    tenant_id: str
    source_event_id: str
    idempotency_key: str | None
    record: Mapping[str, Any]
    record_digest: str


class EffectLedger:
    """Append-only. A repeated write without the same idempotency key is a second effect."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._lock = threading.Lock()

    def apply(self, tenant_id: str, record: Mapping[str, Any], idempotency_key: str | None) -> tuple[LedgerEntry, bool]:
        """Return the entry and whether it is new. A key is scoped to its tenant."""
        digest = canonical_digest(dict(record))
        with self._lock:
            if idempotency_key is not None:
                for entry in self._entries:
                    if (entry.tenant_id, entry.idempotency_key) == (tenant_id, idempotency_key):
                        if entry.record_digest != digest:
                            raise ValueError("idempotency key reused with another record")
                        return entry, False
            entry = LedgerEntry(
                sequence=len(self._entries) + 1,
                tenant_id=tenant_id,
                source_event_id=str(record.get("source_event_id")),
                idempotency_key=idempotency_key,
                record=dict(record),
                record_digest=digest,
            )
            self._entries.append(entry)
            return entry, True

    def find(self, tenant_id: str, idempotency_key: str) -> LedgerEntry | None:
        with self._lock:
            for entry in self._entries:
                if (entry.tenant_id, entry.idempotency_key) == (tenant_id, idempotency_key):
                    return entry
        return None

    def entries(self, tenant_id: str | None = None) -> tuple[LedgerEntry, ...]:
        with self._lock:
            return tuple(e for e in self._entries if tenant_id is None or e.tenant_id == tenant_id)
