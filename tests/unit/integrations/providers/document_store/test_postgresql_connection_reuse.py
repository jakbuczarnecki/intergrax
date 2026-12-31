# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""The PostgreSQL document store reuses physical connections."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.integrations.providers.document_store.postgresql.bundle import (
    create_postgresql_document_store,
)

pytestmark = pytest.mark.unit


class _Cursor:
    rowcount = 1

    def fetchone(self) -> None:
        return None

    def fetchall(self) -> list[dict[str, Any]]:
        return []


class _Connection:
    def __init__(self) -> None:
        self.closed = False

    def execute(self, sql: Any, params: Sequence[Any] = ()) -> _Cursor:
        assert not self.closed
        return _Cursor()

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_many_operations_use_one_connection_and_close_releases_it() -> None:
    opened: list[_Connection] = []

    def factory() -> _Connection:
        opened.append(_Connection())
        return opened[-1]

    store = create_postgresql_document_store(
        tenant_schema="tenant_a",
        dsn="postgresql://localhost/test",
        connection_factory=factory,
    )
    document = DocumentRecord(partition_key="p", row_key="r", data={})
    for _ in range(50):
        store.put(document)
        store.get("p", "r")
        store.put_if_absent(document)
        store.query("p")
        store.delete("p", "r")

    assert len(opened) == 1
    assert not opened[0].closed

    store.close()

    assert opened[0].closed
