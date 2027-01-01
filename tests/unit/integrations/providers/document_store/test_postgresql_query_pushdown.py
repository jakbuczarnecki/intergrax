# © Artur Czarnecki. All rights reserved.

"""The PostgreSQL document store reads the rows a query asks for, not the whole partition."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from typing import Any

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.integrations.providers.document_store.postgresql import client as client_module
from intergrax.integrations.providers.document_store.postgresql.bundle import (
    create_postgresql_document_store,
)
from testing_support.document_store_query_parity import assert_parity, seed

pytestmark = pytest.mark.unit


class _Cursor:
    def __init__(self, cursor: sqlite3.Cursor | None = None) -> None:
        self.rowcount = cursor.rowcount if cursor is not None else 0
        self._rows: list[dict[str, Any]] = []
        if cursor is not None and cursor.description is not None:
            names = [column[0] for column in cursor.description]
            self._rows = [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return self._rows


class _SqliteConnection:
    """Runs the store's SQL on SQLite, whose byte order over UTF-8 is the order of collation "C"."""

    def __init__(self) -> None:
        self._database = sqlite3.connect(":memory:", check_same_thread=False)
        self._database.create_collation("C", lambda a, b: (a > b) - (a < b))
        self.closed = False

    def execute(self, sql: Any, params: Sequence[Any] = ()) -> _Cursor:
        # Composed statements (search path) and server catalog reads have no SQLite counterpart.
        if not isinstance(sql, str) or "pg_" in sql:
            return _Cursor()
        return _Cursor(self._database.execute(sql.replace("%s", "?"), tuple(params)))

    def commit(self) -> None:
        self._database.commit()

    def rollback(self) -> None:
        self._database.rollback()

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def store() -> Iterator[Any]:
    connection = _SqliteConnection()
    opened = create_postgresql_document_store(
        tenant_schema="tenant_a",
        dsn="postgresql://localhost/test",
        connection_factory=lambda: connection,
    )
    yield opened
    opened.close()


@pytest.fixture
def parsed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    payloads: list[str] = []
    original = client_module._payload_to_record

    def _counted(raw: str) -> DocumentRecord:
        payloads.append(raw)
        return original(raw)

    monkeypatch.setattr(client_module, "_payload_to_record", _counted)
    return payloads


def _put(store: Any, *row_keys: str) -> None:
    for row_key in row_keys:
        store.put(DocumentRecord(partition_key="p", row_key=row_key, data={"kind": "x"}))


def test_prefix_query_with_limit_one_parses_one_payload(store: Any, parsed: list[str]) -> None:
    _put(store, *(f"a:{index:03d}" for index in range(50)), "b:1")

    page = store.query("p", row_key_prefix="b:", limit=1)

    assert [document.row_key for document in page.documents] == ["b:1"]
    assert page.next_cursor is None
    assert len(parsed) == 1
    assert store.last_query_rows_examined == 1


@pytest.mark.parametrize("bound", [None, "a:9999"])
def test_page_parses_at_most_limit_plus_one_and_cursor_walks_every_row(
    store: Any,
    parsed: list[str],
    bound: str | None,
) -> None:
    row_keys = [f"a:{index:04d}" for index in range(300)]
    _put(store, *row_keys)

    seen: list[str] = []
    cursor: str | None = None
    while True:
        parsed.clear()
        page = store.query("p", row_key_prefix="a:", row_key_upper_bound=bound, limit=7, cursor=cursor)
        assert len(parsed) <= 8
        assert store.last_query_rows_examined == len(parsed)
        seen.extend(document.row_key for document in page.documents)
        cursor = page.next_cursor
        if cursor is None:
            break

    assert seen == row_keys


def test_query_matches_the_reference_store(store: Any) -> None:
    reference = InMemoryDocumentStore(cursor_codec=store.query_cursor_codec)
    seed(reference, store)

    assert assert_parity(reference, store) > 0
