# © Artur Czarnecki. All rights reserved.

"""PostgreSQL document store queries against a real server."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.integrations.providers.document_store.postgresql.bundle import (
    create_postgresql_document_store,
)
from testing_support.document_store_query_parity import assert_parity, seed
from testing_support.uca6c_r6_r5_9_r4_postgresql_durable_document_store import (
    drop_postgresql_document_schema,
    resolve_uca6c_postgresql_document_dsn,
)

pytestmark = [pytest.mark.integration, pytest.mark.network]


_TABLE_WITHOUT_INDEX = """
CREATE TABLE intergrax_document_records (
    partition_key TEXT NOT NULL,
    row_key TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (partition_key, row_key)
)
"""


@pytest.fixture(params=["new table", "table without the index"])
def store(request: pytest.FixtureRequest) -> Iterator[Any]:
    psycopg = pytest.importorskip("psycopg")
    dsn = resolve_uca6c_postgresql_document_dsn()
    try:
        psycopg.connect(dsn, connect_timeout=3).close()
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL backend unavailable: {type(exc).__name__}")
    schema_name = f"docquery_{uuid.uuid4().hex}"
    if request.param != "new table":
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(f'CREATE SCHEMA "{schema_name}"')
            connection.execute(f'SET search_path TO "{schema_name}"')
            connection.execute(_TABLE_WITHOUT_INDEX)
    opened = create_postgresql_document_store(
        tenant_schema=schema_name,
        dsn=dsn,
    )
    try:
        yield opened
    finally:
        opened.close()
        drop_postgresql_document_schema(schema_name, dsn=dsn)


def test_only_a_new_table_gets_the_key_order_index(store: Any, request: pytest.FixtureRequest) -> None:
    with store.pg_client.connection_provider.connection() as session:
        rows = session.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()",
        ).fetchall()

    indexed = "intergrax_document_records_row_key_c" in {row["indexname"] for row in rows}
    assert indexed == ("new table" in request.node.name)


def test_query_matches_the_reference_store(store: Any) -> None:
    reference = InMemoryDocumentStore(cursor_codec=store.query_cursor_codec)
    seed(reference, store)

    assert assert_parity(reference, store) > 0


def test_paging_survives_inserts_and_deletes_between_pages(store: Any) -> None:
    kept = [f"k:{index:03d}" for index in range(100)]
    for row_key in kept:
        store.put(DocumentRecord(partition_key="p", row_key=row_key, data={}))

    seen: list[str] = []
    added: list[str] = []
    cursor: str | None = None
    step = 0
    while True:
        page = store.query("p", row_key_prefix="k:", limit=7, cursor=cursor)
        returned = [document.row_key for document in page.documents]
        seen.extend(returned)
        cursor = page.next_cursor
        if cursor is None:
            break
        # Delete the rows added one step ago and the one the cursor points at, if it was added.
        for row_key in [*added[:-4], returned[-1]]:
            if row_key not in kept:
                store.delete("p", row_key)
        last = returned[-1]
        fresh = [f"{last}-before", "k:000-early", f"k:{step + 20:03d}-ahead", f"{last}+next"]
        for row_key in fresh:
            store.put(DocumentRecord(partition_key="p", row_key=row_key, data={}))
        added.extend(fresh)
        step += 1
        assert step < 200

    assert [row_key for row_key in seen if row_key in kept] == kept
    assert len(seen) == len(set(seen))
