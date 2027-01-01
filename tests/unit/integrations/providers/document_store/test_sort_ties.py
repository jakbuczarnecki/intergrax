# © Artur Czarnecki. All rights reserved.

"""A sorted query walks every row of a tie: row_key, ascending, is the last sort key."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import (
    DocumentDataSort,
    DocumentQueryCursorCodec,
    DocumentRecord,
    DocumentStore,
)
from intergrax.integrations.providers.document_store.mongodb.bundle import create_mongodb_document_store
from tests.unit.integrations.providers.document_store.test_mongodb import (
    _collection_factory,
    _FakeCollection,
    _FakeCursor,
    _mongodb_config,
)

pytestmark = pytest.mark.unit

# Stored out of row_key order, with two tied groups.
_ROWS = (("e", 2), ("b", 1), ("d", 2), ("a", 1), ("f", 2), ("c", 1))


def _put(store: DocumentStore) -> None:
    for row_key, n in _ROWS:
        store.put(DocumentRecord(partition_key="p", row_key=row_key, data={"n": n, "m": 0}))


def _walk(store: DocumentStore, sort: tuple[DocumentDataSort, ...], *, limit: int) -> list[str]:
    seen: list[str] = []
    cursor: str | None = None
    while True:
        page = store.query("p", sort=sort, limit=limit, cursor=cursor)
        seen.extend(document.row_key for document in page.documents)
        cursor = page.next_cursor
        if cursor is None:
            return seen
        assert len(seen) <= len(_SPARSE_ROWS), seen


_CASES = [
    ((DocumentDataSort("n", "asc"),), list("abcdef")),
    ((DocumentDataSort("n", "desc"),), list("defabc")),
    ((DocumentDataSort("m", "asc"), DocumentDataSort("n", "desc")), list("defabc")),
]


class _UnorderedCollection(_FakeCollection):
    """Returns tied rows in an order of its own, as a server may."""

    def find(self, query: dict[str, Any]) -> _FakeCursor:
        cursor = super().find(query)
        cursor._rows.reverse()
        return cursor


def _in_memory() -> DocumentStore:
    return InMemoryDocumentStore(cursor_codec=DocumentQueryCursorCodec(secret=b"sort-ties-test-secret"))


def _mongodb() -> DocumentStore:
    factory, _ = _collection_factory(_UnorderedCollection())
    bundle = create_mongodb_document_store(**_mongodb_config().model_dump(), collection_factory=factory)
    return bundle.as_document_store()


def _dynamodb() -> DocumentStore:
    pytest.importorskip("boto3")
    from tests.unit.queueing.test_document_store_queue_on_dynamodb import _store

    return _store()


@pytest.mark.parametrize("make_store", [_in_memory, _mongodb, _dynamodb])
@pytest.mark.parametrize(("sort", "expected"), _CASES)
@pytest.mark.parametrize("limit", [1, 2, 100])
def test_pages_of_a_tied_sort_hold_every_row_once_in_row_key_order(
    make_store: Any,
    sort: tuple[DocumentDataSort, ...],
    expected: list[str],
    limit: int,
) -> None:
    store = make_store()
    _put(store)

    assert _walk(store, sort, limit=limit) == expected


# None stands for a stored null; _MISSING for a row without the field.
_MISSING = object()
_SPARSE_ROWS = (("g", 2), ("b", _MISSING), ("d", 1), ("a", None), ("f", _MISSING), ("c", 2), ("e", None))

# Null and missing are one tied group: first ascending, last descending.
_SPARSE_CASES = [
    ((DocumentDataSort("n", "asc"),), list("abefdcg")),
    ((DocumentDataSort("n", "desc"),), list("cgdabef")),
    ((DocumentDataSort("n", "asc"), DocumentDataSort("m", "desc")), list("abefdcg")),
    ((DocumentDataSort("m", "desc"), DocumentDataSort("n", "desc")), list("cgdabef")),
    ((DocumentDataSort("n", "desc"), DocumentDataSort("$row_key", "desc")), list("gcdfeba")),
]


@pytest.mark.parametrize("make_store", [_in_memory, _mongodb, _dynamodb])
@pytest.mark.parametrize(("sort", "expected"), _SPARSE_CASES)
@pytest.mark.parametrize("limit", [1, 2, 3, 100])
def test_pages_hold_rows_with_null_or_missing_sort_values_once(
    make_store: Any,
    sort: tuple[DocumentDataSort, ...],
    expected: list[str],
    limit: int,
) -> None:
    store = make_store()
    for row_key, n in _SPARSE_ROWS:
        data = {"m": 0} if n is _MISSING else {"n": n, "m": 0}
        store.put(DocumentRecord(partition_key="p", row_key=row_key, data=data))

    assert _walk(store, sort, limit=limit) == expected


def test_cursor_issued_in_the_previous_format_resumes_inside_a_tie() -> None:
    """The format still reads; a walk begun before the change inside a tie may repeat or miss rows: restart it."""
    codec = DocumentQueryCursorCodec(secret=b"sort-ties-test-secret")
    store = InMemoryDocumentStore(cursor_codec=codec)
    _put(store)
    sort = (DocumentDataSort("n", "asc"),)
    cursor = codec.encode_v2(
        partition_key="p",
        row_key_prefix=None,
        row_key_upper_bound=None,
        data_equalities=(),
        sort=sort,
        last_row_key="b",
        last_sort_values=(1,),
    )

    page = store.query("p", sort=sort, limit=100, cursor=cursor)

    assert [document.row_key for document in page.documents] == list("cdef")
