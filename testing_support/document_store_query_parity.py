# © Artur Czarnecki. All rights reserved.

"""Query cases that a DocumentStore must answer exactly as ``InMemoryDocumentStore`` does."""

from __future__ import annotations

import itertools

from intergrax.integrations.contracts.document_store import (
    DocumentDataEquality,
    DocumentDataSort,
    DocumentRecord,
    DocumentStore,
)

PARTITION = "parity"

_ROW_KEYS = (
    "a",
    "A:1",
    "a:",
    "a:1",
    "a:10",
    "a:2",
    "a:Z",
    "a:z",
    "a:%",
    "a:%x",
    "a:_",
    "a:_x",
    "a:\\",
    "a:\\x",
    "a::",
    "a:é",
    "a:ż",
    "a:中",
    "a:\ud7ff",
    "a:\ue000",
    "a:\uffff",
    "a:\U0001f600",
    "a:\U0001f600:1",
    "a:\U0010ffff",
    "a%1",
    "a_1",
    "a\\1",
    "aa",
    "ab",
    "B:1",
    "b:1",
    "7",
    "ż:1",
    "\U0010ffff",
    "\U0010ffff\U0010ffff",
)
_PREFIXES = (
    None,
    "",
    "a",
    "A",
    "a:",
    "a:1",
    "a:%",
    "a:_",
    "a:\\",
    "a%",
    "a_",
    "a:\ud7ff",
    "a:\uffff",
    "a:\U0001f600",
    "a:\U0010ffff",
    "\U0010ffff",
    "ż",
    "a\x00",
    "missing",
)
_BOUNDS = (None, "", "a:", "a:2", "a:%", "a:\uffff", "a:\U0001f600", "a\x00z", "zzz")
_FILTERS: tuple[tuple[tuple[DocumentDataEquality, ...], tuple[DocumentDataSort, ...]], ...] = (
    ((), ()),
    ((DocumentDataEquality("kind", "x"),), ()),
    ((), (DocumentDataSort("n", "desc"), DocumentDataSort("$row_key", "asc"))),
    ((DocumentDataEquality("kind", "y"),), (DocumentDataSort("$row_key", "desc"),)),
    ((), (DocumentDataSort("n", "asc"),)),  # ties: row_key decides
)
_LIMITS = (1, 4, 100)


def seed(*stores: DocumentStore) -> None:
    for index, row_key in enumerate(_ROW_KEYS):
        data = {"kind": "x" if index % 2 else "y", "n": index % 3}
        for store in stores:
            store.put(DocumentRecord(partition_key=PARTITION, row_key=row_key, data=data))
    for store in stores:
        store.put(DocumentRecord(partition_key="other", row_key="a:1", data={"kind": "x", "n": 0}))


def assert_parity(reference: DocumentStore, subject: DocumentStore) -> int:
    """Page through every case on both stores; documents and cursors must be equal. Return the pages read."""
    pages = 0
    for prefix, bound, (equalities, sort), limit in itertools.product(_PREFIXES, _BOUNDS, _FILTERS, _LIMITS):
        cursor: str | None = None
        while True:
            arguments = {
                "limit": limit,
                "row_key_prefix": prefix,
                "row_key_upper_bound": bound,
                "data_equalities": equalities,
                "sort": sort,
                "cursor": cursor,
            }
            expected = reference.query(PARTITION, **arguments)
            actual = subject.query(PARTITION, **arguments)
            assert actual == expected, f"case {arguments!r}"
            pages += 1
            cursor = expected.next_cursor
            if cursor is None:
                break
    return pages
