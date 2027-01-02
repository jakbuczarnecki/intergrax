# © Artur Czarnecki. All rights reserved.

"""The start jobs in their own part of the document store.

The platform task queue has fixed partitions and the mission steps use it too; a start worker over
the same rows would claim their jobs and fail them.
"""

from __future__ import annotations

from collections.abc import Sequence

from intergrax.integrations.contracts.document_store import (
    ConditionalDocumentStore,
    DocumentDataEquality,
    DocumentDataSort,
    DocumentQueryPageV1,
    DocumentRecord,
)


class PrefixedDocumentStore:
    """``ConditionalDocumentStore`` over another one, every partition under ``prefix``."""

    def __init__(self, store: ConditionalDocumentStore, prefix: str) -> None:
        self._store = store
        self._prefix = prefix

    def _in(self, document: DocumentRecord) -> DocumentRecord:
        return document.model_copy(update={"partition_key": self._prefix + document.partition_key})

    def _out(self, document: DocumentRecord) -> DocumentRecord:
        return document.model_copy(update={"partition_key": document.partition_key.removeprefix(self._prefix)})

    def get(self, partition_key: str, row_key: str) -> DocumentRecord | None:
        found = self._store.get(self._prefix + partition_key, row_key)
        return None if found is None else self._out(found)

    def put(self, document: DocumentRecord) -> None:
        self._store.put(self._in(document))

    def delete(self, partition_key: str, row_key: str) -> None:
        self._store.delete(self._prefix + partition_key, row_key)

    def query(
        self,
        partition_key: str,
        *,
        limit: int = 100,
        row_key_prefix: str | None = None,
        cursor: str | None = None,
        row_key_upper_bound: str | None = None,
        data_equalities: Sequence[DocumentDataEquality] = (),
        sort: Sequence[DocumentDataSort] = (),
    ) -> DocumentQueryPageV1:
        page = self._store.query(
            self._prefix + partition_key,
            limit=limit,
            row_key_prefix=row_key_prefix,
            cursor=cursor,
            row_key_upper_bound=row_key_upper_bound,
            data_equalities=data_equalities,
            sort=sort,
        )
        documents = tuple(self._out(item) for item in page.documents)
        return DocumentQueryPageV1(documents=documents, next_cursor=page.next_cursor)

    def close(self) -> None:
        """The underlying store belongs to its owner."""

    def put_if_absent(self, document: DocumentRecord) -> bool:
        return self._store.put_if_absent(self._in(document))

    def replace_if_match(self, *, expected: DocumentRecord, replacement: DocumentRecord) -> bool:
        return self._store.replace_if_match(expected=self._in(expected), replacement=self._in(replacement))

    def delete_if_match(self, *, expected: DocumentRecord) -> bool:
        return self._store.delete_if_match(expected=self._in(expected))
