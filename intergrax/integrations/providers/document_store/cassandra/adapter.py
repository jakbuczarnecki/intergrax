# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Cassandra document store adapter — ``DocumentStore`` facade (no driver I/O here)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.document_store import (
    DocumentDataEquality,
    DocumentDataSort,
    DocumentQueryCursorCodec,
    DocumentQueryPageV1,
    DocumentRecord,
    validate_document_query_limit,
)
from intergrax.integrations.providers.document_store.cassandra.client import CassandraCqlClient


def _cursor_codec_for_client(client: CassandraCqlClient) -> DocumentQueryCursorCodec:
    config = client.config
    material = f"{config.contact_points}:{config.qualified_table()}".encode()
    return DocumentQueryCursorCodec(secret=hashlib.sha256(material).digest())


class _CassandraDocumentStore:
    """
    Catalog facade over ``CassandraCqlClient``.

    Sessions are opened only in ``opens.open_cassandra_document_store()``.
    Tier-3 code MUST use ``create_cassandra_document_store()`` or ``profile.resolve()``.
    """

    def __init__(self, client: CassandraCqlClient) -> None:
        self._client = client
        self._cursor_codec = _cursor_codec_for_client(client)
        self._closed = False

    @property
    def cql_client(self) -> CassandraCqlClient:
        return self._client

    @property
    def survives_process_restart(self) -> bool:
        """Rows live in the external server (not in this process); a new client reloads them."""
        return True

    def get(self, partition_key: str, row_key: str) -> DocumentRecord | None:
        self._require_open()
        return self._client.get(partition_key, row_key)

    def put(self, document: DocumentRecord) -> None:
        self._require_open()
        self._client.put(document)

    def delete(self, partition_key: str, row_key: str) -> None:
        self._require_open()
        self._client.delete(partition_key, row_key)

    def put_if_absent(self, document: DocumentRecord) -> bool:
        self._require_open()
        return self._client.put_if_absent(document)

    def replace_if_match(
        self,
        *,
        expected: DocumentRecord,
        replacement: DocumentRecord,
    ) -> bool:
        self._require_open()
        return self._client.replace_if_match(
            expected=expected,
            replacement=replacement,
        )

    def delete_if_match(self, *, expected: DocumentRecord) -> bool:
        self._require_open()
        return self._client.delete_if_match(expected=expected)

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
        """Keyset page in row_key order; ``next_cursor`` is set when more rows exist."""
        self._require_open()
        bounded_limit = validate_document_query_limit(limit)
        if data_equalities or sort:
            raise ValueError("Cassandra document store does not support data_equalities or sort queries")
        after_row_key: str | None = None
        if cursor is not None:
            if row_key_upper_bound is None:
                after_row_key = self._cursor_codec.decode(
                    cursor,
                    partition_key=partition_key,
                    row_key_prefix=row_key_prefix,
                ).last_row_key
            else:
                after_row_key = self._cursor_codec.decode_v2(
                    cursor,
                    partition_key=partition_key,
                    row_key_prefix=row_key_prefix,
                    row_key_upper_bound=row_key_upper_bound,
                    data_equalities=(),
                    sort=(),
                ).last_row_key
        result = self._client.query(
            partition_key,
            limit=bounded_limit + 1,
            row_key_prefix=row_key_prefix,
            after_row_key=after_row_key,
            row_key_upper_bound=row_key_upper_bound,
        )
        documents = list(result.documents)
        has_more = len(documents) > bounded_limit
        page = documents[:bounded_limit]
        next_cursor: str | None = None
        if has_more and page:
            if row_key_upper_bound is None:
                next_cursor = self._cursor_codec.encode(
                    partition_key=partition_key,
                    row_key_prefix=row_key_prefix,
                    last_row_key=page[-1].row_key,
                )
            else:
                next_cursor = self._cursor_codec.encode_v2(
                    partition_key=partition_key,
                    row_key_prefix=row_key_prefix,
                    row_key_upper_bound=row_key_upper_bound,
                    data_equalities=(),
                    sort=(),
                    last_row_key=page[-1].row_key,
                    last_sort_values=(),
                )
        return DocumentQueryPageV1(documents=tuple(page), next_cursor=next_cursor)

    def close(self) -> None:
        if not self._closed:
            self._client.shutdown()
            self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise IntegrationConfigurationError(
                "Cassandra document store is closed; create a new store via create_cassandra_document_store()"
            )
