# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""PostgreSQL document table client — parameterized SQL only."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence

from intergrax.integrations._shared.document_store_query_support import (
    keyset_after_row_key,
    keyset_page,
    query_documents_with_data_filters,
)
from intergrax.integrations.contracts.document_store import (
    DocumentDataEquality,
    DocumentDataSort,
    DocumentQueryCursorCodec,
    DocumentQueryPageV1,
    DocumentRecord,
    normalize_document_data_equalities,
    normalize_document_data_sort,
    validate_document_query_limit,
)
from intergrax.integrations.contracts.partition_atomic_document_store import (
    PartitionAtomicBatch,
    PartitionAtomicBatchResult,
    PartitionPutIfAbsentOnCreated,
    PartitionReplaceIfMatchOnCreated,
    validate_partition_atomic_batch,
)
from intergrax.integrations.providers.relational_store.postgresql.session import (
    PostgreSQLConnectionProvider,
    PostgreSQLSession,
)

_DOCUMENT_TABLE = "intergrax_document_records"
_ROW_KEY_ORDER_INDEX = "intergrax_document_records_row_key_c"


def _record_to_payload(document: DocumentRecord) -> str:
    return json.dumps(document.model_dump(mode="json"), sort_keys=True)


def _payload_to_record(raw: str) -> DocumentRecord:
    return DocumentRecord.model_validate(json.loads(raw))


def _prefix_end(prefix: str) -> str | None:
    """Smallest string above every string with ``prefix``, in code point order; None when there is none."""
    stem = prefix.rstrip("\U0010ffff")
    if not stem:
        return None
    following = ord(stem[-1]) + 1
    if following == 0xD800:  # surrogates are not characters
        following = 0xE000
    return stem[:-1] + chr(following)


class PostgreSQLDocumentTableClient:
    """One connection provider + schema scope; each store adapter owns a client instance."""

    def __init__(
        self,
        provider: PostgreSQLConnectionProvider,
        *,
        cursor_secret: bytes,
    ) -> None:
        self._provider = provider
        self._cursor_codec = DocumentQueryCursorCodec(secret=cursor_secret)
        self._lock = threading.RLock()
        self._last_query_rows_examined = 0
        self._ensure_table()

    @property
    def connection_provider(self) -> PostgreSQLConnectionProvider:
        return self._provider

    @property
    def query_cursor_codec(self) -> DocumentQueryCursorCodec:
        return self._cursor_codec

    @property
    def last_query_rows_examined(self) -> int:
        return self._last_query_rows_examined

    def _ensure_table(self) -> None:
        """Create the table with its key order index. An existing table is left as it is: building an
        index here would block its writers."""
        with self._provider.connection() as session:
            self._provider.ensure_schema_exists(session)
            if not self._table_present(session):
                session.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))",
                    (f"table:{self._provider.tenant_schema}.{_DOCUMENT_TABLE}",),
                )
                if not self._table_present(session):
                    session.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {_DOCUMENT_TABLE} (
                            partition_key TEXT NOT NULL,
                            row_key TEXT NOT NULL,
                            payload TEXT NOT NULL,
                            PRIMARY KEY (partition_key, row_key)
                        )
                        """,
                    )
                    session.execute(
                        f"""
                        CREATE INDEX IF NOT EXISTS {_ROW_KEY_ORDER_INDEX}
                        ON {_DOCUMENT_TABLE} (partition_key, row_key COLLATE "C")
                        """,
                    )
            session.commit()

    @staticmethod
    def _table_present(session: PostgreSQLSession) -> bool:
        statement = "SELECT 1 AS found FROM pg_tables WHERE schemaname = current_schema() AND tablename = %s"
        return session.execute(statement, (_DOCUMENT_TABLE,)).fetchone() is not None

    def truncate_storage(self) -> None:
        with self._lock:
            with self._provider.connection() as session:
                session.execute(f"DELETE FROM {_DOCUMENT_TABLE}")
                session.commit()

    def close(self) -> None:
        """Store lifecycle hook: close the provider's idle connections."""
        self._provider.close_idle_connections()

    def get(self, partition_key: str, row_key: str) -> DocumentRecord | None:
        with self._lock:
            with self._provider.connection() as session:
                result = session.execute(
                    f"""
                    SELECT payload FROM {_DOCUMENT_TABLE}
                    WHERE partition_key = %s AND row_key = %s
                    """,
                    (partition_key, row_key),
                )
                row = result.fetchone()
                if row is None:
                    return None
                return _payload_to_record(str(row["payload"]))

    def put(self, document: DocumentRecord) -> None:
        payload = _record_to_payload(document)
        with self._lock:
            with self._provider.connection() as session:
                session.execute(
                    f"""
                    INSERT INTO {_DOCUMENT_TABLE} (partition_key, row_key, payload)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (partition_key, row_key)
                    DO UPDATE SET payload = EXCLUDED.payload
                    """,
                    (document.partition_key, document.row_key, payload),
                )
                session.commit()

    def delete(self, partition_key: str, row_key: str) -> None:
        with self._lock:
            with self._provider.connection() as session:
                session.execute(
                    f"DELETE FROM {_DOCUMENT_TABLE} WHERE partition_key = %s AND row_key = %s",
                    (partition_key, row_key),
                )
                session.commit()

    def _read_rows(
        self,
        partition_key: str,
        *,
        row_key_prefix: str | None,
        row_key_upper_bound: str | None,
        after_row_key: str | None = None,
        limit: int | None = None,
    ) -> list[DocumentRecord]:
        """Rows of the key range; with ``limit``, the first ones in row_key order."""
        # Collation "C" orders UTF-8 by code point, as Python compares str.
        conditions = ["partition_key = %s"]
        params: list[object] = [partition_key]
        if row_key_prefix:
            if "\x00" in row_key_prefix:  # text holds no NUL, so no key starts with it
                return []
            conditions.append('row_key COLLATE "C" >= %s')
            params.append(row_key_prefix)
            end = _prefix_end(row_key_prefix)
            if end is not None:
                conditions.append('row_key COLLATE "C" < %s')
                params.append(end)
        if row_key_upper_bound is not None:
            # A key without NUL is at most the bound exactly when it is at most the part before NUL.
            conditions.append('row_key COLLATE "C" <= %s')
            params.append(row_key_upper_bound.partition("\x00")[0])
        if after_row_key is not None:
            conditions.append('row_key COLLATE "C" > %s')
            params.append(after_row_key)
        statement = f"SELECT payload FROM {_DOCUMENT_TABLE} WHERE {' AND '.join(conditions)}"
        if limit is not None:
            statement += ' ORDER BY row_key COLLATE "C" LIMIT %s'
            params.append(limit)
        with self._provider.connection() as session:
            result = session.execute(statement, params)
            return [_payload_to_record(str(row["payload"])) for row in result.fetchall()]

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
        """Keyset page in row_key order; equalities and sort read the whole key range first."""
        validate_document_query_limit(limit)
        normalize_document_data_equalities(data_equalities)
        normalize_document_data_sort(sort)
        with self._lock:
            if data_equalities or sort:
                rows_examined_counter = [0]
                page, next_cursor = query_documents_with_data_filters(
                    rows=self._read_rows(
                        partition_key,
                        row_key_prefix=row_key_prefix,
                        row_key_upper_bound=row_key_upper_bound,
                    ),
                    partition_key=partition_key,
                    limit=limit,
                    row_key_prefix=row_key_prefix,
                    row_key_upper_bound=row_key_upper_bound,
                    data_equalities=data_equalities,
                    sort=sort,
                    cursor_codec=self._cursor_codec,
                    cursor=cursor,
                    rows_examined_counter=rows_examined_counter,
                )
                self._last_query_rows_examined = rows_examined_counter[0]
                return DocumentQueryPageV1(documents=page, next_cursor=next_cursor)

            after_row_key: str | None = None
            if cursor is not None:
                after_row_key = keyset_after_row_key(
                    self._cursor_codec,
                    cursor,
                    partition_key=partition_key,
                    row_key_prefix=row_key_prefix,
                    row_key_upper_bound=row_key_upper_bound,
                )
            rows = self._read_rows(
                partition_key,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
                after_row_key=after_row_key,
                limit=limit + 1,
            )
            page, next_cursor = keyset_page(
                self._cursor_codec,
                rows,
                limit=limit,
                partition_key=partition_key,
                row_key_prefix=row_key_prefix,
                row_key_upper_bound=row_key_upper_bound,
            )
            self._last_query_rows_examined = len(rows)
            return DocumentQueryPageV1(documents=page, next_cursor=next_cursor)

    def put_if_absent(self, document: DocumentRecord) -> bool:
        payload = _record_to_payload(document)
        with self._lock:
            with self._provider.connection() as session:
                result = session.execute(
                    f"""
                    INSERT INTO {_DOCUMENT_TABLE} (partition_key, row_key, payload)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (partition_key, row_key) DO NOTHING
                    """,
                    (document.partition_key, document.row_key, payload),
                )
                session.commit()
                return result.rowcount == 1

    def replace_if_match(
        self,
        *,
        expected: DocumentRecord,
        replacement: DocumentRecord,
    ) -> bool:
        expected_payload = _record_to_payload(expected)
        replacement_payload = _record_to_payload(replacement)
        with self._lock:
            with self._provider.connection() as session:
                result = session.execute(
                    f"""
                    UPDATE {_DOCUMENT_TABLE}
                    SET payload = %s
                    WHERE partition_key = %s AND row_key = %s AND payload = %s
                    """,
                    (
                        replacement_payload,
                        replacement.partition_key,
                        replacement.row_key,
                        expected_payload,
                    ),
                )
                session.commit()
                return result.rowcount == 1

    def delete_if_match(self, *, expected: DocumentRecord) -> bool:
        expected_payload = _record_to_payload(expected)
        with self._lock:
            with self._provider.connection() as session:
                result = session.execute(
                    f"""
                    DELETE FROM {_DOCUMENT_TABLE}
                    WHERE partition_key = %s AND row_key = %s AND payload = %s
                    """,
                    (
                        expected.partition_key,
                        expected.row_key,
                        expected_payload,
                    ),
                )
                session.commit()
                return result.rowcount == 1

    def _partition_batch_lock_key(self, partition_key: str) -> str:
        return f"intergrax:document_partition:{self._provider.tenant_schema}:{partition_key}"

    @staticmethod
    def _acquire_partition_batch_lock(
        session: PostgreSQLSession,
        lock_key: str,
    ) -> None:
        session.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s))",
            (lock_key,),
        )

    @staticmethod
    def _put_if_absent_in_session(
        session: PostgreSQLSession,
        document: DocumentRecord,
    ) -> bool:
        payload = _record_to_payload(document)
        result = session.execute(
            f"""
            INSERT INTO {_DOCUMENT_TABLE} (partition_key, row_key, payload)
            VALUES (%s, %s, %s)
            ON CONFLICT (partition_key, row_key) DO NOTHING
            """,
            (document.partition_key, document.row_key, payload),
        )
        return result.rowcount == 1

    @staticmethod
    def _replace_if_match_in_session(
        session: PostgreSQLSession,
        *,
        expected: DocumentRecord,
        replacement: DocumentRecord,
    ) -> bool:
        expected_payload = _record_to_payload(expected)
        replacement_payload = _record_to_payload(replacement)
        result = session.execute(
            f"""
            UPDATE {_DOCUMENT_TABLE}
            SET payload = %s
            WHERE partition_key = %s AND row_key = %s AND payload = %s
            """,
            (
                replacement_payload,
                replacement.partition_key,
                replacement.row_key,
                expected_payload,
            ),
        )
        return result.rowcount == 1

    def execute_partition_atomic_batch(
        self,
        batch: PartitionAtomicBatch,
    ) -> PartitionAtomicBatchResult:
        validated = validate_partition_atomic_batch(batch)
        lock_key = self._partition_batch_lock_key(validated.partition_key)
        with self._provider.transaction() as session:
            self._acquire_partition_batch_lock(session, lock_key)
            primary_created = self._put_if_absent_in_session(
                session,
                validated.primary_put_if_absent,
            )
            if primary_created:
                for op in validated.on_created_ops:
                    if isinstance(op, PartitionPutIfAbsentOnCreated):
                        if not self._put_if_absent_in_session(session, op.document):
                            raise RuntimeError(
                                "partition_atomic_batch_on_created_conflict",
                            )
                    elif isinstance(op, PartitionReplaceIfMatchOnCreated):
                        if not self._replace_if_match_in_session(
                            session,
                            expected=op.expected,
                            replacement=op.replacement,
                        ):
                            raise RuntimeError(
                                "partition_atomic_batch_on_created_stale",
                            )
                    else:
                        raise TypeError("partition_atomic_batch_on_created_op_invalid")
            return PartitionAtomicBatchResult(primary_created=primary_created)


__all__ = ["PostgreSQLDocumentTableClient"]
