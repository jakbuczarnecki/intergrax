# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Cassandra CQL client — session injected from ``opens.py`` only."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Protocol

from intergrax.integrations._shared.document_store_query_support import prefix_end
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.document_store import DocumentQueryResult, DocumentRecord
from intergrax.integrations.providers.document_store.cassandra.config import CassandraIntegrationConfig
from intergrax.utils import attribute_access


def _decode_payload(raw: object) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise IntegrationConfigurationError("Cassandra payload is not valid JSON") from exc
        if isinstance(parsed, dict):
            return parsed
        raise IntegrationConfigurationError("Cassandra payload must decode to a JSON object")
    raise IntegrationConfigurationError("Unexpected Cassandra payload type")


def _encode_payload(data: Mapping[str, Any]) -> str:
    return json.dumps(dict(data), separators=(",", ":"), sort_keys=True)


def _require_matching_keys(*, expected: DocumentRecord, replacement: DocumentRecord) -> None:
    if expected.partition_key != replacement.partition_key or expected.row_key != replacement.row_key:
        raise ValueError("replace_if_match requires expected and replacement to share partition_key and row_key")


class _CassandraConditionalResult(Protocol):
    """Provider-local LWT result contract (cassandra-driver ``ResultSet.was_applied``)."""

    @property
    def was_applied(self) -> bool: ...


def _was_applied(result: _CassandraConditionalResult) -> bool:
    return result.was_applied


class CassandraCqlClient:
    """Minimal CQL client for partition-scoped document CRUD."""

    def __init__(
        self,
        config: CassandraIntegrationConfig,
        *,
        session: Any,
    ) -> None:
        if not config.contact_points_list():
            raise IntegrationConfigurationError(
                "Cassandra contact_points are required (INTERGRAX_CASSANDRA_CONTACT_POINTS)"
            )
        if not config.keyspace:
            raise IntegrationConfigurationError("Cassandra keyspace is required (INTERGRAX_CASSANDRA_KEYSPACE)")
        self._config = config
        self._session = session
        table = config.qualified_table()
        self._select_one = session.prepare(f"SELECT payload FROM {table} WHERE partition_key = ? AND row_key = ?")
        self._insert = session.prepare(f"INSERT INTO {table} (partition_key, row_key, payload) VALUES (?, ?, ?)")
        self._insert_ttl = session.prepare(
            f"INSERT INTO {table} (partition_key, row_key, payload) VALUES (?, ?, ?) USING TTL ?"
        )
        self._delete = session.prepare(f"DELETE FROM {table} WHERE partition_key = ? AND row_key = ?")
        self._insert_if_absent = session.prepare(
            f"INSERT INTO {table} (partition_key, row_key, payload) VALUES (?, ?, ?) IF NOT EXISTS"
        )
        self._insert_if_absent_ttl = session.prepare(
            f"INSERT INTO {table} (partition_key, row_key, payload) VALUES (?, ?, ?) USING TTL ? IF NOT EXISTS"
        )
        self._update_if_payload = session.prepare(
            f"UPDATE {table} SET payload = ? WHERE partition_key = ? AND row_key = ? IF payload = ?"
        )
        self._update_if_payload_ttl = session.prepare(
            f"UPDATE {table} USING TTL ? SET payload = ? WHERE partition_key = ? AND row_key = ? IF payload = ?"
        )
        self._delete_if_payload = session.prepare(
            f"DELETE FROM {table} WHERE partition_key = ? AND row_key = ? IF payload = ?"
        )
        select = f"SELECT row_key, payload FROM {table} WHERE partition_key = ?"
        self._select_partition = session.prepare(f"{select} LIMIT ?")
        self._select_partition_range = session.prepare(f"{select} AND row_key >= ? AND row_key < ? LIMIT ?")
        self._select_partition_from = session.prepare(f"{select} AND row_key >= ? LIMIT ?")
        self._select_partition_after = session.prepare(f"{select} AND row_key > ? LIMIT ?")
        self._select_partition_before = session.prepare(f"{select} AND row_key < ? LIMIT ?")
        self._select_partition_after_before = session.prepare(f"{select} AND row_key > ? AND row_key < ? LIMIT ?")
        # row_key_upper_bound is inclusive (in-memory and MongoDB stores); the prefix end stays exclusive.
        self._select_partition_range_incl = session.prepare(f"{select} AND row_key >= ? AND row_key <= ? LIMIT ?")
        self._select_partition_before_incl = session.prepare(f"{select} AND row_key <= ? LIMIT ?")
        self._select_partition_after_before_incl = session.prepare(f"{select} AND row_key > ? AND row_key <= ? LIMIT ?")

    @property
    def config(self) -> CassandraIntegrationConfig:
        return self._config

    def get(self, partition_key: str, row_key: str) -> DocumentRecord | None:
        row = self._session.execute(self._select_one, (partition_key, row_key)).one()
        if row is None:
            return None
        payload = attribute_access.optional(row, "payload", None)
        return DocumentRecord(
            partition_key=partition_key,
            row_key=row_key,
            data=_decode_payload(payload),
        )

    def put(self, document: DocumentRecord) -> None:
        payload = _encode_payload(document.data)
        if document.ttl_seconds is not None and document.ttl_seconds > 0:
            self._session.execute(
                self._insert_ttl,
                (
                    document.partition_key,
                    document.row_key,
                    payload,
                    int(document.ttl_seconds),
                ),
            )
            return
        self._session.execute(
            self._insert,
            (document.partition_key, document.row_key, payload),
        )

    def delete(self, partition_key: str, row_key: str) -> None:
        self._session.execute(self._delete, (partition_key, row_key))

    def put_if_absent(self, document: DocumentRecord) -> bool:
        payload = _encode_payload(document.data)
        if document.ttl_seconds is not None and document.ttl_seconds > 0:
            result = self._session.execute(
                self._insert_if_absent_ttl,
                (
                    document.partition_key,
                    document.row_key,
                    payload,
                    int(document.ttl_seconds),
                ),
            )
            return _was_applied(result)
        result = self._session.execute(
            self._insert_if_absent,
            (document.partition_key, document.row_key, payload),
        )
        return _was_applied(result)

    def replace_if_match(
        self,
        *,
        expected: DocumentRecord,
        replacement: DocumentRecord,
    ) -> bool:
        _require_matching_keys(expected=expected, replacement=replacement)
        expected_payload = _encode_payload(expected.data)
        replacement_payload = _encode_payload(replacement.data)
        if replacement.ttl_seconds is not None and replacement.ttl_seconds > 0:
            result = self._session.execute(
                self._update_if_payload_ttl,
                (
                    int(replacement.ttl_seconds),
                    replacement_payload,
                    replacement.partition_key,
                    replacement.row_key,
                    expected_payload,
                ),
            )
        else:
            result = self._session.execute(
                self._update_if_payload,
                (
                    replacement_payload,
                    replacement.partition_key,
                    replacement.row_key,
                    expected_payload,
                ),
            )
        return _was_applied(result)

    def delete_if_match(self, *, expected: DocumentRecord) -> bool:
        expected_payload = _encode_payload(expected.data)
        result = self._session.execute(
            self._delete_if_payload,
            (
                expected.partition_key,
                expected.row_key,
                expected_payload,
            ),
        )
        return _was_applied(result)

    def query(
        self,
        partition_key: str,
        *,
        limit: int = 100,
        row_key_prefix: str | None = None,
        after_row_key: str | None = None,
        row_key_upper_bound: str | None = None,
    ) -> DocumentQueryResult:
        """Keyset read in clustering order; every bound is a bound parameter."""
        bounded_limit = max(1, int(limit))
        lower = row_key_prefix or None
        upper = prefix_end(row_key_prefix) if row_key_prefix else None
        upper_inclusive = False
        if row_key_upper_bound is not None and (upper is None or row_key_upper_bound < upper):
            upper = row_key_upper_bound
            upper_inclusive = True
        if after_row_key is not None:
            if lower is not None and after_row_key < lower:
                after_row_key = None
            else:
                lower = None
        if after_row_key is not None:
            if upper is None:
                statement = self._select_partition_after
                params: tuple[Any, ...] = (partition_key, after_row_key, bounded_limit)
            else:
                statement = (
                    self._select_partition_after_before_incl if upper_inclusive else self._select_partition_after_before
                )
                params = (partition_key, after_row_key, upper, bounded_limit)
        elif lower is not None and upper is None:
            statement = self._select_partition_from
            params = (partition_key, lower, bounded_limit)
        elif lower is not None:
            statement = self._select_partition_range_incl if upper_inclusive else self._select_partition_range
            params = (partition_key, lower, upper, bounded_limit)
        elif upper is not None:
            statement = self._select_partition_before_incl if upper_inclusive else self._select_partition_before
            params = (partition_key, upper, bounded_limit)
        else:
            statement = self._select_partition
            params = (partition_key, bounded_limit)
        rows = self._session.execute(statement, params)
        documents = [
            DocumentRecord(
                partition_key=partition_key,
                row_key=str(attribute_access.optional(row, "row_key", "")),
                data=_decode_payload(attribute_access.optional(row, "payload", None)),
            )
            for row in rows
        ]
        return DocumentQueryResult(documents=documents, total=len(documents))

    def shutdown(self) -> None:
        cluster = attribute_access.optional(self._session, "cluster", None)
        self._session.shutdown()
        if cluster is not None:
            cluster.shutdown()
