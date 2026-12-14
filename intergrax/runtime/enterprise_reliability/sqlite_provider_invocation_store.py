# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Dedicated SQLite ``ProviderInvocationStore`` (PROD-Q-R1-PIS-01 / ADR-03)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from intergrax.contracts.provider_invocation import (
    SCHEMA_PROVIDER_INVOCATION_OUTCOME_V1,
    SCHEMA_PROVIDER_INVOCATION_V1,
    ProviderInvocation,
    ProviderInvocationOutcome,
)
from intergrax.contracts.provider_invocation_store import (
    ProviderInvocationConflictError,
    ProviderInvocationIntentWriteResult,
    ProviderInvocationOutcomeConflictError,
    ProviderInvocationPersistenceError,
    ProviderInvocationStore,
    ProviderInvocationStoreError,
    provider_invocation_outcomes_equivalent,
    provider_invocations_equivalent,
)
from intergrax.runtime.attestation.canonical_json import canonical_json_text

_SCHEMA_META_KEY = "schema_version"
_UNCERTAIN_WRITE_META_KEY = "durable_write_uncertain"
_WAL_SWITCH_ATTEMPTS = 100
_WAL_SWITCH_PAUSE_SECONDS = 0.05
_SCHEMA_VERSION = "2"
_LEGACY_SCHEMA_VERSION = "1"
# Rows written before tenant identity existed (schema 1) carry this marker. A tenant id is never empty, so no tenant
# read can match such a row and no tenant can claim or complete its invocation id.
_LEGACY_TENANT_MARKER = ""
_TENANT_TABLES = ("provider_invocation_intents", "provider_invocation_outcomes")

_REQUIRED_TABLES = frozenset(
    {
        "provider_invocation_store_meta",
        "provider_invocation_intents",
        "provider_invocation_outcomes",
    },
)


def _require_tenant(tenant_id: str) -> str:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ProviderInvocationStoreError("tenant_id is required to read provider invocation records")
    return tenant_id.strip()


def _encode_invocation(invocation: ProviderInvocation) -> str:
    return canonical_json_text(invocation.model_dump(mode="json"))


def _decode_invocation(payload: str) -> ProviderInvocation:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ProviderInvocationPersistenceError(
            "corrupt provider invocation payload in store",
        ) from exc
    if not isinstance(data, dict):
        raise ProviderInvocationPersistenceError(
            "corrupt provider invocation payload in store",
        )
    if data.get("schema_version") != SCHEMA_PROVIDER_INVOCATION_V1:
        raise ProviderInvocationPersistenceError("invalid provider invocation schema in store")
    try:
        return ProviderInvocation.model_validate(data)
    except ValidationError as exc:
        raise ProviderInvocationPersistenceError(
            "invalid provider invocation payload in store",
        ) from exc


def _encode_outcome(outcome: ProviderInvocationOutcome) -> str:
    return canonical_json_text(outcome.model_dump(mode="json"))


def _decode_outcome(payload: str) -> ProviderInvocationOutcome:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ProviderInvocationPersistenceError(
            "corrupt provider invocation outcome payload in store",
        ) from exc
    if not isinstance(data, dict):
        raise ProviderInvocationPersistenceError(
            "corrupt provider invocation outcome payload in store",
        )
    if data.get("schema_version") != SCHEMA_PROVIDER_INVOCATION_OUTCOME_V1:
        raise ProviderInvocationPersistenceError(
            "invalid provider invocation outcome schema in store",
        )
    try:
        return ProviderInvocationOutcome.model_validate(data)
    except ValidationError as exc:
        raise ProviderInvocationPersistenceError(
            "invalid provider invocation outcome payload in store",
        ) from exc


class SQLiteProviderInvocationStore(ProviderInvocationStore):
    """Process-local durable invocation intent/outcome store (WAL, synchronous=FULL)."""

    __slots__ = ("_closed", "_db_path", "_had_existing_content", "_lock", "_writes_uncertain")

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.RLock()
        self._closed = False
        self._writes_uncertain = False
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._had_existing_content = self._db_path.exists() and self._db_path.stat().st_size > 0
        self._bootstrap_schema()

    @property
    def is_durable(self) -> bool:
        return True

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                conn = sqlite3.connect(self._db_path)
                try:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                finally:
                    conn.close()
            except sqlite3.Error:
                pass
            self._closed = True

    def _ensure_operational(self) -> None:
        if self._closed:
            raise ProviderInvocationPersistenceError("provider invocation store is closed")
        if self._writes_uncertain:
            raise ProviderInvocationPersistenceError(
                "provider invocation store transaction outcome uncertain",
            )

    def _connect(self) -> sqlite3.Connection:
        self._ensure_operational()
        try:
            conn = sqlite3.connect(self._db_path)
            self._enable_wal(conn)
            conn.execute("PRAGMA synchronous=FULL;")
            conn.row_factory = sqlite3.Row
        except sqlite3.Error as exc:
            raise ProviderInvocationPersistenceError(str(exc)) from exc
        return conn

    @staticmethod
    def _enable_wal(conn: sqlite3.Connection) -> None:
        """Switch to WAL; the first switch answers BUSY at once while a parallel first start runs."""
        for attempt in range(_WAL_SWITCH_ATTEMPTS):
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or attempt == _WAL_SWITCH_ATTEMPTS - 1:
                    raise
                time.sleep(_WAL_SWITCH_PAUSE_SECONDS)

    def read_owned_connection_durability_pragmas(self) -> tuple[str, int]:
        """Non-authoritative qualification surface: pragmas on an application-owned connection."""
        with self._managed_connection() as conn:
            journal = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            synchronous = int(conn.execute("PRAGMA synchronous;").fetchone()[0])
        return journal, synchronous

    @contextmanager
    def _managed_connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
            finally:
                conn.close()

    @staticmethod
    def _list_user_tables(conn: sqlite3.Connection) -> set[str]:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
        ).fetchall()
        return {row[0] for row in rows}

    @staticmethod
    def _read_schema_version(conn: sqlite3.Connection) -> str | None:
        try:
            row = conn.execute(
                "SELECT value FROM provider_invocation_store_meta WHERE key = ?",
                (_SCHEMA_META_KEY,),
            ).fetchone()
        except sqlite3.Error:
            return None
        if row is None:
            return None
        return str(row["value"])

    @staticmethod
    def _read_uncertain_write_flag(conn: sqlite3.Connection) -> bool:
        try:
            row = conn.execute(
                "SELECT value FROM provider_invocation_store_meta WHERE key = ?",
                (_UNCERTAIN_WRITE_META_KEY,),
            ).fetchone()
        except sqlite3.Error:
            return False
        return row is not None and row["value"] == "1"

    @staticmethod
    def _create_schema_v1(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE provider_invocation_store_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """,
        )
        conn.execute(
            """
            CREATE TABLE provider_invocation_intents (
                invocation_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            """,
        )
        conn.execute(
            """
            CREATE TABLE provider_invocation_outcomes (
                invocation_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            """,
        )
        conn.execute(
            "INSERT INTO provider_invocation_store_meta (key, value) VALUES (?, ?)",
            (_SCHEMA_META_KEY, _SCHEMA_VERSION),
        )

    def _persist_uncertain_write_marker(self) -> None:
        """Best-effort separate transaction; not atomic with the failed write txn."""
        try:
            conn = sqlite3.connect(self._db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO provider_invocation_store_meta (key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (_UNCERTAIN_WRITE_META_KEY, "1"),
                )
                conn.commit()
            finally:
                conn.close()
        except sqlite3.Error as exc:
            raise ProviderInvocationPersistenceError(
                "failed to persist durable provider invocation write-uncertainty marker",
            ) from exc

    @staticmethod
    def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
        """Add tenant columns; legacy rows get the marker and stay invisible to every tenant."""
        try:
            conn.execute("BEGIN IMMEDIATE")
            for table in _TENANT_TABLES:
                columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if "tenant_id" not in columns:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN tenant_id TEXT NOT NULL DEFAULT '{_LEGACY_TENANT_MARKER}'",
                    )
            conn.execute(
                "UPDATE provider_invocation_store_meta SET value = ? WHERE key = ?",
                (_SCHEMA_VERSION, _SCHEMA_META_KEY),
            )
            conn.commit()
        except sqlite3.Error as exc:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise ProviderInvocationPersistenceError(
                f"provider invocation store migration failed:{exc}",
            ) from exc

    def _create_schema_if_absent(self, conn: sqlite3.Connection) -> bool:
        """Create the v1 schema atomically when no table exists; return True if created."""
        try:
            conn.execute("BEGIN IMMEDIATE")
            if self._list_user_tables(conn):
                conn.rollback()
                return False
            self._create_schema_v1(conn)
            conn.commit()
        except sqlite3.Error as exc:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise ProviderInvocationPersistenceError(
                f"provider invocation store schema creation failed:{exc}",
            ) from exc
        return True

    def _bootstrap_schema(self) -> None:
        with self._managed_connection() as conn:
            # Creation is one write transaction, re-checked once the write lock is held:
            # a parallel first start either created the schema before us (verify it
            # below) or waits for ours, and a failure leaves no partial schema behind.
            if self._create_schema_if_absent(conn):
                return

            row = conn.execute("PRAGMA integrity_check;").fetchone()
            if row is None or row[0] != "ok":
                raise ProviderInvocationPersistenceError(
                    "provider invocation sqlite integrity check failed",
                )

            tables = self._list_user_tables(conn)
            if tables != _REQUIRED_TABLES:
                raise ProviderInvocationPersistenceError(
                    "incomplete provider invocation store schema",
                )

            version = self._read_schema_version(conn)
            if version is None:
                raise ProviderInvocationPersistenceError(
                    "missing provider invocation store schema metadata",
                )
            if version == _LEGACY_SCHEMA_VERSION:
                self._migrate_v1_to_v2(conn)
                version = _SCHEMA_VERSION
            if version != _SCHEMA_VERSION:
                raise ProviderInvocationPersistenceError(
                    f"unsupported provider invocation store schema:{version}",
                )

            if self._read_uncertain_write_flag(conn):
                self._writes_uncertain = True

    @staticmethod
    def _connection_commit(conn: sqlite3.Connection) -> None:
        conn.commit()

    @staticmethod
    def _connection_rollback(conn: sqlite3.Connection) -> None:
        conn.rollback()

    def _invocation_row_visible(
        self,
        conn: sqlite3.Connection,
        invocation_id: str,
    ) -> bool:
        row = conn.execute(
            "SELECT 1 FROM provider_invocation_intents WHERE invocation_id = ?",
            (invocation_id,),
        ).fetchone()
        return row is not None

    def _outcome_row_visible(
        self,
        conn: sqlite3.Connection,
        invocation_id: str,
    ) -> bool:
        row = conn.execute(
            "SELECT 1 FROM provider_invocation_outcomes WHERE invocation_id = ?",
            (invocation_id,),
        ).fetchone()
        return row is not None

    def _commit_transaction(
        self,
        conn: sqlite3.Connection,
        *,
        pending_invocation_id: str | None = None,
        pending_outcome_id: str | None = None,
    ) -> None:
        try:
            self._connection_commit(conn)
        except sqlite3.Error as exc:
            rollback_ok = False
            try:
                self._connection_rollback(conn)
                rollback_ok = True
            except sqlite3.Error:
                rollback_ok = False

            uncertain = not rollback_ok
            if rollback_ok and pending_invocation_id is not None:
                if self._invocation_row_visible(conn, pending_invocation_id):
                    uncertain = True
            if rollback_ok and pending_outcome_id is not None:
                if self._outcome_row_visible(conn, pending_outcome_id):
                    uncertain = True

            if uncertain:
                self._writes_uncertain = True
            raise ProviderInvocationPersistenceError(str(exc)) from exc

    def _flush_uncertain_write_marker_if_needed(self) -> None:
        if not self._writes_uncertain:
            return
        self._persist_uncertain_write_marker()

    def insert_invocation_if_absent(
        self,
        invocation: ProviderInvocation,
    ) -> ProviderInvocationIntentWriteResult:
        try:
            with self._managed_connection() as conn:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    row = conn.execute(
                        "SELECT payload, tenant_id FROM provider_invocation_intents WHERE invocation_id = ?",
                        (invocation.invocation_id,),
                    ).fetchone()
                    if row is not None and row["tenant_id"] != invocation.tenant_id:
                        self._connection_rollback(conn)
                        raise ProviderInvocationConflictError(
                            f"provider invocation conflict:{invocation.invocation_id}",
                        )
                    if row is not None:
                        existing = _decode_invocation(row["payload"])
                        if provider_invocations_equivalent(existing, invocation):
                            self._connection_rollback(conn)
                            return ProviderInvocationIntentWriteResult.EQUIVALENT_NOOP
                        self._connection_rollback(conn)
                        raise ProviderInvocationConflictError(
                            f"provider invocation conflict:{invocation.invocation_id}",
                        )
                    conn.execute(
                        "INSERT INTO provider_invocation_intents (invocation_id, tenant_id, payload) VALUES (?, ?, ?)",
                        (
                            invocation.invocation_id,
                            invocation.tenant_id,
                            _encode_invocation(invocation),
                        ),
                    )
                    self._commit_transaction(
                        conn,
                        pending_invocation_id=invocation.invocation_id,
                    )
                    return ProviderInvocationIntentWriteResult.INSERTED
                except ProviderInvocationConflictError:
                    raise
                except ProviderInvocationPersistenceError:
                    raise
                except sqlite3.Error as exc:
                    try:
                        self._connection_rollback(conn)
                    except sqlite3.Error:
                        self._writes_uncertain = True
                    raise ProviderInvocationPersistenceError(str(exc)) from exc
        except ProviderInvocationPersistenceError:
            self._flush_uncertain_write_marker_if_needed()
            raise

    def put_invocation(self, invocation: ProviderInvocation) -> None:
        result = self.insert_invocation_if_absent(invocation)
        if result is ProviderInvocationIntentWriteResult.EQUIVALENT_NOOP:
            return
        if result is not ProviderInvocationIntentWriteResult.INSERTED:
            raise ProviderInvocationPersistenceError(
                "unexpected provider invocation insert result",
            )

    def get_invocation(
        self,
        invocation_id: str,
        *,
        tenant_id: str,
    ) -> ProviderInvocation | None:
        tenant_id = _require_tenant(tenant_id)
        with self._managed_connection() as conn:
            try:
                row = conn.execute(
                    "SELECT payload FROM provider_invocation_intents WHERE invocation_id = ? AND tenant_id = ?",
                    (invocation_id, tenant_id),
                ).fetchone()
            except sqlite3.Error as exc:
                raise ProviderInvocationPersistenceError(str(exc)) from exc
            if row is None:
                return None
            return _decode_invocation(row["payload"])

    def put_outcome(self, outcome: ProviderInvocationOutcome) -> None:
        """Persist an outcome; an outcome without an intent row is accepted by contract.

        The port rejects only a conflicting final outcome and another tenant's
        invocation; every in-memory twin accepts an orphan outcome the same way.
        """
        try:
            with self._managed_connection() as conn:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    intent = conn.execute(
                        "SELECT tenant_id FROM provider_invocation_intents WHERE invocation_id = ?",
                        (outcome.invocation_id,),
                    ).fetchone()
                    if intent is not None and intent["tenant_id"] != outcome.tenant_id:
                        self._connection_rollback(conn)
                        raise ProviderInvocationOutcomeConflictError(
                            f"provider invocation outcome conflict:{outcome.invocation_id}",
                        )
                    row = conn.execute(
                        "SELECT payload, tenant_id FROM provider_invocation_outcomes WHERE invocation_id = ?",
                        (outcome.invocation_id,),
                    ).fetchone()
                    if row is not None and row["tenant_id"] != outcome.tenant_id:
                        self._connection_rollback(conn)
                        raise ProviderInvocationOutcomeConflictError(
                            f"provider invocation outcome conflict:{outcome.invocation_id}",
                        )
                    if row is not None:
                        existing = _decode_outcome(row["payload"])
                        if provider_invocation_outcomes_equivalent(existing, outcome):
                            self._connection_rollback(conn)
                            return
                        self._connection_rollback(conn)
                        raise ProviderInvocationOutcomeConflictError(
                            f"provider invocation outcome conflict:{outcome.invocation_id}",
                        )
                    conn.execute(
                        "INSERT INTO provider_invocation_outcomes (invocation_id, tenant_id, payload) VALUES (?, ?, ?)",
                        (outcome.invocation_id, outcome.tenant_id, _encode_outcome(outcome)),
                    )
                    self._commit_transaction(
                        conn,
                        pending_outcome_id=outcome.invocation_id,
                    )
                except (
                    ProviderInvocationOutcomeConflictError,
                    ProviderInvocationPersistenceError,
                ):
                    raise
                except sqlite3.Error as exc:
                    try:
                        self._connection_rollback(conn)
                    except sqlite3.Error:
                        self._writes_uncertain = True
                    raise ProviderInvocationPersistenceError(str(exc)) from exc
        except ProviderInvocationPersistenceError:
            self._flush_uncertain_write_marker_if_needed()
            raise

    def get_outcome(
        self,
        invocation_id: str,
        *,
        tenant_id: str,
    ) -> ProviderInvocationOutcome | None:
        tenant_id = _require_tenant(tenant_id)
        with self._managed_connection() as conn:
            try:
                row = conn.execute(
                    "SELECT payload FROM provider_invocation_outcomes WHERE invocation_id = ? AND tenant_id = ?",
                    (invocation_id, tenant_id),
                ).fetchone()
            except sqlite3.Error as exc:
                raise ProviderInvocationPersistenceError(str(exc)) from exc
            if row is None:
                return None
            return _decode_outcome(row["payload"])


def open_provider_invocation_store_at(db_path: Path) -> SQLiteProviderInvocationStore:
    """Open a path-backed durable ``ProviderInvocationStore`` (explicit path required)."""
    return SQLiteProviderInvocationStore(db_path)


__all__ = [
    "SQLiteProviderInvocationStore",
    "open_provider_invocation_store_at",
]
