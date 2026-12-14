# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""SQLite implementation of TaskMemoryPersistence."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from intergrax.runtime.task_memory.models import (
    SCHEMA_TASK_MEMORY_RECORD_V1,
    TaskMemoryRecord,
)
from intergrax.runtime.task_memory.persistence_contract import TaskMemoryPersistence
from intergrax.runtime.task_memory.sqlite_row_legacy import task_memory_record_from_sqlite_row
from intergrax.utils.sqlite_schema_migration import locked_schema_migration


def _escape_like(value: str) -> str:
    """Escape LIKE wildcards and the backslash escape character itself."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class SQLiteTaskMemoryStore(TaskMemoryPersistence):
    def __init__(self, *, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with locked_schema_migration(self._connection()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    provenance_json TEXT NOT NULL DEFAULT '{}',
                    schema_version TEXT,
                    UNIQUE (tenant_id, task_id, namespace, key)
                );
                """
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(task_memory)").fetchall()}
            if "schema_version" not in columns:
                conn.execute("ALTER TABLE task_memory ADD COLUMN schema_version TEXT")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_task_memory_task
                ON task_memory (tenant_id, task_id, namespace, key);
                """
            )

    def put(self, record: TaskMemoryRecord) -> TaskMemoryRecord:
        payload = record.model_dump(mode="json")
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO task_memory (
                    record_id, tenant_id, task_id, namespace, key,
                    value_json, created_at_utc, updated_at_utc, provenance_json,
                    schema_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, task_id, namespace, key) DO UPDATE SET
                    record_id = excluded.record_id,
                    value_json = excluded.value_json,
                    updated_at_utc = excluded.updated_at_utc,
                    provenance_json = excluded.provenance_json,
                    schema_version = excluded.schema_version
                """,
                (
                    record.record_id,
                    record.tenant_id,
                    record.task_id,
                    record.namespace,
                    record.key,
                    json.dumps(payload["value"]),
                    record.created_at_utc,
                    record.updated_at_utc,
                    json.dumps(payload.get("provenance") or {}),
                    SCHEMA_TASK_MEMORY_RECORD_V1,
                ),
            )
        return record

    def get(
        self,
        *,
        tenant_id: str,
        task_id: str,
        namespace: str,
        key: str,
    ) -> TaskMemoryRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT record_id, tenant_id, task_id, namespace, key,
                       value_json, created_at_utc, updated_at_utc, provenance_json,
                       schema_version
                FROM task_memory
                WHERE tenant_id = ? AND task_id = ? AND namespace = ? AND key = ?
                """,
                (tenant_id, task_id, namespace, key),
            ).fetchone()
            if row is None:
                return None
            record = self._row_to_record(row, conn=conn)
            conn.commit()
            return record

    def delete(
        self,
        *,
        tenant_id: str,
        task_id: str,
        namespace: str,
        key: str,
    ) -> bool:
        with self._connection() as conn:
            cursor = conn.execute(
                """
                DELETE FROM task_memory
                WHERE tenant_id = ? AND task_id = ? AND namespace = ? AND key = ?
                """,
                (tenant_id, task_id, namespace, key),
            )
        return cursor.rowcount > 0

    def list_records(
        self,
        *,
        tenant_id: str,
        task_id: str,
        namespace: str,
        prefix: str = "",
        limit: int = 100,
    ) -> list[TaskMemoryRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT record_id, tenant_id, task_id, namespace, key,
                       value_json, created_at_utc, updated_at_utc, provenance_json,
                       schema_version
                FROM task_memory
                WHERE tenant_id = ? AND task_id = ? AND namespace = ?
                  AND key LIKE ? ESCAPE '\\'
                ORDER BY key ASC
                LIMIT ?
                """,
                (tenant_id, task_id, namespace, f"{_escape_like(prefix)}%", limit),
            ).fetchall()
            records = [self._row_to_record(row, conn=conn) for row in rows]
            conn.commit()
            return records

    def count_for_task(self, *, tenant_id: str, task_id: str) -> int:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM task_memory
                WHERE tenant_id = ? AND task_id = ?
                """,
                (tenant_id, task_id),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def clear_task(self, *, tenant_id: str, task_id: str) -> int:
        with self._connection() as conn:
            cursor = conn.execute(
                """
                DELETE FROM task_memory
                WHERE tenant_id = ? AND task_id = ?
                """,
                (tenant_id, task_id),
            )
        return cursor.rowcount

    def _row_to_record(self, row: sqlite3.Row, *, conn: sqlite3.Connection | None = None) -> TaskMemoryRecord:
        record = task_memory_record_from_sqlite_row(row)
        if row["schema_version"] is None and conn is not None:
            conn.execute(
                """
                UPDATE task_memory
                SET schema_version = ?
                WHERE tenant_id = ? AND task_id = ? AND namespace = ? AND key = ?
                """,
                (
                    SCHEMA_TASK_MEMORY_RECORD_V1,
                    record.tenant_id,
                    record.task_id,
                    record.namespace,
                    record.key,
                ),
            )
        return record
