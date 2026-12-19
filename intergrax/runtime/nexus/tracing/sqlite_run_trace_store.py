# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from intergrax.contracts.persisted_run_trace import (
    PersistedRun,
    PersistedTraceEvent,
    RunMetadata,
    RunSummary,
    decode_persisted_run_error,
    decode_persisted_run_stats,
    decode_persisted_trace_event,
    run_error_to_storage_dict,
    run_stats_to_storage_dict,
)
from intergrax.runtime.nexus.tracing.persistence_models import (
    RunTraceStore,
    SerializedTraceEvent,
)
from intergrax.runtime.nexus.tracing.trace_models import TraceEvent


class SQLiteRunTraceStore(RunTraceStore):
    """
    Minimal production-grade SQLite-backed trace store.

    Responsibilities:
    - Persist run metadata
    - Persist ordered run events
    - Reconstruct PersistedRun for replay

    This is a P0 minimal implementation.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path: Path = db_path
        self._ensure_schema()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _ensure_schema(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    stats_json TEXT NOT NULL,
                    error_json TEXT
                );
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    ts_utc TEXT NOT NULL,
                    event_json TEXT NOT NULL
                );
                """
            )

    def append_event(self, event: TraceEvent) -> None:
        """
        Persist single trace event in append-only manner.
        """

        serialized = SerializedTraceEvent.from_trace_event(event)
        event_json: str = json.dumps(asdict(serialized))

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO run_events (run_id, seq, ts_utc, event_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    serialized.run_id,
                    serialized.seq,
                    serialized.ts_utc,
                    event_json,
                ),
            )

    def finalize_run(self, run_id: str, metadata: RunMetadata) -> None:
        """
        Persist RunMetadata for a completed run.

        Must strictly follow RunTraceWriter contract.
        """

        if run_id != metadata.run_id:
            raise ValueError("run_id mismatch in finalize_run.")

        from intergrax.runtime.nexus.tracing.parser_trace_flush import export_parser_traces_from_events

        with self._get_connection() as conn:
            event_rows = conn.execute(
                """
                SELECT event_json
                FROM run_events
                WHERE run_id = ?
                ORDER BY seq ASC
                """,
                (run_id,),
            ).fetchall()
        export_parser_traces_from_events(json.loads(row[0]) for row in event_rows)

        stats_json: str = json.dumps(run_stats_to_storage_dict(metadata.stats))

        error_json: str | None = None
        if metadata.error is not None:
            error_json = json.dumps(run_error_to_storage_dict(metadata.error))

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id,
                    session_id,
                    user_id,
                    tenant_id,
                    started_at_utc,
                    stats_json,
                    error_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metadata.run_id,
                    metadata.session_id,
                    metadata.user_id,
                    metadata.tenant_id,
                    metadata.started_at_utc,
                    stats_json,
                    error_json,
                ),
            )

    def read_run(self, run_id: str, tenant_id: str) -> PersistedRun:
        """
        Reconstruct PersistedRun from SQLite storage.
        """

        with self._get_connection() as conn:
            run_row = conn.execute(
                """
                SELECT run_id,
                       session_id,
                       user_id,
                       tenant_id,
                       started_at_utc,
                       stats_json,
                       error_json
                FROM runs
                WHERE run_id = ?
                AND tenant_id = ?
                """,
                (
                    run_id,
                    tenant_id,
                ),
            ).fetchone()

            if run_row is None:
                raise ValueError(f"Run not found: {run_id}")

            (
                db_run_id,
                session_id,
                user_id,
                tenant_id,
                started_at_utc,
                stats_json,
                error_json,
            ) = run_row

            stats_dict = json.loads(stats_json)
            stats = decode_persisted_run_stats(stats_dict)

            error = None
            if error_json is not None:
                error_dict = json.loads(error_json)
                error = decode_persisted_run_error(error_dict)

            metadata = RunMetadata(
                run_id=db_run_id,
                session_id=session_id,
                user_id=user_id,
                tenant_id=tenant_id,
                started_at_utc=started_at_utc,
                stats=stats,
                error=error,
            )

            event_rows = conn.execute(
                """
                SELECT event_json
                FROM run_events
                WHERE run_id = ?
                ORDER BY seq ASC
                """,
                (run_id,),
            ).fetchall()

            events: list[PersistedTraceEvent] = [decode_persisted_trace_event(json.loads(row[0])) for row in event_rows]

        return PersistedRun(metadata=metadata, events=events)

    def list_runs(self, tenant_id: str, *, limit: int = 50) -> list[RunSummary]:
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    r.run_id,
                    r.tenant_id,
                    r.user_id,
                    r.session_id,
                    r.started_at_utc,
                    r.stats_json,
                    (
                        SELECT COUNT(*)
                        FROM run_events e
                        WHERE e.run_id = r.run_id
                    ) AS event_count
                FROM runs r
                WHERE r.tenant_id = ?
                ORDER BY r.started_at_utc DESC
                LIMIT ?
                """,
                (tenant_id, limit),
            ).fetchall()

        summaries: list[RunSummary] = []
        for row in rows:
            stats_dict = json.loads(row[5])
            summaries.append(
                RunSummary(
                    run_id=row[0],
                    tenant_id=row[1],
                    user_id=row[2],
                    session_id=row[3],
                    started_at_utc=row[4],
                    duration_ms=int(stats_dict.get("duration_ms", 0)),
                    event_count=int(row[6]),
                )
            )
        return summaries
