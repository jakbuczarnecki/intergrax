# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""SQLite checkpoint store for resumable tasks (Phase F.4)."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from intergrax.contracts.execution_terminal import ExecutionTerminalOutcome, ExecutionTerminalRecord
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    DEFAULT_TASK_CHECKPOINTS_DB,
    ENV_TASK_CHECKPOINTS_DB,
)
from intergrax.runtime.long_running.checkpoint_revision import (
    CheckpointIdConflictError,
    CheckpointRevisionRequiredError,
    StaleCheckpointWriteError,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.paused_row_isolation import read_paused_checkpoints
from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint
from intergrax.runtime.long_running.scheduled_resume import (
    ScheduledResume,
    ScheduledResumeStatus,
    normalize_utc_iso,
    validate_scheduled_resume_for_persistence,
)
from intergrax.runtime.long_running.scheduled_resume_metadata import (
    ScheduledResumeMetadataValidationError,
)
from intergrax.runtime.long_running.scheduler_claim import (
    ScheduledResumeCancellationError,
    ScheduledResumeClaim,
    ScheduledResumeScheduleConflictError,
    SchedulerActionClaim,
)
from intergrax.runtime.long_running.uncertain_reconciler import StartedMarker, UncertainOutcome
from intergrax.runtime.long_running.uncertain_store_support import (
    collect_uncertain_entries,
    started_marker_from_row,
    uncertain_target_status,
)
from intergrax.runtime.task.task_state import TaskState
from intergrax.utils.sqlite_schema_migration import locked_schema_migration

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_TASK_CHECKPOINTS_DB",
    "ENV_TASK_CHECKPOINTS_DB",
    "SQLiteTaskCheckpointStore",
    "resolve_task_checkpoints_db_path",
]

_PAUSED_TASK_STATES = (
    TaskState.WAITING_FOR_HUMAN.value,
    TaskState.WAITING_FOR_RESOURCES.value,
    TaskState.NEEDS_MORE_INFORMATION.value,
)

_SCHEDULER_LEDGER_STARTED = "started"
_SCHEDULER_LEDGER_COMPLETED = "completed"
_SCHEDULER_LEDGER_UNCERTAIN = "uncertain"


def resolve_task_checkpoints_db_path(explicit: Path | None = None) -> Path:
    from intergrax.integrations.providers.relational_store.sqlite.paths import (
        resolve_task_checkpoints_db_path as _resolve,
    )

    return _resolve(explicit)


class SQLiteTaskCheckpointStore(TaskCheckpointPersistence):
    def __init__(self, *, db_path: Path) -> None:
        self._db_path = db_path
        self._ensure_schema()

    @property
    def survives_process_restart(self) -> bool:
        """Declared durability of this checkpoint backend (file-backed SQLite; ``:memory:`` is not durable)."""
        return str(self._db_path) != ":memory:"

    def _connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with locked_schema_migration(self._connection()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    resume_token TEXT NOT NULL,
                    task_state TEXT NOT NULL,
                    task_snapshot_json TEXT NOT NULL,
                    progress_message TEXT NOT NULL DEFAULT '',
                    notify_channel TEXT,
                    created_at_utc TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_task_checkpoints_task
                ON task_checkpoints (task_id, tenant_id, created_at_utc DESC);
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_task_checkpoints_token
                ON task_checkpoints (task_id, tenant_id, resume_token);
                """
            )
            checkpoint_columns = {row[1] for row in conn.execute("PRAGMA table_info(task_checkpoints)").fetchall()}
            if "runtime_checkpoint_json" not in checkpoint_columns:
                conn.execute(
                    "ALTER TABLE task_checkpoints ADD COLUMN runtime_checkpoint_json TEXT",
                )
            self._migrate_checkpoint_revisions(conn)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scheduled_resumes (
                    schedule_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    resume_token TEXT NOT NULL,
                    run_at_utc TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    resume_metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at_utc TEXT NOT NULL,
                    owner_id TEXT,
                    lease_expires_at_utc TEXT,
                    fence INTEGER NOT NULL DEFAULT 0,
                    started_fence INTEGER,
                    started_count INTEGER
                );
                """
            )
            scheduled_columns = {row[1] for row in conn.execute("PRAGMA table_info(scheduled_resumes)").fetchall()}
            if "owner_id" not in scheduled_columns:
                conn.execute("ALTER TABLE scheduled_resumes ADD COLUMN owner_id TEXT")
            if "lease_expires_at_utc" not in scheduled_columns:
                conn.execute(
                    "ALTER TABLE scheduled_resumes ADD COLUMN lease_expires_at_utc TEXT",
                )
            if "fence" not in scheduled_columns:
                conn.execute(
                    "ALTER TABLE scheduled_resumes ADD COLUMN fence INTEGER NOT NULL DEFAULT 0",
                )
            if "started_fence" not in scheduled_columns:
                # Nullable on purpose: a pre-existing row reads as "unknown" (None), never "not started".
                conn.execute("ALTER TABLE scheduled_resumes ADD COLUMN started_fence INTEGER")
            if "started_count" not in scheduled_columns:
                conn.execute("ALTER TABLE scheduled_resumes ADD COLUMN started_count INTEGER")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_scheduled_resumes_due
                ON scheduled_resumes (status, run_at_utc);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scheduler_ledger (
                    ledger_key TEXT PRIMARY KEY,
                    action TEXT NOT NULL,
                    executed_at_utc TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'completed',
                    owner_id TEXT,
                    lease_expires_at_utc TEXT,
                    fence INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            ledger_columns = {row[1] for row in conn.execute("PRAGMA table_info(scheduler_ledger)").fetchall()}
            if "status" not in ledger_columns:
                conn.execute(
                    "ALTER TABLE scheduler_ledger ADD COLUMN status TEXT NOT NULL DEFAULT 'completed'",
                )
            if "owner_id" not in ledger_columns:
                conn.execute("ALTER TABLE scheduler_ledger ADD COLUMN owner_id TEXT")
            if "lease_expires_at_utc" not in ledger_columns:
                conn.execute(
                    "ALTER TABLE scheduler_ledger ADD COLUMN lease_expires_at_utc TEXT",
                )
            if "fence" not in ledger_columns:
                conn.execute(
                    "ALTER TABLE scheduler_ledger ADD COLUMN fence INTEGER NOT NULL DEFAULT 0",
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_execution_terminal (
                    tenant_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    run_id TEXT,
                    outcome TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    recorded_at_utc TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, task_id)
                );
                """
            )

    def get_terminal_record(self, *, tenant_id: str, task_id: str) -> ExecutionTerminalRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT tenant_id, task_id, run_id, outcome, reason, recorded_at_utc
                FROM task_execution_terminal
                WHERE tenant_id = ? AND task_id = ?
                """,
                (tenant_id, task_id),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_terminal_record(row)

    def put_terminal_record_if_absent(self, record: ExecutionTerminalRecord) -> bool:
        with self._connection() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO task_execution_terminal (
                        tenant_id, task_id, run_id, outcome, reason, recorded_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.tenant_id,
                        record.task_id,
                        str(record.run_id) if record.run_id is not None else None,
                        record.outcome.value,
                        record.reason,
                        record.recorded_at_utc,
                    ),
                )
                conn.commit()
            except sqlite3.IntegrityError:
                return False
        return True

    @staticmethod
    def _migrate_checkpoint_revisions(conn: sqlite3.Connection) -> None:
        checkpoint_columns = {row[1] for row in conn.execute("PRAGMA table_info(task_checkpoints)").fetchall()}
        if "checkpoint_revision" not in checkpoint_columns:
            conn.execute(
                "ALTER TABLE task_checkpoints ADD COLUMN checkpoint_revision INTEGER",
            )
        unmigrated = conn.execute(
            "SELECT COUNT(*) FROM task_checkpoints WHERE checkpoint_revision IS NULL",
        ).fetchone()
        if unmigrated is not None and int(unmigrated[0]) > 0:
            streams = conn.execute(
                """
                SELECT DISTINCT tenant_id, task_id
                FROM task_checkpoints
                WHERE checkpoint_revision IS NULL
                """,
            ).fetchall()
            for stream in streams:
                rows = conn.execute(
                    """
                    SELECT checkpoint_id
                    FROM task_checkpoints
                    WHERE tenant_id = ? AND task_id = ? AND checkpoint_revision IS NULL
                    ORDER BY rowid ASC
                    """,
                    (stream["tenant_id"], stream["task_id"]),
                ).fetchall()
                for revision, row in enumerate(rows, start=1):
                    conn.execute(
                        """
                        UPDATE task_checkpoints
                        SET checkpoint_revision = ?
                        WHERE checkpoint_id = ?
                        """,
                        (revision, row["checkpoint_id"]),
                    )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_task_checkpoints_stream_revision
            ON task_checkpoints (tenant_id, task_id, checkpoint_revision)
            """,
        )

    @staticmethod
    def _checkpoint_write_payload(checkpoint: TaskCheckpoint) -> tuple[object, ...]:
        runtime_payload = (
            json.dumps(checkpoint.runtime.model_dump(mode="json"), sort_keys=True)
            if checkpoint.runtime is not None
            else None
        )
        return (
            checkpoint.task_id,
            checkpoint.tenant_id,
            checkpoint.resume_token,
            checkpoint.task_state.value,
            json.dumps(checkpoint.task_snapshot, sort_keys=True),
            checkpoint.progress_message,
            checkpoint.notify_channel,
            checkpoint.created_at_utc,
            checkpoint.schema_version,
            runtime_payload,
        )

    def save(
        self,
        checkpoint: TaskCheckpoint,
        *,
        expected_revision: int | None = None,
    ) -> TaskCheckpoint:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                """
                SELECT rowid, * FROM task_checkpoints
                WHERE checkpoint_id = ?
                """,
                (checkpoint.checkpoint_id,),
            ).fetchone()
            if existing is not None:
                existing_checkpoint = self._row_to_checkpoint(existing)
                if self._checkpoint_write_payload(existing_checkpoint) != self._checkpoint_write_payload(
                    checkpoint,
                ):
                    conn.rollback()
                    raise CheckpointIdConflictError(
                        checkpoint_id=checkpoint.checkpoint_id,
                        task_id=checkpoint.task_id,
                        tenant_id=checkpoint.tenant_id,
                    )
                conn.commit()
                return existing_checkpoint

            current_row = conn.execute(
                """
                SELECT checkpoint_revision FROM task_checkpoints
                WHERE tenant_id = ? AND task_id = ?
                ORDER BY checkpoint_revision DESC
                LIMIT 1
                """,
                (checkpoint.tenant_id, checkpoint.task_id),
            ).fetchone()
            current_revision = (
                int(current_row["checkpoint_revision"])
                if current_row is not None and current_row["checkpoint_revision"] is not None
                else None
            )
            if current_revision is None:
                if expected_revision is not None:
                    conn.rollback()
                    raise StaleCheckpointWriteError(
                        task_id=checkpoint.task_id,
                        tenant_id=checkpoint.tenant_id,
                        expected_revision=expected_revision,
                        actual_revision=None,
                    )
                next_revision = 1
            else:
                if expected_revision is None:
                    conn.rollback()
                    raise CheckpointRevisionRequiredError(
                        task_id=checkpoint.task_id,
                        tenant_id=checkpoint.tenant_id,
                        actual_revision=current_revision,
                    )
                if expected_revision != current_revision:
                    conn.rollback()
                    raise StaleCheckpointWriteError(
                        task_id=checkpoint.task_id,
                        tenant_id=checkpoint.tenant_id,
                        expected_revision=expected_revision,
                        actual_revision=current_revision,
                    )
                next_revision = current_revision + 1

            cursor = conn.execute(
                """
                INSERT INTO task_checkpoints (
                    checkpoint_id, task_id, tenant_id, resume_token, task_state,
                    task_snapshot_json, progress_message, notify_channel, created_at_utc,
                    runtime_checkpoint_json, checkpoint_revision
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint.checkpoint_id,
                    checkpoint.task_id,
                    checkpoint.tenant_id,
                    checkpoint.resume_token,
                    checkpoint.task_state.value,
                    json.dumps(checkpoint.task_snapshot),
                    checkpoint.progress_message,
                    checkpoint.notify_channel,
                    checkpoint.created_at_utc,
                    json.dumps(checkpoint.runtime.model_dump(mode="json")) if checkpoint.runtime is not None else None,
                    next_revision,
                ),
            )
            if cursor.lastrowid is None:
                conn.rollback()
                raise RuntimeError("checkpoint save did not yield durable store_sequence")
            store_sequence = int(cursor.lastrowid)
            conn.commit()
        return checkpoint.model_copy(
            update={"revision": next_revision, "store_sequence": store_sequence},
        )

    def get_latest(self, task_id: str, tenant_id: str) -> TaskCheckpoint | None:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT rowid, * FROM task_checkpoints
                WHERE task_id = ? AND tenant_id = ?
                ORDER BY checkpoint_revision DESC
                LIMIT 1
                """,
                (task_id, tenant_id),
            ).fetchone()
        return self._row_to_checkpoint(row) if row else None

    def get_by_token(
        self,
        task_id: str,
        tenant_id: str,
        resume_token: str,
    ) -> TaskCheckpoint | None:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT rowid, * FROM task_checkpoints
                WHERE task_id = ? AND tenant_id = ? AND resume_token = ?
                ORDER BY checkpoint_revision DESC
                LIMIT 1
                """,
                (task_id, tenant_id, resume_token),
            ).fetchone()
        return self._row_to_checkpoint(row) if row else None

    def list_for_task(self, task_id: str, tenant_id: str) -> list[TaskCheckpoint]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT rowid, * FROM task_checkpoints
                WHERE task_id = ? AND tenant_id = ?
                ORDER BY checkpoint_revision ASC, rowid ASC
                """,
                (task_id, tenant_id),
            ).fetchall()
        return [self._row_to_checkpoint(row) for row in rows]

    def list_paused(self, *, tenant_id: str | None = None) -> list[TaskCheckpoint]:
        paused_states = _PAUSED_TASK_STATES
        placeholders = ",".join("?" for _ in paused_states)
        # A host bound to a tenant does not even read rows of another one.
        tenant_clause = "" if tenant_id is None else " AND TRIM(tenant_id) = ?"
        tenant_params: tuple[str, ...] = () if tenant_id is None else (tenant_id.strip(),)
        query = f"""
            SELECT c.rowid, c.* FROM task_checkpoints c
            INNER JOIN (
                SELECT task_id, tenant_id, MAX(checkpoint_revision) AS max_revision
                FROM task_checkpoints
                WHERE task_state IN ({placeholders}){tenant_clause}
                GROUP BY task_id, tenant_id
            ) latest
            ON c.task_id = latest.task_id
            AND c.tenant_id = latest.tenant_id
            AND c.checkpoint_revision = latest.max_revision
            WHERE c.task_state IN ({placeholders})
        """
        params = paused_states + tenant_params + paused_states
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return read_paused_checkpoints(rows, self._row_to_checkpoint, logger)

    def schedule(self, entry: ScheduledResume) -> ScheduledResume:
        validated = validate_scheduled_resume_for_persistence(entry)
        with self._connection() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO scheduled_resumes (
                        schedule_id, task_id, tenant_id, resume_token, run_at_utc,
                        status, resume_metadata_json, created_at_utc, started_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        validated.schedule_id,
                        validated.task_id,
                        validated.tenant_id,
                        validated.resume_token,
                        validated.run_at_utc,
                        validated.status.value,
                        json.dumps(validated.resume_metadata),
                        validated.created_at_utc,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ScheduledResumeScheduleConflictError(
                    f"Duplicate schedule_id rejected: {validated.schedule_id!r}",
                ) from exc
        return validated

    def claim_due(
        self,
        *,
        before_utc_iso: str,
        owner_id: str,
        lease_seconds: int,
        limit: int = 100,
        tenant_id: str | None = None,
    ) -> list[ScheduledResumeClaim]:
        before_utc_iso = normalize_utc_iso(before_utc_iso, label="before_utc_iso")
        now = datetime.now(UTC)
        lease_expires_at = now + timedelta(seconds=lease_seconds)
        claims: list[ScheduledResumeClaim] = []
        # A host bound to a tenant neither claims nor expires rows of another one.
        tenant_clause = "" if tenant_id is None else " AND TRIM(tenant_id) = ?"
        tenant_params: tuple[str, ...] = () if tenant_id is None else (tenant_id.strip(),)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE scheduled_resumes
                SET status = ?
                WHERE status = ?
                  AND lease_expires_at_utc IS NOT NULL
                  AND lease_expires_at_utc < ?
                """
                + tenant_clause,
                (
                    ScheduledResumeStatus.UNCERTAIN.value,
                    ScheduledResumeStatus.RUNNING.value,
                    now.isoformat(),
                    *tenant_params,
                ),
            )
            rows = conn.execute(
                f"""
                SELECT * FROM scheduled_resumes
                WHERE status = ? AND run_at_utc <= ?{tenant_clause}
                ORDER BY run_at_utc ASC, schedule_id ASC
                LIMIT ?
                """,
                (ScheduledResumeStatus.PENDING.value, before_utc_iso, *tenant_params, limit),
            ).fetchall()
            for row in rows:
                schedule_id = row["schedule_id"]
                try:
                    self._row_to_scheduled_resume(row)
                except ScheduledResumeMetadataValidationError:
                    # A legacy or corrupt row must not poison the whole batch (F-D7-10): quarantine it.
                    logger.exception("scheduled resume %s is malformed; quarantined as uncertain", schedule_id)
                    conn.execute(
                        "UPDATE scheduled_resumes SET status = ? WHERE schedule_id = ? AND status = ?",
                        (
                            ScheduledResumeStatus.UNCERTAIN.value,
                            schedule_id,
                            ScheduledResumeStatus.PENDING.value,
                        ),
                    )
                    continue
                fence_row = conn.execute(
                    "SELECT fence FROM scheduled_resumes WHERE schedule_id = ?",
                    (schedule_id,),
                ).fetchone()
                current_fence = int(fence_row["fence"]) if fence_row else 0
                new_fence = current_fence + 1
                updated = conn.execute(
                    """
                    UPDATE scheduled_resumes
                    SET status = ?, owner_id = ?, lease_expires_at_utc = ?, fence = ?
                    WHERE schedule_id = ? AND status = ?
                    """,
                    (
                        ScheduledResumeStatus.RUNNING.value,
                        owner_id,
                        lease_expires_at.isoformat(),
                        new_fence,
                        schedule_id,
                        ScheduledResumeStatus.PENDING.value,
                    ),
                )
                if updated.rowcount != 1:
                    continue
                full_row = conn.execute(
                    "SELECT * FROM scheduled_resumes WHERE schedule_id = ?",
                    (schedule_id,),
                ).fetchone()
                entry = self._row_to_scheduled_resume(full_row)
                claims.append(
                    ScheduledResumeClaim(
                        schedule_id=schedule_id,
                        owner_id=owner_id,
                        lease_expires_at=lease_expires_at,
                        fence=new_fence,
                        entry=entry,
                    ),
                )
            conn.commit()
        return claims

    def complete_claim(self, claim: ScheduledResumeClaim) -> None:
        self._end_claim(claim, ScheduledResumeStatus.COMPLETED)

    def skip_claim(self, claim: ScheduledResumeClaim) -> None:
        """Fence-validated end of a claim that was deliberately not executed."""
        self._end_claim(claim, ScheduledResumeStatus.SKIPPED)

    def _end_claim(self, claim: ScheduledResumeClaim, status: ScheduledResumeStatus) -> None:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            updated = conn.execute(
                """
                UPDATE scheduled_resumes
                SET status = ?, owner_id = NULL, lease_expires_at_utc = NULL
                WHERE schedule_id = ?
                  AND status = ?
                  AND owner_id = ?
                  AND fence = ?
                """,
                (
                    status.value,
                    claim.schedule_id,
                    ScheduledResumeStatus.RUNNING.value,
                    claim.owner_id,
                    claim.fence,
                ),
            )
            if updated.rowcount != 1:
                conn.rollback()
                raise StaleClaimError(
                    f"Stale scheduled resume completion rejected for "
                    f"schedule_id={claim.schedule_id} fence={claim.fence}.",
                )
            conn.commit()

    def release_claim(self, claim: ScheduledResumeClaim) -> None:
        """Fence-validated hand-back of a claim to PENDING (nothing was executed)."""
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            updated = conn.execute(
                """
                UPDATE scheduled_resumes
                SET status = ?, owner_id = NULL, lease_expires_at_utc = NULL
                WHERE schedule_id = ?
                  AND status = ?
                  AND owner_id = ?
                  AND fence = ?
                """,
                (
                    ScheduledResumeStatus.PENDING.value,
                    claim.schedule_id,
                    ScheduledResumeStatus.RUNNING.value,
                    claim.owner_id,
                    claim.fence,
                ),
            )
            if updated.rowcount != 1:
                conn.rollback()
                raise StaleClaimError(
                    f"Stale scheduled resume release rejected for schedule_id={claim.schedule_id} fence={claim.fence}.",
                )
            conn.commit()

    def list_due(
        self,
        *,
        before_utc_iso: str,
        limit: int = 100,
        tenant_id: str | None = None,
    ) -> list[ScheduledResume]:
        before_utc_iso = normalize_utc_iso(before_utc_iso, label="before_utc_iso")
        clause = "" if tenant_id is None else " AND TRIM(tenant_id) = ?"
        params: tuple[object, ...] = (ScheduledResumeStatus.PENDING.value, before_utc_iso)
        if tenant_id is not None:
            params += (tenant_id.strip(),)
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM scheduled_resumes
                WHERE status = ? AND run_at_utc <= ?{clause}
                ORDER BY run_at_utc ASC, schedule_id ASC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
        return [self._row_to_scheduled_resume(row) for row in rows]

    def list_uncertain(self, limit: int, *, tenant_id: str | None = None) -> list[ScheduledResume]:
        """UNCERTAIN rows, oldest first (``UncertainScheduleSource``); ``tenant_id`` narrows to one tenant."""
        if limit < 1:
            return []
        clause = "" if tenant_id is None else " AND TRIM(tenant_id) = ?"
        base: tuple[object, ...] = (ScheduledResumeStatus.UNCERTAIN.value,)
        if tenant_id is not None:
            base += (tenant_id.strip(),)

        def fetch_page(offset: int, size: int) -> list[sqlite3.Row]:
            with self._connection() as conn:
                return conn.execute(
                    f"SELECT * FROM scheduled_resumes WHERE status = ?{clause} "
                    "ORDER BY run_at_utc ASC, schedule_id ASC LIMIT ? OFFSET ?",
                    (*base, size, offset),
                ).fetchall()

        return collect_uncertain_entries(fetch_page, self._row_to_scheduled_resume, limit)

    def mark_execution_started(self, claim: ScheduledResumeClaim) -> None:
        """Durable "execution started" marker (``StartedMarkerSource``), a second fenced conditional write.

        Written by the scheduler before the one-shot ledger claim and the host hand-off. Applies only while the
        row is RUNNING for this owner at this fence and no marker exists for this fence; else
        ``StaleClaimError`` and the scheduler does not execute. ``started_count`` is incremented in SQL, so a
        legacy row (NULL count) stays unknown (NULL) while its ``started_fence`` is still recorded.
        """
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            updated = conn.execute(
                """
                UPDATE scheduled_resumes
                SET started_fence = ?, started_count = started_count + 1
                WHERE schedule_id = ?
                  AND status = ?
                  AND owner_id = ?
                  AND fence = ?
                  AND (started_fence IS NULL OR started_fence < ?)
                """,
                (
                    claim.fence,
                    claim.schedule_id,
                    ScheduledResumeStatus.RUNNING.value,
                    claim.owner_id,
                    claim.fence,
                    claim.fence,
                ),
            )
            if updated.rowcount != 1:
                conn.rollback()
                raise StaleClaimError(
                    f"Stale execution-started marker rejected for schedule_id={claim.schedule_id} fence={claim.fence}.",
                )
            conn.commit()

    def read_started_marker(self, schedule_id: str) -> StartedMarker | None:
        """Started marker of a schedule row; ``None`` is unknown (no row, or a legacy row with a NULL count).

        A failing read raises.
        """
        with self._connection() as conn:
            row = conn.execute(
                "SELECT started_fence, started_count FROM scheduled_resumes WHERE schedule_id = ?",
                (schedule_id,),
            ).fetchone()
        return started_marker_from_row(row)

    def resolve_uncertain(
        self,
        schedule_id: str,
        *,
        expected_fence: int,
        outcome: UncertainOutcome,
        tenant_id: str | None = None,
    ) -> bool:
        """Fenced transition out of UNCERTAIN; False (nothing changed) when the race was lost."""
        target = uncertain_target_status(outcome)
        clause = "" if tenant_id is None else " AND TRIM(tenant_id) = ?"
        params: tuple[object, ...] = (
            target.value,
            schedule_id,
            ScheduledResumeStatus.UNCERTAIN.value,
            expected_fence,
        )
        if tenant_id is not None:
            params += (tenant_id.strip(),)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            updated = conn.execute(
                "UPDATE scheduled_resumes SET status = ?, owner_id = NULL, lease_expires_at_utc = NULL "
                f"WHERE schedule_id = ? AND status = ? AND fence = ?{clause}",
                params,
            )
            applied = updated.rowcount == 1
            if applied:
                conn.commit()
            else:
                conn.rollback()
        return applied

    def cancel(self, schedule_id: str, *, tenant_id: str | None = None) -> None:
        clause = "" if tenant_id is None else " AND TRIM(tenant_id) = ?"
        params: tuple[object, ...] = (schedule_id,)
        if tenant_id is not None:
            params += (tenant_id.strip(),)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                f"SELECT status FROM scheduled_resumes WHERE schedule_id = ?{clause}",
                params,
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ScheduledResumeCancellationError(
                    f"Scheduled resume not found: schedule_id={schedule_id}",
                )
            status = ScheduledResumeStatus(row["status"])
            if status == ScheduledResumeStatus.PENDING:
                conn.execute(
                    """
                    UPDATE scheduled_resumes
                    SET status = ?
                    WHERE schedule_id = ? AND status = ?
                    """,
                    (ScheduledResumeStatus.CANCELLED.value, schedule_id, status.value),
                )
                conn.commit()
                return
            conn.rollback()
            raise ScheduledResumeCancellationError(
                f"Cannot cancel schedule_id={schedule_id} with status={status.value}",
            )

    def has_action(self, ledger_key: str) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT status FROM scheduler_ledger WHERE ledger_key = ? LIMIT 1",
                (ledger_key,),
            ).fetchone()
        if row is None:
            return False
        return row["status"] == _SCHEDULER_LEDGER_COMPLETED

    def claim_action(
        self,
        ledger_key: str,
        owner_id: str,
        lease_seconds: int,
        *,
        action: str,
    ) -> SchedulerActionClaim | None:
        now = datetime.now(UTC)
        lease_expires_at = now + timedelta(seconds=lease_seconds)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE scheduler_ledger
                SET status = ?
                WHERE status = ?
                  AND lease_expires_at_utc IS NOT NULL
                  AND lease_expires_at_utc < ?
                  AND ledger_key = ?
                """,
                (
                    _SCHEDULER_LEDGER_UNCERTAIN,
                    _SCHEDULER_LEDGER_STARTED,
                    now.isoformat(),
                    ledger_key,
                ),
            )
            row = conn.execute(
                "SELECT status, fence FROM scheduler_ledger WHERE ledger_key = ?",
                (ledger_key,),
            ).fetchone()
            if row is None:
                fence = 1
                conn.execute(
                    """
                    INSERT INTO scheduler_ledger (
                        ledger_key, action, executed_at_utc, status,
                        owner_id, lease_expires_at_utc, fence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ledger_key,
                        action,
                        now.isoformat(),
                        _SCHEDULER_LEDGER_STARTED,
                        owner_id,
                        lease_expires_at.isoformat(),
                        fence,
                    ),
                )
                conn.commit()
                return SchedulerActionClaim(
                    ledger_key=ledger_key,
                    action=action,
                    owner_id=owner_id,
                    lease_expires_at=lease_expires_at,
                    fence=fence,
                )

            status = row["status"]
            if status == _SCHEDULER_LEDGER_COMPLETED:
                conn.rollback()
                return None
            if status == _SCHEDULER_LEDGER_UNCERTAIN:
                conn.commit()
                return None
            if status == _SCHEDULER_LEDGER_STARTED:
                lease_row = conn.execute(
                    "SELECT lease_expires_at_utc FROM scheduler_ledger WHERE ledger_key = ?",
                    (ledger_key,),
                ).fetchone()
                lease_raw = lease_row["lease_expires_at_utc"]
                if lease_raw is not None:
                    lease_dt = datetime.fromisoformat(lease_raw)
                    if lease_dt.tzinfo is None:
                        lease_dt = lease_dt.replace(tzinfo=UTC)
                    if lease_dt > now:
                        conn.rollback()
                        return None
                conn.execute(
                    """
                    UPDATE scheduler_ledger
                    SET status = ?
                    WHERE ledger_key = ? AND status = ?
                    """,
                    (_SCHEDULER_LEDGER_UNCERTAIN, ledger_key, _SCHEDULER_LEDGER_STARTED),
                )
                conn.commit()
                return None

            conn.rollback()
            return None

    def complete_action(self, claim: SchedulerActionClaim) -> None:
        now = datetime.now(UTC)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            updated = conn.execute(
                """
                UPDATE scheduler_ledger
                SET status = ?, executed_at_utc = ?,
                    owner_id = NULL, lease_expires_at_utc = NULL
                WHERE ledger_key = ?
                  AND status = ?
                  AND owner_id = ?
                  AND fence = ?
                """,
                (
                    _SCHEDULER_LEDGER_COMPLETED,
                    now.isoformat(),
                    claim.ledger_key,
                    _SCHEDULER_LEDGER_STARTED,
                    claim.owner_id,
                    claim.fence,
                ),
            )
            if updated.rowcount != 1:
                conn.rollback()
                raise StaleClaimError(
                    f"Stale scheduler action completion rejected for "
                    f"ledger_key={claim.ledger_key} fence={claim.fence}.",
                )
            conn.commit()

    @staticmethod
    def _row_to_scheduled_resume(row: sqlite3.Row) -> ScheduledResume:
        keys = row.keys()
        owner_id = row["owner_id"] if "owner_id" in keys else None
        lease_expires_at_utc = row["lease_expires_at_utc"] if "lease_expires_at_utc" in keys else None
        fence = int(row["fence"]) if "fence" in keys else 0
        try:
            metadata = json.loads(row["resume_metadata_json"])
        except json.JSONDecodeError as exc:
            raise ScheduledResumeMetadataValidationError(
                f"Invalid resume_metadata_json for schedule_id={row['schedule_id']!r}",
            ) from exc
        try:
            return ScheduledResume(
                schedule_id=row["schedule_id"],
                task_id=row["task_id"],
                tenant_id=row["tenant_id"],
                resume_token=row["resume_token"],
                run_at_utc=row["run_at_utc"],
                status=ScheduledResumeStatus(row["status"]),
                resume_metadata=metadata,
                created_at_utc=row["created_at_utc"],
                owner_id=owner_id,
                lease_expires_at_utc=lease_expires_at_utc,
                fence=fence,
            )
        except (ValueError, ScheduledResumeMetadataValidationError) as exc:
            raise ScheduledResumeMetadataValidationError(
                f"Durable scheduled resume row rejected for schedule_id={row['schedule_id']!r}: {exc}",
            ) from exc

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> TaskCheckpoint:
        runtime_raw = row["runtime_checkpoint_json"] if "runtime_checkpoint_json" in row.keys() else None
        runtime = None
        if runtime_raw:
            runtime = RuntimeCheckpoint.model_validate(json.loads(runtime_raw))
        return TaskCheckpoint(
            checkpoint_id=row["checkpoint_id"],
            task_id=row["task_id"],
            tenant_id=row["tenant_id"],
            resume_token=row["resume_token"],
            task_state=TaskState(row["task_state"]),
            task_snapshot=json.loads(row["task_snapshot_json"]),
            progress_message=row["progress_message"],
            notify_channel=row["notify_channel"],
            created_at_utc=row["created_at_utc"],
            revision=(
                int(row["checkpoint_revision"])
                if "checkpoint_revision" in row.keys() and row["checkpoint_revision"] is not None
                else None
            ),
            store_sequence=int(row["rowid"]),
            runtime=runtime,
        )

    @staticmethod
    def _row_to_terminal_record(row: sqlite3.Row) -> ExecutionTerminalRecord:
        run_id = row["run_id"]
        return ExecutionTerminalRecord(
            tenant_id=row["tenant_id"],
            task_id=row["task_id"],
            run_id=run_id,
            outcome=ExecutionTerminalOutcome(row["outcome"]),
            reason=row["reason"],
            recorded_at_utc=row["recorded_at_utc"],
        )
