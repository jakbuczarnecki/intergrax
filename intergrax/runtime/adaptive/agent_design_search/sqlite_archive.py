# © Artur Czarnecki. All rights reserved.

"""SQLite-backed ADAS candidate archive (AHI-ADAS-10)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from intergrax.runtime.adaptive.agent_design_search.archive import (
    REMOVED_CANDIDATE_MESSAGE,
    AdasArchiveRemovalReport,
    AdasRetentionPolicy,
    AgentCandidateDeploymentState,
    AgentDesignArchiveError,
    AgentDesignArchiveScopeError,
    freeze_candidate_record,
    freeze_evidence_bundle,
    plan_archive_removal,
    replayed_deployment_state,
    require_archive_read_scope,
    require_secret_free,
    validate_evidence_bundle_against_archive,
    validate_new_selection,
    validate_parent_link,
    validate_transition,
    with_removal_history,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    ADAS_CONTRACT_SCHEMA_VERSION,
    AgentCandidateEvidenceBundle,
    AgentCandidateRecord,
    AgentCandidateStatus,
    compute_evidence_bundle_digest,
    verify_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAction,
    AdasDataAuthorization,
    require_data_authorization,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS adas_candidate_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL,
    objective_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    parent_candidate_id TEXT,
    sequence INTEGER NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (candidate_id, sequence)
);

CREATE INDEX IF NOT EXISTS idx_adas_snapshots_scope
    ON adas_candidate_snapshots (tenant_id, workspace_id, objective_id, candidate_id);

CREATE TABLE IF NOT EXISTS adas_evidence_bundles (
    bundle_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS adas_legal_holds (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, candidate_id)
);

CREATE TABLE IF NOT EXISTS adas_removed_candidates (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, candidate_id)
);

CREATE TABLE IF NOT EXISTS adas_removed_candidate_runs (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, candidate_id, search_run_id)
);

CREATE TABLE IF NOT EXISTS adas_deployment_states (
    entry INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    operation_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    UNIQUE (tenant_id, workspace_id, candidate_id, operation_id)
);
"""


SCHEMA_ADAS_DEPLOYMENT_STATE_V1 = "adas_deployment_state.v1"


def _require_contract_version(version: str, what: str) -> None:
    if version != ADAS_CONTRACT_SCHEMA_VERSION:
        raise AgentDesignArchiveError(
            f"unsupported {what} schema version {version!r}; expected {ADAS_CONTRACT_SCHEMA_VERSION!r}"
        )


def _record_from_json(payload: str) -> AgentCandidateRecord:
    """A stored record; the version it carries is ``envelope.schema_version`` and an unknown one is refused."""
    record = AgentCandidateRecord.model_validate_json(payload)
    _require_contract_version(record.envelope.schema_version, "candidate record")
    return record


def _bundle_from_json(payload: str) -> AgentCandidateEvidenceBundle:
    """A stored bundle; an unknown ``schema_version`` (its own or its record's) is refused."""
    bundle = AgentCandidateEvidenceBundle.model_validate_json(payload)
    _require_contract_version(bundle.schema_version, "evidence bundle")
    _require_contract_version(bundle.candidate_record.envelope.schema_version, "candidate record")
    return bundle


def _encode_state(state: AgentCandidateDeploymentState) -> str:
    return json.dumps({"schema_version": SCHEMA_ADAS_DEPLOYMENT_STATE_V1, **json.loads(state.model_dump_json())})


def _decode_state(payload: str) -> AgentCandidateDeploymentState:
    """A row without the ``schema_version`` key was written before versioning and is read as it is."""
    data = json.loads(payload)
    if isinstance(data, dict) and "schema_version" in data:
        version = data.pop("schema_version")
        if version != SCHEMA_ADAS_DEPLOYMENT_STATE_V1:
            raise AgentDesignArchiveError(
                f"unsupported deployment state schema version {version!r}; expected {SCHEMA_ADAS_DEPLOYMENT_STATE_V1!r}"
            )
        payload = json.dumps(data)
    return AgentCandidateDeploymentState.model_validate_json(payload)


def _removal_entry(candidate_id: str, payload: str) -> dict[str, Any]:
    """A deployment entry for removal planning; an unreadable one keeps only its candidate."""
    try:
        return _decode_state(payload).model_dump(mode="json")
    except (AgentDesignArchiveError, ValueError):
        return {"candidate_id": candidate_id}


def _rollback_if_active(conn: sqlite3.Connection) -> None:
    if conn.in_transaction:
        conn.execute("ROLLBACK")


def _assert_record_write_scope(record: AgentCandidateRecord, *, tenant_id: str, workspace_id: str) -> None:
    if record.tenant_id != tenant_id or record.workspace_id != workspace_id:
        raise AgentDesignArchiveScopeError("record scope mismatch")
    if record.envelope.tenant_id != tenant_id or record.envelope.workspace_id != workspace_id:
        raise AgentDesignArchiveScopeError("record scope mismatch")


class SQLiteAgentDesignArchive:
    """Durable append-only archive using stdlib sqlite3."""

    @property
    def is_durable(self) -> bool:
        return str(self._db_path) != ":memory:"

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            self._connection = sqlite3.connect(self._db_path, isolation_level=None)
            self._connection.row_factory = sqlite3.Row
            self._connection.executescript(_SCHEMA)
        return self._connection

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> SQLiteAgentDesignArchive:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _load_scoped_candidate_history(
        self,
        conn: sqlite3.Connection,
        *,
        candidate_id: str,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateRecord]:
        rows = conn.execute(
            """
            SELECT payload_json FROM adas_candidate_snapshots
            WHERE candidate_id = ? AND tenant_id = ? AND workspace_id = ?
            ORDER BY sequence, created_at, snapshot_id
            """,
            (candidate_id, tenant_id, workspace_id),
        ).fetchall()
        return [_record_from_json(row["payload_json"]) for row in rows]

    def _lineage_history_map_for_parent_validation(
        self,
        conn: sqlite3.Connection,
        record: AgentCandidateRecord,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> dict[str, list[AgentCandidateRecord]]:
        histories: dict[str, list[AgentCandidateRecord]] = {}
        current: str | None = record.parent_candidate_id
        while current is not None:
            if current not in histories:
                histories[current] = self._load_scoped_candidate_history(
                    conn,
                    candidate_id=current,
                    tenant_id=tenant_id,
                    workspace_id=workspace_id,
                )
            parent_hist = histories.get(current)
            if not parent_hist:
                break
            current = parent_hist[-1].parent_candidate_id
        return histories

    def _fetch_scoped_snapshot(
        self,
        conn: sqlite3.Connection,
        *,
        snapshot_id: str,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord | None:
        row = conn.execute(
            """
            SELECT payload_json FROM adas_candidate_snapshots
            WHERE snapshot_id = ? AND tenant_id = ? AND workspace_id = ?
            """,
            (snapshot_id, tenant_id, workspace_id),
        ).fetchone()
        if row is None:
            return None
        return _record_from_json(row["payload_json"])

    def _fetch_prior_snapshot(
        self,
        conn: sqlite3.Connection,
        *,
        candidate_id: str,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord | None:
        row = conn.execute(
            """
            SELECT payload_json FROM adas_candidate_snapshots
            WHERE candidate_id = ? AND tenant_id = ? AND workspace_id = ?
            ORDER BY sequence DESC, created_at DESC, snapshot_id DESC
            LIMIT 1
            """,
            (candidate_id, tenant_id, workspace_id),
        ).fetchone()
        if row is None:
            return None
        return _record_from_json(row["payload_json"])

    def place_legal_hold(
        self, candidate_id: str, *, authorization: AdasDataAuthorization, tenant_id: str, workspace_id: str
    ) -> bool:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        require_data_authorization(
            authorization,
            AdasDataAction.PLACE_LEGAL_HOLD,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            candidate_id=candidate_id,
        )
        conn = self._connect()
        conn.execute("BEGIN IMMEDIATE")
        try:
            known = self._fetch_prior_snapshot(
                conn, candidate_id=candidate_id, tenant_id=tenant_id, workspace_id=workspace_id
            )
            if known is None:
                return False
            conn.execute(
                "INSERT OR IGNORE INTO adas_legal_holds VALUES (?, ?, ?)", (tenant_id, workspace_id, candidate_id)
            )
            conn.execute("COMMIT")
            return True
        finally:
            _rollback_if_active(conn)

    def release_legal_hold(
        self, candidate_id: str, *, authorization: AdasDataAuthorization, tenant_id: str, workspace_id: str
    ) -> bool:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        require_data_authorization(
            authorization,
            AdasDataAction.RELEASE_LEGAL_HOLD,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            candidate_id=candidate_id,
        )
        released = self._connect().execute(
            "DELETE FROM adas_legal_holds WHERE tenant_id = ? AND workspace_id = ? AND candidate_id = ?",
            (tenant_id, workspace_id, candidate_id),
        )
        return released.rowcount > 0

    def compact(
        self,
        *,
        authorization: AdasDataAuthorization,
        tenant_id: str,
        workspace_id: str,
        policy: AdasRetentionPolicy,
        now: datetime,
        protected_search_run_ids: frozenset[str] = frozenset(),
        unfinished_promotion_candidate_ids: frozenset[str] = frozenset(),
    ) -> AdasArchiveRemovalReport:
        require_data_authorization(
            authorization,
            AdasDataAction.COMPACT,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )
        return self._remove(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            policy=policy,
            now=now,
            protected=protected_search_run_ids,
            unfinished=unfinished_promotion_candidate_ids,
        )

    def purge_scope(
        self,
        *,
        authorization: AdasDataAuthorization,
        tenant_id: str,
        workspace_id: str,
        protected_search_run_ids: frozenset[str] = frozenset(),
        unfinished_promotion_candidate_ids: frozenset[str] = frozenset(),
    ) -> AdasArchiveRemovalReport:
        require_data_authorization(
            authorization,
            AdasDataAction.PURGE,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )
        return self._remove(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            policy=None,
            now=None,
            protected=protected_search_run_ids,
            unfinished=unfinished_promotion_candidate_ids,
        )

    def _remove(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        policy: AdasRetentionPolicy | None,
        now: datetime | None,
        protected: frozenset[str],
        unfinished: frozenset[str],
    ) -> AdasArchiveRemovalReport:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        scope = (tenant_id, workspace_id)
        where = " WHERE tenant_id = ? AND workspace_id = ?"
        conn = self._connect()
        conn.execute("PRAGMA secure_delete = ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            bundles = [
                (row["bundle_id"], json.loads(row["payload_json"]))
                for row in conn.execute("SELECT bundle_id, payload_json FROM adas_evidence_bundles" + where, scope)
            ]
            report = plan_archive_removal(
                records=[
                    json.loads(row["payload_json"])
                    for row in conn.execute("SELECT payload_json FROM adas_candidate_snapshots" + where, scope)
                ],
                bundles=[payload for _, payload in bundles],
                deployments=[
                    _removal_entry(row["candidate_id"], row["payload_json"])
                    for row in conn.execute(
                        "SELECT candidate_id, payload_json FROM adas_deployment_states" + where + " ORDER BY entry",
                        scope,
                    )
                ],
                held=[
                    row["candidate_id"]
                    for row in conn.execute("SELECT candidate_id FROM adas_legal_holds" + where, scope)
                ],
                policy=policy,
                now=now,
                protected_search_run_ids=protected,
                unfinished_promotion_candidate_ids=unfinished,
            )
            removed = set(report.removed_ids)
            conn.executemany(
                "INSERT OR IGNORE INTO adas_removed_candidate_runs VALUES (?, ?, ?, ?)",
                [(*scope, item, run) for item, run in report.removed_candidate_runs],
            )
            for candidate_id in report.removed_ids:
                key = (*scope, candidate_id)
                conn.execute("DELETE FROM adas_candidate_snapshots" + where + " AND candidate_id = ?", key)
                conn.execute("DELETE FROM adas_deployment_states" + where + " AND candidate_id = ?", key)
                conn.execute("INSERT OR IGNORE INTO adas_removed_candidates VALUES (?, ?, ?)", key)
            for bundle_id, payload in bundles:
                if payload["candidate_id"] in removed:
                    conn.execute(
                        "DELETE FROM adas_evidence_bundles" + where + " AND bundle_id = ?", (*scope, bundle_id)
                    )
            report = with_removal_history(
                report,
                removed_ids=[
                    row["candidate_id"]
                    for row in conn.execute("SELECT candidate_id FROM adas_removed_candidates" + where, scope)
                ],
                removed_runs=[
                    (row["candidate_id"], row["search_run_id"])
                    for row in conn.execute(
                        "SELECT candidate_id, search_run_id FROM adas_removed_candidate_runs" + where, scope
                    )
                ],
                protected_search_run_ids=protected,
            )
            conn.execute("COMMIT")
        finally:
            _rollback_if_active(conn)
        return report

    def append_candidate_snapshot(
        self,
        record: AgentCandidateRecord,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        _assert_record_write_scope(record, tenant_id=tenant_id, workspace_id=workspace_id)
        require_secret_free(record, "candidate snapshot")
        frozen = freeze_candidate_record(record)
        _require_contract_version(frozen.envelope.schema_version, "candidate record")
        conn = self._connect()
        conn.execute("BEGIN IMMEDIATE")
        committed = False
        try:
            scope_row = conn.execute(
                """
                SELECT tenant_id, workspace_id FROM adas_candidate_snapshots
                WHERE candidate_id = ?
                ORDER BY sequence ASC, created_at ASC, snapshot_id ASC
                LIMIT 1
                """,
                (frozen.candidate_id,),
            ).fetchone()
            if scope_row is not None and (
                scope_row["tenant_id"] != tenant_id or scope_row["workspace_id"] != workspace_id
            ):
                raise AgentDesignArchiveScopeError("candidate identity scope mismatch")
            if conn.execute(
                "SELECT 1 FROM adas_removed_candidates WHERE tenant_id = ? AND workspace_id = ? AND candidate_id = ?",
                (tenant_id, workspace_id, frozen.candidate_id),
            ).fetchone():
                raise AgentDesignArchiveError(REMOVED_CANDIDATE_MESSAGE)

            existing_row = conn.execute(
                "SELECT payload_json FROM adas_candidate_snapshots WHERE snapshot_id = ?",
                (frozen.snapshot_id,),
            ).fetchone()
            if existing_row is not None:
                scope_row_existing = conn.execute(
                    """
                    SELECT tenant_id, workspace_id FROM adas_candidate_snapshots
                    WHERE snapshot_id = ?
                    """,
                    (frozen.snapshot_id,),
                ).fetchone()
                if scope_row_existing is not None and (
                    scope_row_existing["tenant_id"] != tenant_id or scope_row_existing["workspace_id"] != workspace_id
                ):
                    _rollback_if_active(conn)
                    raise AgentDesignArchiveScopeError("candidate identity scope mismatch")
                existing = _record_from_json(existing_row["payload_json"])
                if existing.model_dump(mode="json") == frozen.model_dump(mode="json"):
                    _rollback_if_active(conn)
                    return existing
                _rollback_if_active(conn)
                raise AgentDesignArchiveError("conflicting snapshot identity")

            prior = self._fetch_prior_snapshot(
                conn,
                candidate_id=frozen.candidate_id,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
            )
            lineage = self._lineage_history_map_for_parent_validation(
                conn,
                frozen,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
            )
            validate_parent_link(lineage, frozen)
            validate_transition(prior, frozen)
            conn.execute(
                """
                INSERT INTO adas_candidate_snapshots (
                    snapshot_id, candidate_id, objective_id, tenant_id, workspace_id,
                    parent_candidate_id, sequence, status, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frozen.snapshot_id,
                    frozen.candidate_id,
                    frozen.objective_id,
                    frozen.tenant_id,
                    frozen.workspace_id,
                    frozen.parent_candidate_id,
                    frozen.sequence,
                    frozen.status.value,
                    frozen.model_dump_json(),
                    frozen.created_at.isoformat(),
                ),
            )
            conn.execute("COMMIT")
            committed = True
        except sqlite3.IntegrityError as exc:
            _rollback_if_active(conn)
            existing_row = conn.execute(
                "SELECT payload_json FROM adas_candidate_snapshots WHERE snapshot_id = ?",
                (frozen.snapshot_id,),
            ).fetchone()
            if existing_row is not None:
                scope_row_existing = conn.execute(
                    """
                    SELECT tenant_id, workspace_id FROM adas_candidate_snapshots
                    WHERE snapshot_id = ?
                    """,
                    (frozen.snapshot_id,),
                ).fetchone()
                if scope_row_existing is not None and (
                    scope_row_existing["tenant_id"] != tenant_id or scope_row_existing["workspace_id"] != workspace_id
                ):
                    _rollback_if_active(conn)
                    raise AgentDesignArchiveScopeError("candidate identity scope mismatch")
                existing = _record_from_json(existing_row["payload_json"])
                if existing.model_dump(mode="json") == frozen.model_dump(mode="json"):
                    return existing
            raise AgentDesignArchiveError("conflicting snapshot identity") from exc
        except Exception:
            if not committed:
                _rollback_if_active(conn)
            raise
        return frozen

    def append_deployment_state(self, state: AgentCandidateDeploymentState) -> AgentCandidateDeploymentState:
        require_secret_free(state, "deployment state")
        scope = {"tenant_id": state.tenant_id, "workspace_id": state.workspace_id}
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            # Read inside the write transaction: a concurrent purge cannot leave an orphan state.
            latest = self.get_latest_candidate_snapshot(state.candidate_id, **scope)
            history = self.get_deployment_history(state.candidate_id, **scope)
            replayed = replayed_deployment_state(history, state, latest)
            if replayed is None:
                conn.execute(
                    "INSERT INTO adas_deployment_states "
                    "(tenant_id, workspace_id, candidate_id, operation_id, payload_json) VALUES (?, ?, ?, ?, ?)",
                    (*scope.values(), state.candidate_id, state.operation_id, _encode_state(state)),
                )
            conn.execute("COMMIT")
        finally:
            _rollback_if_active(conn)
        return state if replayed is None else replayed

    def get_deployment_history(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateDeploymentState]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        rows = self._connect().execute(
            "SELECT payload_json FROM adas_deployment_states "
            "WHERE tenant_id = ? AND workspace_id = ? AND candidate_id = ? ORDER BY entry",
            (tenant_id, workspace_id, candidate_id),
        )
        return [_decode_state(row[0]) for row in rows.fetchall()]

    def get_latest_candidate_snapshot(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord | None:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        conn = self._connect()
        return self._fetch_prior_snapshot(
            conn,
            candidate_id=candidate_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )

    def get_candidate_history(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateRecord]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        conn = self._connect()
        rows = conn.execute(
            """
            SELECT payload_json FROM adas_candidate_snapshots
            WHERE candidate_id = ? AND tenant_id = ? AND workspace_id = ?
            ORDER BY sequence, created_at, snapshot_id
            """,
            (candidate_id, tenant_id, workspace_id),
        ).fetchall()
        if not rows:
            return []
        return [_record_from_json(row["payload_json"]) for row in rows]

    def list_candidates_for_objective(
        self,
        objective_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
        status: AgentCandidateStatus | None = None,
    ) -> list[AgentCandidateRecord]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        conn = self._connect()
        rows = conn.execute(
            """
            SELECT payload_json FROM adas_candidate_snapshots
            WHERE objective_id = ? AND tenant_id = ? AND workspace_id = ?
            ORDER BY candidate_id, sequence, created_at, snapshot_id
            """,
            (objective_id, tenant_id, workspace_id),
        ).fetchall()
        latest: dict[str, AgentCandidateRecord] = {}
        for row in rows:
            record = _record_from_json(row["payload_json"])
            prior = latest.get(record.candidate_id)
            if prior is None or record.sequence > prior.sequence:
                latest[record.candidate_id] = record
        values = sorted(latest.values(), key=lambda item: (item.created_at, item.candidate_id, item.sequence))
        if status is None:
            return values
        return [item for item in values if item.status is status]

    def get_child_candidates(
        self,
        parent_candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> list[AgentCandidateRecord]:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        parent = self.get_latest_candidate_snapshot(parent_candidate_id, tenant_id=tenant_id, workspace_id=workspace_id)
        if parent is None:
            return []
        conn = self._connect()
        rows = conn.execute(
            """
            SELECT payload_json FROM (
                SELECT candidate_id, MAX(sequence) AS max_seq
                FROM adas_candidate_snapshots
                WHERE tenant_id = ? AND workspace_id = ? AND parent_candidate_id = ?
                GROUP BY candidate_id
            ) latest
            JOIN adas_candidate_snapshots s
              ON s.candidate_id = latest.candidate_id AND s.sequence = latest.max_seq
            """,
            (tenant_id, workspace_id, parent_candidate_id),
        ).fetchall()
        return sorted(
            [_record_from_json(row["payload_json"]) for row in rows],
            key=lambda item: item.candidate_id,
        )

    def get_parent_candidate(
        self,
        candidate_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord | None:
        latest = self.get_latest_candidate_snapshot(candidate_id, tenant_id=tenant_id, workspace_id=workspace_id)
        if latest is None or latest.parent_candidate_id is None:
            return None
        return self.get_latest_candidate_snapshot(
            latest.parent_candidate_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )

    def append_sealed_evidence_bundle(
        self,
        bundle: AgentCandidateEvidenceBundle,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        if bundle.tenant_id != tenant_id or bundle.workspace_id != workspace_id:
            raise AgentDesignArchiveScopeError("bundle scope mismatch")
        if not bundle.sealed:
            raise AgentDesignArchiveError("bundle must be sealed before append")
        require_secret_free(bundle, "evidence bundle")
        conn = self._connect()
        conn.execute("BEGIN IMMEDIATE")
        committed = False
        try:
            archived = self._fetch_scoped_snapshot(
                conn,
                snapshot_id=bundle.candidate_record.snapshot_id,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
            )
            validate_evidence_bundle_against_archive(bundle, archived)
            digest = bundle.bundle_digest or compute_evidence_bundle_digest(bundle)
            payload = bundle.model_dump(mode="python")
            payload["bundle_digest"] = digest
            frozen = freeze_evidence_bundle(AgentCandidateEvidenceBundle.model_validate(payload))
            verify_evidence_bundle_digest(frozen)
            _require_contract_version(frozen.schema_version, "evidence bundle")
            existing_scope = conn.execute(
                """
                SELECT tenant_id, workspace_id
                FROM adas_evidence_bundles
                WHERE bundle_id = ?
                """,
                (frozen.bundle_id,),
            ).fetchone()
            if existing_scope is not None and (
                existing_scope["tenant_id"] != tenant_id or existing_scope["workspace_id"] != workspace_id
            ):
                _rollback_if_active(conn)
                raise AgentDesignArchiveScopeError("bundle identity scope mismatch")
            existing_row = conn.execute(
                """
                SELECT payload_json
                FROM adas_evidence_bundles
                WHERE bundle_id = ?
                  AND tenant_id = ?
                  AND workspace_id = ?
                """,
                (frozen.bundle_id, tenant_id, workspace_id),
            ).fetchone()
            if existing_row is not None:
                existing = _bundle_from_json(existing_row["payload_json"])
                if existing.model_dump(mode="json") == frozen.model_dump(mode="json"):
                    _rollback_if_active(conn)
                    return existing
                _rollback_if_active(conn)
                raise AgentDesignArchiveError("conflicting evidence bundle identity")
            validate_new_selection(
                frozen,
                self._fetch_prior_snapshot(
                    conn,
                    candidate_id=frozen.candidate_id,
                    tenant_id=tenant_id,
                    workspace_id=workspace_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO adas_evidence_bundles (bundle_id, tenant_id, workspace_id, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    frozen.bundle_id,
                    frozen.tenant_id,
                    frozen.workspace_id,
                    frozen.model_dump_json(),
                    frozen.created_at.isoformat(),
                ),
            )
            conn.execute("COMMIT")
            committed = True
        except sqlite3.IntegrityError as exc:
            _rollback_if_active(conn)
            raise AgentDesignArchiveError("conflicting evidence bundle identity") from exc
        except Exception:
            if not committed:
                _rollback_if_active(conn)
            raise
        return frozen

    def get_sealed_evidence_bundle(
        self,
        bundle_id: str,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle | None:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        conn = self._connect()
        row = conn.execute(
            """
            SELECT payload_json FROM adas_evidence_bundles
            WHERE bundle_id = ? AND tenant_id = ? AND workspace_id = ?
            """,
            (bundle_id, tenant_id, workspace_id),
        ).fetchone()
        if row is None:
            return None
        try:
            bundle = _bundle_from_json(row["payload_json"])
        except ValidationError as exc:
            raise AgentDesignArchiveError("persisted bundle integrity violation") from exc
        if bundle.tenant_id != tenant_id or bundle.workspace_id != workspace_id:
            return None
        if bundle.bundle_digest is None:
            raise AgentDesignArchiveError("persisted bundle missing digest")
        verify_evidence_bundle_digest(bundle)
        return bundle
