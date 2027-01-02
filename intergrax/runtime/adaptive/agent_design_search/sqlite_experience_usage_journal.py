# © Artur Czarnecki. All rights reserved.

"""Durable, tenant- and workspace-scoped journal of experience usage and search settings (AHS-W4-04).

Append-only references; no experience payload and no Memory state is kept here. A search setting is
written once: a different setting for the same search is refused.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from intergrax.runtime.adaptive.agent_design_search.archive import purge_selects, require_archive_read_scope
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAuthorization,
    require_run_purge_authorization,
)
from intergrax.runtime.adaptive.agent_design_search.experience_effect import ExperienceSearchSetting
from intergrax.runtime.adaptive.agent_design_search.experience_usage import ExperienceUsageRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS adas_experience_usage (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    UNIQUE (tenant_id, workspace_id, search_run_id, payload)
);

CREATE TABLE IF NOT EXISTS adas_experience_search_settings (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, search_run_id)
);
"""

_SCOPE_FILTER = "tenant_id = ? AND workspace_id = ? AND search_run_id = ?"


def _scope_key(tenant_id: str, workspace_id: str, search_run_id: str) -> tuple[str, str, str]:
    if not tenant_id.strip() or not workspace_id.strip() or not search_run_id.strip():
        raise ValueError("tenant, workspace and search run are required")
    return tenant_id, workspace_id, search_run_id


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, allow_nan=False)


class SQLiteExperienceUsageJournal:
    """Restart-safe ``ExperienceUsageJournal`` and ``ExperienceEffectJournal``."""

    def __init__(self, db_path: Path) -> None:
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(Path(db_path), isolation_level=None, check_same_thread=False)
        self._connection.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def record(self, usage: ExperienceUsageRecord) -> None:
        key = _scope_key(usage.tenant_id, usage.workspace_id, usage.search_run_id)
        with self._lock:
            self._connection.execute(
                "INSERT OR IGNORE INTO adas_experience_usage VALUES (?, ?, ?, ?)",
                (*key, _dumps(usage.to_payload())),
            )

    def for_search(self, *, tenant_id: str, workspace_id: str, search_run_id: str) -> tuple[ExperienceUsageRecord, ...]:
        key = _scope_key(tenant_id, workspace_id, search_run_id)
        with self._lock:
            rows = self._connection.execute(
                f"SELECT payload FROM adas_experience_usage WHERE {_SCOPE_FILTER} ORDER BY rowid", key
            ).fetchall()
        return tuple(ExperienceUsageRecord.from_payload(json.loads(payload)) for (payload,) in rows)

    def record_setting(self, setting: ExperienceSearchSetting) -> None:
        key = _scope_key(setting.tenant_id, setting.workspace_id, setting.search_run_id)
        with self._lock:
            self._connection.execute(
                "INSERT OR IGNORE INTO adas_experience_search_settings VALUES (?, ?, ?, ?)",
                (*key, _dumps(setting.to_payload())),
            )
        stored = self.setting_for(
            tenant_id=setting.tenant_id, workspace_id=setting.workspace_id, search_run_id=setting.search_run_id
        )
        if stored is None or {**stored.to_payload(), "recorded_at": None} != {
            **setting.to_payload(),
            "recorded_at": None,
        }:
            raise ValueError("a different experience setting is already recorded for this search run")

    def setting_for(self, *, tenant_id: str, workspace_id: str, search_run_id: str) -> ExperienceSearchSetting | None:
        key = _scope_key(tenant_id, workspace_id, search_run_id)
        with self._lock:
            row = self._connection.execute(
                f"SELECT payload FROM adas_experience_search_settings WHERE {_SCOPE_FILTER}", key
            ).fetchone()
        return None if row is None else ExperienceSearchSetting.from_payload(json.loads(row[0]))

    def purge_scope(
        self,
        tenant_id: str,
        workspace_id: str,
        *,
        authorization: AdasDataAuthorization,
        held_search_run_ids: frozenset[str] = frozenset(),
        only_search_run_ids: frozenset[str] | None = None,
    ) -> int:
        """Remove usage records and search settings of one scope, held runs excepted."""
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        require_run_purge_authorization(
            authorization,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            only_search_run_ids=only_search_run_ids,
        )
        scope = (tenant_id, workspace_id)
        removed = 0
        with self._lock:
            connection = self._connection
            connection.execute("PRAGMA secure_delete = ON")
            connection.execute("BEGIN IMMEDIATE")
            try:
                for table in ("adas_experience_usage", "adas_experience_search_settings"):
                    runs = connection.execute(
                        f"SELECT DISTINCT search_run_id FROM {table} WHERE tenant_id = ? AND workspace_id = ?", scope
                    ).fetchall()
                    for (run_id,) in runs:
                        if purge_selects(run_id, held_search_run_ids, only_search_run_ids):
                            removed += connection.execute(
                                f"DELETE FROM {table} WHERE {_SCOPE_FILTER}", (*scope, run_id)
                            ).rowcount
                connection.execute("COMMIT")
            finally:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
        return removed
