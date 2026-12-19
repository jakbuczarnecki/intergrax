# © Artur Czarnecki. All rights reserved.

"""Celery-free state, metrics and fault decision of the DIST-SCALE-X WL-6 handler (unit-testable without celery)."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from intergrax.queueing.worker.execution import RetryableHandlerError

# Counts only faults the handler injects; lock-conflict retries share the dispatcher hook and are not faults.
INJECTED_FAULTS_METRIC = "injected_faults"
DISPATCHER_RETRIES_METRIC = "dispatcher_retries"
# A second effect write for one logical id: the effect happened twice. Never a legitimate retry outcome.
DUPLICATE_EFFECTS_METRIC = "duplicate_effects"
FAULT_RATE_PERCENT = int(os.environ.get("DIST_SCALE_X_P3_WL6_FAULT_PERCENT", "20"))


class _RetryEventLike(Protocol):
    @property
    def reason(self) -> str: ...


def _state_conn(state_db: Path) -> sqlite3.Connection:
    state_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(state_db, timeout=30.0)
    conn.execute("CREATE TABLE IF NOT EXISTS wl6_state (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS wl6_metrics (k TEXT PRIMARY KEY, v INTEGER NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS wl6_semantic_effects (logical_id TEXT PRIMARY KEY)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS wl6_logical_attempts (logical_id TEXT PRIMARY KEY, attempts INTEGER NOT NULL)"
    )
    conn.commit()
    return conn


def set_fault_injection(state_db: Path, enabled: bool) -> None:
    with _state_conn(state_db) as conn:
        conn.execute(
            "INSERT INTO wl6_state(k,v) VALUES('fault_injection',?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            ("1" if enabled else "0",),
        )
        conn.commit()


def fault_enabled(state_db: Path) -> bool:
    with _state_conn(state_db) as conn:
        row = conn.execute("SELECT v FROM wl6_state WHERE k='fault_injection'").fetchone()
    return row is not None and row[0] == "1"


def bump_metric(state_db: Path, key: str) -> None:
    with _state_conn(state_db) as conn:
        conn.execute(
            "INSERT INTO wl6_metrics(k,v) VALUES(?,1) ON CONFLICT(k) DO UPDATE SET v=v+1",
            (key,),
        )
        conn.commit()


def seed_metric(state_db: Path, key: str) -> None:
    """Make ``key`` exist with 0, so a missing key later means "not measured", not 0."""
    with _state_conn(state_db) as conn:
        conn.execute("INSERT OR IGNORE INTO wl6_metrics(k,v) VALUES(?,0)", (key,))
        conn.commit()


def read_metric(state_db: Path, key: str) -> int | None:
    """One metric, or None when it was never created (not measured)."""
    with _state_conn(state_db) as conn:
        row = conn.execute("SELECT v FROM wl6_metrics WHERE k=?", (key,)).fetchone()
    return int(row[0]) if row else None


def read_completed_logical_ids(state_db: Path) -> set[str]:
    with _state_conn(state_db) as conn:
        rows = conn.execute("SELECT logical_id FROM wl6_semantic_effects").fetchall()
    return {str(r[0]) for r in rows}


def read_wl6_celery_metrics(state_db: Path) -> dict[str, int]:
    with _state_conn(state_db) as conn:
        rows = conn.execute("SELECT k, v FROM wl6_metrics").fetchall()
        effects = conn.execute("SELECT COUNT(*) FROM wl6_semantic_effects").fetchone()
    out = {str(k): int(v) for k, v in rows}
    out["semantic_effects"] = int(effects[0]) if effects else 0
    out[DUPLICATE_EFFECTS_METRIC] = out.get(DUPLICATE_EFFECTS_METRIC, 0)
    return out


def record_attempt(state_db: Path, logical_id: str) -> int:
    """Count one physical attempt of ``logical_id`` and return its attempt number (1 for the first)."""
    with _state_conn(state_db) as conn:
        conn.execute(
            "INSERT INTO wl6_logical_attempts(logical_id, attempts) VALUES(?,1) "
            "ON CONFLICT(logical_id) DO UPDATE SET attempts=attempts+1",
            (logical_id,),
        )
        row = conn.execute("SELECT attempts FROM wl6_logical_attempts WHERE logical_id=?", (logical_id,)).fetchone()
        conn.commit()
    return int(row[0]) if row else 1


def record_effect(state_db: Path, logical_id: str) -> bool:
    """Record the semantic effect of ``logical_id``; True when new, False (and counted) when it already existed."""
    with _state_conn(state_db) as conn:
        cursor = conn.execute("INSERT OR IGNORE INTO wl6_semantic_effects(logical_id) VALUES(?)", (logical_id,))
        is_new = cursor.rowcount == 1
        if not is_new:
            conn.execute(
                "INSERT INTO wl6_metrics(k,v) VALUES(?,1) ON CONFLICT(k) DO UPDATE SET v=v+1",
                (DUPLICATE_EFFECTS_METRIC,),
            )
        conn.commit()
    return is_new


def fault_selected(logical_id: str, rate_percent: int | None = None) -> bool:
    rate = FAULT_RATE_PERCENT if rate_percent is None else rate_percent
    # Stable across processes (the built-in hash() of a str is randomized per process).
    digest = hashlib.sha256(logical_id.encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") % 100) < rate


def inject_fault_if_selected(state_db: Path, logical_id: str, attempt_num: int) -> None:
    """Raise a transient handler fault (and count it) for a selected logical id on its first attempt only."""
    if fault_enabled(state_db) and attempt_num == 1 and fault_selected(logical_id):
        bump_metric(state_db, INJECTED_FAULTS_METRIC)
        raise RetryableHandlerError("transient wl6 handler fault")


def make_retry_hook(state_db: Path) -> Callable[[_RetryEventLike], None]:
    """Dispatcher retry hook: counts every scheduled retry (lock conflict or transient) as a retry, never as a fault."""

    def on_retry_scheduled(event: _RetryEventLike) -> None:
        bump_metric(state_db, DISPATCHER_RETRIES_METRIC)
        _ = event

    return on_retry_scheduled
