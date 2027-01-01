# © Artur Czarnecki. All rights reserved.

"""AHS-W8-05 (audit M-1): code rolled back to before typed permissions must fail closed on the same database.

The ``_Old*`` helpers repeat the SQL and the selection rule of
``intergrax/memory/stores/sqlite_trusted_experience_store.py`` at commit
``fb1c4a0d09b9fb1df0ab5ce72383dc5e877b3503``: any grant row allows publication, and every record with
status ``trusted`` is returned.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperiencePermission,
    ExperiencePublicationConflict,
)
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from tests.unit.memory.test_trusted_experience_port import _A, _OPS, _T0, _changed, _grant_ops, _q, _req

pytestmark = pytest.mark.unit

_OLD_SCOPE = (_A.tenant_id, _A.workspace_id)


@contextmanager
def _old_connection(db: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(db)
    try:
        with connection:
            # The old schema script creates only what is missing.
            connection.execute(
                "CREATE TABLE IF NOT EXISTS trusted_experience_grants (tenant_id TEXT NOT NULL, "
                "workspace_id TEXT NOT NULL, publisher_id TEXT NOT NULL, "
                "PRIMARY KEY (tenant_id, workspace_id, publisher_id))"
            )
            yield connection
    finally:
        connection.close()


def _old_may_publish(db: Path, principal: str) -> bool:
    with _old_connection(db) as connection:
        row = connection.execute(
            "SELECT 1 FROM trusted_experience_grants WHERE tenant_id=? AND workspace_id=? AND publisher_id=?",
            (*_OLD_SCOPE, principal),
        ).fetchone()
    return row is not None


def _old_returned_ids(db: Path) -> set[str]:
    with _old_connection(db) as connection:
        rows = connection.execute(
            "SELECT status, authorization_id, expires_at, payload_json, experience_id FROM trusted_experience "
            "WHERE tenant_id=? AND workspace_id=?",
            _OLD_SCOPE,
        ).fetchall()
    return {row[4] for row in rows if row[0] == "trusted"}


def _old_grant_publisher(db: Path, principal: str) -> None:
    with _old_connection(db) as connection:
        connection.execute("INSERT OR IGNORE INTO trusted_experience_grants VALUES (?, ?, ?)", (*_OLD_SCOPE, principal))


def _new(db: Path) -> SQLiteTrustedExperienceService:
    return SQLiteTrustedExperienceService(str(db))


def _ids(service: SQLiteTrustedExperienceService) -> list[str]:
    return sorted(item.experience_id for item in service.retrieve(_q(), caller_id=_OPS))


def _used_by_new_code(db: Path) -> None:
    """Publisher, revoked publisher, read-only principal, one trusted and one quarantined record."""
    service = _grant_ops(_new(db), _A)
    service.grant_publisher(_A, "pub")
    service.grant_publisher(_A, "revoked")
    assert service.revoke(_A, "revoked", ExperiencePermission.PUBLISH)
    service.grant(_A, "reader", ExperiencePermission.READ)
    service.publish(_req(eid="kept"))
    service.publish(_req(eid="withdrawn"))
    assert service.quarantine(_A, "withdrawn", reason_code="r", caller_id=_OPS)
    service.close()


@pytest.mark.parametrize("principal", ["revoked", "reader", _OPS])
def test_old_code_sees_no_revoked_or_narrowed_grant(tmp_path: Path, principal: str) -> None:
    db = tmp_path / "exp.db"
    _used_by_new_code(db)
    assert not _old_may_publish(db, principal)


def test_old_code_returns_no_quarantined_record(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    _used_by_new_code(db)
    assert "withdrawn" not in _old_returned_ids(db)


def test_a_second_open_keeps_grants_revocations_and_records(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    _used_by_new_code(db)
    _new(db).close()
    service = _new(db)
    assert _ids(service) == ["kept"]
    service.publish(_req(eid="second"))
    for principal in ("revoked", "reader"):
        with pytest.raises(ExperienceAuthorizationDenied):
            service.publish(_req(publisher=principal, eid="refused"))
    assert _ids(service) == ["kept", "second"]
    service.close()
    assert not _old_may_publish(db, "revoked")
    assert "withdrawn" not in _old_returned_ids(db)


def test_a_grant_written_by_old_code_after_rollback_resurrects_nothing(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    _used_by_new_code(db)
    for principal in ("revoked", "reader", "added-by-old"):
        _old_grant_publisher(db, principal)
    service = _new(db)
    for principal in ("revoked", "reader"):
        with pytest.raises(ExperienceAuthorizationDenied):
            service.publish(_req(publisher=principal, eid="refused"))
    # A principal the new code never knew gets exactly what the old code gave: publication only.
    service.publish(_req(publisher="added-by-old", eid="by-old"))
    with pytest.raises(ExperienceAuthorizationDenied):
        service.retrieve(_q(), caller_id="added-by-old")
    service.close()
    assert not _old_may_publish(db, "added-by-old")


def test_a_database_written_by_old_code_is_carried_over_once(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    seed = _new(tmp_path / "seed.db")
    seed.grant_publisher(_A, "pub")
    seed.publish(_req())
    seed.close()
    with sqlite3.connect(tmp_path / "seed.db") as connection:
        row = connection.execute("SELECT * FROM trusted_experience_records").fetchone()
    connection.close()
    with _old_connection(db) as connection:
        connection.execute(
            "CREATE TABLE trusted_experience (tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, "
            "experience_id TEXT NOT NULL, status TEXT NOT NULL, authorization_id TEXT NOT NULL, "
            "expires_at TEXT NOT NULL, payload_json TEXT NOT NULL, "
            "PRIMARY KEY (tenant_id, workspace_id, experience_id))"
        )
        connection.execute("INSERT INTO trusted_experience VALUES (?, ?, ?, ?, ?, ?, ?)", row)
    _old_grant_publisher(db, "pub")

    for _ in range(2):
        service = _grant_ops(_new(db), _A)
        assert _ids(service) == ["e1"]
        with pytest.raises(ExperiencePublicationConflict):
            service.publish(_changed(change_summary="overwrite"))
        service.close()
        assert not _old_may_publish(db, "pub")
        assert _old_returned_ids(db) == set()

    service = _new(db)
    assert service.delete(_A, "e1", at=_T0, caller_id=_OPS)
    assert _ids(service) == []
    service.close()
