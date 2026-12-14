# © Artur Czarnecki. All rights reserved.

"""AHS-XP-03: durable Memory persistence of trusted experience."""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperiencePublicationConflict,
    ExperienceScope,
)
from intergrax.memory.stores.sqlite_trusted_experience_store import (
    SCHEMA_TRUSTED_EXPERIENCE_V1,
    SQLiteTrustedExperienceService,
)
from tests.unit.memory.test_trusted_experience_port import _A, _OTHER, _T0, _changed, _q, _req

pytestmark = pytest.mark.unit


def _open(path: Path) -> SQLiteTrustedExperienceService:
    svc = SQLiteTrustedExperienceService(str(path))
    svc.grant_publisher(_A, "pub")
    return svc


def test_records_survive_a_new_service_instance(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    first.close()
    second = _open(db)
    got = second.retrieve(_q())
    assert [g.experience_id for g in got] == ["e1"]
    assert got[0].applicable_conditions == ("c",)
    assert second.retrieve(_q(_OTHER)) == ()
    second.close()


def test_deletion_persists(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    assert first.delete(_A, "e1", at=_T0)
    first.close()
    second = _open(db)
    assert second.retrieve(_q()) == ()
    second.close()


def test_legal_hold_persists_and_blocks_deletion(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    assert first.place_legal_hold(_A, "e1")
    first.close()
    second = _open(db)
    assert second.retrieve(_q()) == ()
    assert second.delete(_A, "e1", at=_T0) is False
    assert second.release_legal_hold(_A, "e1")
    assert len(second.retrieve(_q())) == 1
    second.close()


def test_grants_persist_and_unauthorized_leaves_nothing(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.close()
    second = SQLiteTrustedExperienceService(str(db))
    second.publish(_req())  # grant survived
    with pytest.raises(ExperienceAuthorizationDenied):
        second.publish(_req(publisher="intruder", eid="e2"))
    with pytest.raises(ExperienceAuthorizationDenied):
        second.publish(_req(scope=ExperienceScope("tenant-z", "ws-a"), eid="e3"))
    assert [r.experience_id for r in second.retrieve(_q())] == ["e1"]
    assert second.retrieve(_q(at=_T0 + timedelta(days=90))) == ()
    second.close()


def _auth_count(svc: SQLiteTrustedExperienceService) -> int:
    return svc._conn.execute("SELECT COUNT(*) FROM trusted_experience_authorizations").fetchone()[0]


def test_republishing_a_held_record_is_refused_and_keeps_the_hold(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    assert first.place_legal_hold(_A, "e1")
    with pytest.raises(ExperiencePublicationConflict):
        first.publish(_changed(change_summary="overwrite"))
    first.close()
    second = _open(db)
    assert second.retrieve(_q()) == ()  # still held
    assert second.delete(_A, "e1", at=_T0) is False
    assert second.release_legal_hold(_A, "e1")
    assert len(second.retrieve(_q())) == 1
    assert _auth_count(second) == 1
    second.close()


def test_republishing_a_deleted_record_is_refused_across_restart(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    assert first.delete(_A, "e1", at=_T0)
    with pytest.raises(ExperiencePublicationConflict):
        first.publish(_req())
    first.close()
    second = _open(db)
    with pytest.raises(ExperiencePublicationConflict):
        second.publish(_req())
    assert second.retrieve(_q()) == ()
    assert _auth_count(second) == 1
    second.close()


def test_plain_duplicate_is_refused_and_original_is_unchanged(tmp_path: Path) -> None:
    svc = _open(tmp_path / "exp.db")
    svc.publish(_req())
    with pytest.raises(ExperiencePublicationConflict):
        svc.publish(_changed(confidence=0.99))
    (ref,) = svc.retrieve(_q())
    assert ref.confidence == 0.9
    assert _auth_count(svc) == 1
    svc.close()


def _rewrite_payload(db: Path, mutate) -> None:  # type: ignore[no-untyped-def]
    conn = sqlite3.connect(str(db))
    (payload,) = conn.execute("SELECT payload_json FROM trusted_experience").fetchone()
    data = json.loads(payload)
    mutate(data)
    conn.execute("UPDATE trusted_experience SET payload_json=?", (json.dumps(data),))
    conn.commit()
    conn.close()


def test_payload_round_trip_carries_the_schema_version(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    svc = _open(db)
    svc.publish(_req())
    svc.close()
    conn = sqlite3.connect(str(db))
    (payload,) = conn.execute("SELECT payload_json FROM trusted_experience").fetchone()
    conn.close()
    assert json.loads(payload)["schema_version"] == SCHEMA_TRUSTED_EXPERIENCE_V1
    again = _open(db)
    assert [g.experience_id for g in again.retrieve(_q())] == ["e1"]
    again.close()


def test_legacy_row_without_schema_version_is_read_as_v1(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    svc = _open(db)
    svc.publish(_req())
    svc.close()
    _rewrite_payload(db, lambda d: d.pop("schema_version"))
    again = _open(db)
    assert [g.experience_id for g in again.retrieve(_q())] == ["e1"]
    again.close()


def test_unknown_schema_version_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    svc = _open(db)
    svc.publish(_req())
    svc.close()
    _rewrite_payload(db, lambda d: d.update(schema_version="trusted_experience.v99"))
    again = _open(db)
    with pytest.raises(ValueError, match="unsupported trusted experience schema version"):
        again.retrieve(_q())
    again.close()
