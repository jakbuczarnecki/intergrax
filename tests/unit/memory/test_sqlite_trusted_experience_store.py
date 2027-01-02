# © Artur Czarnecki. All rights reserved.

"""AHS-XP-03: durable Memory persistence of trusted experience."""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperiencePublicationConflict,
    ExperienceScope,
)
from intergrax.memory.stores.sqlite_trusted_experience_store import (
    SCHEMA_TRUSTED_EXPERIENCE_V1,
    SQLiteTrustedExperienceService,
)
from tests.unit.memory.test_trusted_experience_port import _A, _OPS, _OTHER, _T0, _changed, _grant_ops, _q, _req

pytestmark = pytest.mark.unit


def _open(path: Path) -> SQLiteTrustedExperienceService:
    svc = SQLiteTrustedExperienceService(str(path))
    svc.grant_publisher(_A, "pub")
    return _grant_ops(svc)


def test_records_survive_a_new_service_instance(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    first.close()
    second = _open(db)
    got = second.retrieve(_q(), caller_id=_OPS)
    assert [g.experience_id for g in got] == ["e1"]
    assert got[0].applicable_conditions == ("c",)
    assert second.retrieve(_q(_OTHER), caller_id=_OPS) == ()
    second.close()


def test_deletion_persists(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    assert first.delete(_A, "e1", at=_T0, caller_id=_OPS)
    first.close()
    second = _open(db)
    assert second.retrieve(_q(), caller_id=_OPS) == ()
    second.close()


def test_legal_hold_persists_and_blocks_deletion(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    assert first.place_legal_hold(_A, "e1", caller_id=_OPS)
    first.close()
    second = _open(db)
    assert second.retrieve(_q(), caller_id=_OPS) == ()
    assert second.delete(_A, "e1", at=_T0, caller_id=_OPS) is False
    assert second.release_legal_hold(_A, "e1", caller_id=_OPS)
    assert len(second.retrieve(_q(), caller_id=_OPS)) == 1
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
    assert [r.experience_id for r in second.retrieve(_q(), caller_id=_OPS)] == ["e1"]
    assert second.retrieve(_q(at=_T0 + timedelta(days=90)), caller_id=_OPS) == ()
    second.close()


def _auth_count(svc: SQLiteTrustedExperienceService) -> int:
    return svc._conn.execute("SELECT COUNT(*) FROM trusted_experience_authorizations").fetchone()[0]


def test_republishing_a_held_record_is_refused_and_keeps_the_hold(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    assert first.place_legal_hold(_A, "e1", caller_id=_OPS)
    with pytest.raises(ExperiencePublicationConflict):
        first.publish(_changed(change_summary="overwrite"))
    first.close()
    second = _open(db)
    assert second.retrieve(_q(), caller_id=_OPS) == ()  # still held
    assert second.delete(_A, "e1", at=_T0, caller_id=_OPS) is False
    assert second.release_legal_hold(_A, "e1", caller_id=_OPS)
    assert len(second.retrieve(_q(), caller_id=_OPS)) == 1
    assert _auth_count(second) == 1
    second.close()


def test_republishing_a_deleted_record_is_refused_across_restart(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open(db)
    first.publish(_req())
    assert first.delete(_A, "e1", at=_T0, caller_id=_OPS)
    with pytest.raises(ExperiencePublicationConflict):
        first.publish(_req())
    first.close()
    second = _open(db)
    with pytest.raises(ExperiencePublicationConflict):
        second.publish(_req())
    assert second.retrieve(_q(), caller_id=_OPS) == ()
    assert _auth_count(second) == 1
    second.close()


def test_plain_duplicate_is_refused_and_original_is_unchanged(tmp_path: Path) -> None:
    svc = _open(tmp_path / "exp.db")
    svc.publish(_req())
    with pytest.raises(ExperiencePublicationConflict):
        svc.publish(_changed(confidence=0.99))
    (ref,) = svc.retrieve(_q(), caller_id=_OPS)
    assert ref.confidence == 0.9
    assert _auth_count(svc) == 1
    svc.close()


def _rewrite_payload(db: Path, mutate) -> None:  # type: ignore[no-untyped-def]
    conn = sqlite3.connect(str(db))
    (payload,) = conn.execute("SELECT payload_json FROM trusted_experience_records").fetchone()
    data = json.loads(payload)
    mutate(data)
    conn.execute("UPDATE trusted_experience_records SET payload_json=?", (json.dumps(data),))
    conn.commit()
    conn.close()


def test_payload_round_trip_carries_the_schema_version(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    svc = _open(db)
    svc.publish(_req())
    svc.close()
    conn = sqlite3.connect(str(db))
    (payload,) = conn.execute("SELECT payload_json FROM trusted_experience_records").fetchone()
    conn.close()
    assert json.loads(payload)["schema_version"] == SCHEMA_TRUSTED_EXPERIENCE_V1
    again = _open(db)
    assert [g.experience_id for g in again.retrieve(_q(), caller_id=_OPS)] == ["e1"]
    again.close()


def test_legacy_row_without_schema_version_is_read_as_v1(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    svc = _open(db)
    svc.publish(_req())
    svc.close()
    _rewrite_payload(db, lambda d: d.pop("schema_version"))
    again = _open(db)
    assert [g.experience_id for g in again.retrieve(_q(), caller_id=_OPS)] == ["e1"]
    again.close()


def test_unknown_schema_version_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    svc = _open(db)
    svc.publish(_req())
    svc.close()
    _rewrite_payload(db, lambda d: d.update(schema_version="trusted_experience.v99"))
    again = _open(db)
    with pytest.raises(ValueError, match="unsupported trusted experience schema version"):
        again.retrieve(_q(), caller_id=_OPS)
    again.close()


# Payload as the encoder at 577e62b78 (PR 1837) wrote it for ``_req()``: no ``schema_version``, no ``lab_only``
# (``lab_only`` arrived with 532dd7ae7, ``schema_version`` later). Produced by running that revision's contract and
# ``_encode``; the key set was compared with the current payload (it differs by exactly those two keys).
_PRE_LAB_ONLY_PAYLOAD = (
    '{"applicable_conditions": ["c"], "baseline_version": "v1", "candidate_version": "v2", "change_summary": "x", '
    '"confidence": 0.9, "deletion_requirement": "delete_on_request", "domain": "d", "evaluation_refs": ["ev"], '
    '"experience_id": "e1", "failure_modes": [], "limitations": ["lab"], "observed_at": "2026-12-01T00:00:00+00:00", '
    '"outcome": "verified_improvement", "provenance_ref": "prov", "publisher_id": "pub", "retention": 5184000.0, '
    '"scope": {"tenant_id": "tenant-a", "workspace_id": "ws-a"}, "task_class": "tc"}'
)


def _seed_old_row(db: Path, payload: str = _PRE_LAB_ONLY_PAYLOAD) -> None:
    SQLiteTrustedExperienceService(str(db)).close()
    conn = sqlite3.connect(str(db))
    conn.execute(
        "INSERT INTO trusted_experience VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("tenant-a", "ws-a", "e1", "trusted", "auth-old", (_T0 + timedelta(days=60)).isoformat(), payload),
    )
    conn.commit()
    conn.close()


def _open_in(path: Path, env: ExperienceEnvironment) -> SQLiteTrustedExperienceService:
    service = SQLiteTrustedExperienceService(str(path), clock=lambda: _T0 + timedelta(days=1), environment=lambda: env)
    return _grant_ops(service, _A)


def test_old_payload_matches_the_current_shape_except_for_the_two_new_keys(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    svc = _open(db)
    svc.publish(_req())
    svc.close()
    conn = sqlite3.connect(str(db))
    (payload,) = conn.execute("SELECT payload_json FROM trusted_experience_records").fetchone()
    conn.close()
    assert set(json.loads(payload)) - set(json.loads(_PRE_LAB_ONLY_PAYLOAD)) == {"schema_version", "lab_only"}
    assert set(json.loads(_PRE_LAB_ONLY_PAYLOAD)) <= set(json.loads(payload))


def test_row_written_before_lab_only_is_withheld_in_production_and_returned_in_lab(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    _seed_old_row(db)
    prod = _open_in(db, ExperienceEnvironment.PRODUCTION)
    assert prod.retrieve(_q(), caller_id=_OPS) == ()
    prod.close()
    lab = _open_in(db, ExperienceEnvironment.LAB)
    assert [g.experience_id for g in lab.retrieve(_q(), caller_id=_OPS)] == ["e1"]
    lab.close()


def test_row_with_schema_v1_but_without_lab_only_is_withheld_in_production(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    _seed_old_row(db, json.dumps({**json.loads(_PRE_LAB_ONLY_PAYLOAD), "schema_version": SCHEMA_TRUSTED_EXPERIENCE_V1}))
    prod = _open_in(db, ExperienceEnvironment.PRODUCTION)
    assert prod.retrieve(_q(), caller_id=_OPS) == ()
    prod.close()
    lab = _open_in(db, ExperienceEnvironment.LAB)
    assert len(lab.retrieve(_q(), caller_id=_OPS)) == 1
    lab.close()


def test_new_row_with_lab_only_false_is_still_returned_in_production(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    first = _open_in(db, ExperienceEnvironment.PRODUCTION)
    first.grant_publisher(_A, "pub")
    first.publish(_req())
    first.close()
    conn = sqlite3.connect(str(db))
    (payload,) = conn.execute("SELECT payload_json FROM trusted_experience_records").fetchone()
    conn.close()
    assert json.loads(payload)["lab_only"] is False
    reopened = _open_in(db, ExperienceEnvironment.PRODUCTION)
    assert [g.experience_id for g in reopened.retrieve(_q(), caller_id=_OPS)] == ["e1"]
    reopened.close()
