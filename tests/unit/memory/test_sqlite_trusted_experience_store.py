# © Artur Czarnecki. All rights reserved.

"""AHS-XP-03: durable Memory persistence of trusted experience."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.memory.contracts.trusted_experience import ExperienceAuthorizationDenied, ExperienceScope
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from tests.unit.memory.test_trusted_experience_port import _A, _OTHER, _T0, _q, _req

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
