# © Artur Czarnecki. All rights reserved.

"""AHS-XP-03 W7D-7: Memory-owned LAB consent registry, LAB marker, Memory clock, shared-connection lock."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.memory.contracts.experience_consent import (
    ExperienceConsentDenied,
    ExperienceEnvironment,
    ExperiencePublicationGrant,
    experience_environment_from_env,
)
from intergrax.memory.contracts.trusted_experience import (
    ExperienceOutcomeKind,
    ExperiencePublicationRequest,
    ExperienceRetrievalQuery,
    ExperienceScope,
)
from intergrax.memory.experience_consent_registry import InMemoryExperienceConsentRegistry
from intergrax.memory.stores.sqlite_experience_consent_registry import (
    SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION,
    SQLiteExperienceConsentRegistry,
    build_experience_consent_registry,
)
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from tests.unit.memory.test_trusted_experience_port import _OPS, _grant_ops

pytestmark = pytest.mark.unit

_A = ExperienceScope("tenant-a", "ws-a")
_B = ExperienceScope("tenant-a", "ws-b")
_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _lab() -> ExperienceEnvironment:
    return ExperienceEnvironment.LAB


@pytest.fixture(params=["memory", "sqlite"])
def registry(request: pytest.FixtureRequest, tmp_path: Path):  # type: ignore[no-untyped-def]
    if request.param == "memory":
        yield InMemoryExperienceConsentRegistry(environment=_lab)
        return
    reg = SQLiteExperienceConsentRegistry(str(tmp_path / "c.db"), environment=_lab)
    yield reg
    reg.close()


def test_marker_needs_the_dedicated_lab_flag_and_fails_closed() -> None:
    both = {"INTERGRAX_ENV": "dev", "INTERGRAX_ADAS_LAB": "1"}
    assert experience_environment_from_env(both) is ExperienceEnvironment.LAB
    refused = (
        {},
        {"INTERGRAX_ENV": "dev"},  # the platform default alone is not an isolated LAB
        {"INTERGRAX_ENV": "prod", "INTERGRAX_ADAS_LAB": "1"},
        {"INTERGRAX_ENV": "stage", "INTERGRAX_ADAS_LAB": "1"},
        {"INTERGRAX_ADAS_LAB": "1"},
        {"INTERGRAX_ENV": "dev", "INTERGRAX_ADAS_LAB": "0"},
        {"INTERGRAX_ENV": "dev", "INTERGRAX_ADAS_LAB": "true"},
    )
    for value in refused:
        assert experience_environment_from_env(value) is ExperienceEnvironment.PRODUCTION


def test_environment_marker_is_read_from_the_process_environment(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("INTERGRAX_ENV", "dev")
    monkeypatch.delenv("INTERGRAX_ADAS_LAB", raising=False)
    reg = InMemoryExperienceConsentRegistry()
    with pytest.raises(ExperienceConsentDenied):
        reg.record_consent("c1", _A, granted_by="operator")  # dev without the marker
    monkeypatch.setenv("INTERGRAX_ENV", "prod")
    monkeypatch.setenv("INTERGRAX_ADAS_LAB", "1")
    with pytest.raises(ExperienceConsentDenied):
        reg.record_consent("c1", _A, granted_by="operator")  # marker with prod
    monkeypatch.setenv("INTERGRAX_ENV", "dev")
    reg.record_consent("c1", _A, granted_by="operator")  # both set
    reg.authorize("c1", _A).assert_active(_A)
    monkeypatch.delenv("INTERGRAX_ADAS_LAB")
    with pytest.raises(ExperienceConsentDenied):
        reg.authorize("c1", _A)


def test_grant_and_settings_cannot_be_subclassed() -> None:
    from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasPublicationSettings

    with pytest.raises(TypeError):
        type("Forged", (ExperiencePublicationGrant,), {})
    with pytest.raises(TypeError):
        type("ForgedSettings", (AdasPublicationSettings,), {})


def test_retention_expiry_uses_the_memory_clock_not_the_consumer_time() -> None:
    now = {"t": _NOW}
    svc = InMemoryTrustedExperienceService(authorized_publishers={_A: frozenset({"pub"})}, clock=lambda: now["t"])
    _grant_ops(svc, _A)
    svc.publish(_request())  # observed 3 days before _NOW, retention 90 days
    earlier = _NOW - timedelta(days=2)
    query = ExperienceRetrievalQuery(scope=_A, task_class="t", domain="d", reference_time=earlier)
    assert len(svc.retrieve(query, caller_id=_OPS)) == 1
    now["t"] = _NOW + timedelta(days=120)  # expired in Memory's time
    assert svc.retrieve(query, caller_id=_OPS) == ()  # an earlier consumer time does not revive it


def test_consent_is_recorded_scoped_and_revocable(registry) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ExperienceConsentDenied):
        registry.authorize("c1", _A)  # self-asserted: nothing recorded
    record = registry.record_consent("c1", _A, granted_by="operator")
    assert record.revoked_at is None
    grant = registry.authorize("c1", _A)
    grant.assert_active(_A)
    with pytest.raises(ExperienceConsentDenied):
        grant.assert_active(_B)  # workspace mismatch
    with pytest.raises(ExperienceConsentDenied):
        registry.authorize("c1", _B)
    assert not registry.revoke("c1", _B)
    assert registry.revoke("c1", _A)
    with pytest.raises(ExperienceConsentDenied):
        grant.assert_active(_A)  # revoked: an already issued grant stops working
    with pytest.raises(ExperienceConsentDenied):
        registry.authorize("c1", _A)
    with pytest.raises(ExperienceConsentDenied):
        registry.record_consent("c1", _A, granted_by="operator")  # never reinstated


def test_grant_cannot_be_forged_or_mutated(registry) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ExperienceConsentDenied):
        ExperiencePublicationGrant(consent_ref="c", scope=_A, verify=lambda *_: None)
    registry.record_consent("c1", _A, granted_by="operator")
    grant = registry.authorize("c1", _A)
    with pytest.raises(AttributeError):
        grant.scope = _B  # type: ignore[misc]


def test_production_refuses_consent_and_publication() -> None:
    state = {"env": ExperienceEnvironment.LAB}
    reg = InMemoryExperienceConsentRegistry(environment=lambda: state["env"])
    reg.record_consent("c1", _A, granted_by="operator")
    grant = reg.authorize("c1", _A)
    state["env"] = ExperienceEnvironment.PRODUCTION
    with pytest.raises(ExperienceConsentDenied):
        grant.assert_active(_A)
    with pytest.raises(ExperienceConsentDenied):
        reg.record_consent("c2", _A, granted_by="operator")


def test_sqlite_consent_survives_a_new_instance_and_factory(tmp_path: Path) -> None:
    db = str(tmp_path / "c.db")
    first = build_experience_consent_registry(db, environment=_lab)
    first.record_consent("c1", _A, granted_by="operator")
    assert first.revoke("c1", _A)
    first.close()  # type: ignore[attr-defined]
    second = SQLiteExperienceConsentRegistry(db, environment=_lab)
    with pytest.raises(ExperienceConsentDenied):
        second.authorize("c1", _A)
    second.close()
    assert isinstance(build_experience_consent_registry(environment=_lab), InMemoryExperienceConsentRegistry)


def _user_version(db: str) -> int:
    conn = sqlite3.connect(db)
    (version,) = conn.execute("PRAGMA user_version").fetchone()
    conn.close()
    return int(version)


def test_sqlite_consent_store_writes_its_container_version(tmp_path: Path) -> None:
    db = str(tmp_path / "c.db")
    first = SQLiteExperienceConsentRegistry(db, environment=_lab)
    first.record_consent("c1", _A, granted_by="operator")
    first.close()
    assert _user_version(db) == SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION
    second = SQLiteExperienceConsentRegistry(db, environment=_lab)
    second.authorize("c1", _A)
    second.close()


def test_sqlite_consent_store_adopts_a_legacy_unversioned_database(tmp_path: Path) -> None:
    db = str(tmp_path / "c.db")
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE experience_consents (consent_ref TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, "
        "workspace_id TEXT NOT NULL, granted_by TEXT NOT NULL, granted_at TEXT NOT NULL, revoked_at TEXT);"
        "INSERT INTO experience_consents VALUES ('c1', 't', 'w', 'operator', '2026-01-01T00:00:00+00:00', NULL);"
    )
    conn.commit()
    conn.close()
    assert _user_version(db) == 0
    registry = SQLiteExperienceConsentRegistry(db, environment=_lab)
    registry.authorize("c1", ExperienceScope("t", "w"))
    registry.close()
    assert _user_version(db) == SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION


def test_sqlite_consent_store_refuses_an_unknown_container_version(tmp_path: Path) -> None:
    db = str(tmp_path / "c.db")
    first = SQLiteExperienceConsentRegistry(db, environment=_lab)
    first.close()
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    with pytest.raises(ValueError, match="unsupported experience consent store version"):
        SQLiteExperienceConsentRegistry(db, environment=_lab)


def _request(*, lab_only: bool = False) -> ExperiencePublicationRequest:
    return ExperiencePublicationRequest(
        scope=_A,
        publisher_id="pub",
        experience_id="e1",
        task_class="t",
        domain="d",
        baseline_version="b",
        candidate_version="c",
        change_summary="s",
        applicable_conditions=(),
        outcome=ExperienceOutcomeKind.VERIFIED_IMPROVEMENT,
        evaluation_refs=("ev",),
        failure_modes=(),
        provenance_ref="p",
        observed_at=_NOW - timedelta(days=3),
        confidence=0.9,
        limitations=(),
        retention=timedelta(days=90),
        lab_only=lab_only,
    )


@pytest.mark.parametrize("backing", ["memory", "sqlite"])
def test_authorization_is_stamped_with_the_memory_clock(backing: str, tmp_path: Path) -> None:
    clock = lambda: _NOW  # noqa: E731
    if backing == "memory":
        svc = InMemoryTrustedExperienceService(authorized_publishers={_A: frozenset({"pub"})}, clock=clock)
        _grant_ops(svc, _A)
    else:
        svc = SQLiteTrustedExperienceService(str(tmp_path / "e.db"), clock=clock)
        _grant_ops(svc, _A)
        svc.grant_publisher(_A, "pub")
    auth = svc.publish(_request())
    assert auth.granted_at == _NOW  # not the publisher-supplied observed_at
    if backing == "sqlite":
        svc.close()  # type: ignore[attr-defined]


def test_lab_only_publication_and_retrieval_follow_memory_environment() -> None:
    state = {"env": ExperienceEnvironment.PRODUCTION}
    svc = InMemoryTrustedExperienceService(
        authorized_publishers={_A: frozenset({"pub"})}, environment=lambda: state["env"], clock=lambda: _NOW
    )
    _grant_ops(svc, _A)
    with pytest.raises(Exception, match="LAB environment"):
        svc.publish(_request(lab_only=True))
    state["env"] = ExperienceEnvironment.LAB
    svc.publish(_request(lab_only=True))
    query = ExperienceRetrievalQuery(scope=_A, task_class="t", domain="d", reference_time=_NOW)
    assert len(svc.retrieve(query, caller_id=_OPS)) == 1
    state["env"] = ExperienceEnvironment.PRODUCTION
    assert svc.retrieve(query, caller_id=_OPS) == ()


def test_sqlite_service_serialises_concurrent_use_of_the_shared_connection(tmp_path: Path) -> None:
    svc = SQLiteTrustedExperienceService(str(tmp_path / "e.db"), environment=_lab)
    _grant_ops(svc, *(ExperienceScope("tenant-a", f"ws-{n}") for n in range(8)))
    errors: list[BaseException] = []

    def work(n: int) -> None:
        try:
            scope = ExperienceScope("tenant-a", f"ws-{n}")
            svc.grant_publisher(scope, "pub")
            for i in range(20):
                svc.publish(replace(_request(), scope=scope, experience_id=f"e{i}"))
                svc.place_legal_hold(scope, f"e{i}", caller_id=_OPS)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    svc.close()
