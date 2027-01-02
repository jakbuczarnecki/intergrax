# © Artur Czarnecki. All rights reserved.

"""AHS-W6-05: every experience operation needs a Memory grant of its caller, in both stores."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperiencePermission,
    ExperienceRecordStatus,
    ExperienceScope,
)
from intergrax.memory.experience_quality import CallerBoundExperienceQuality
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from tests.unit.memory.test_trusted_experience_port import _A, _B, _OPS, _OTHER, _T0, _grant_ops, _q, _req

pytestmark = pytest.mark.unit

_Store = InMemoryTrustedExperienceService | SQLiteTrustedExperienceService

_READ_OPERATIONS: dict[str, Callable[[Any, ExperienceScope, str], object]] = {
    "retrieve": lambda s, scope, caller: s.retrieve(_q(scope), caller_id=caller),
    "quality_of": lambda s, scope, caller: s.quality_of(scope, "e1", caller_id=caller),
    "contradictions": lambda s, scope, caller: s.contradictions(scope, caller_id=caller),
}
_ADMINISTER_OPERATIONS: dict[str, Callable[[Any, ExperienceScope, str], object]] = {
    "delete": lambda s, scope, caller: s.delete(scope, "e1", at=_T0, caller_id=caller),
    "quarantine": lambda s, scope, caller: s.quarantine(scope, "e1", reason_code="r", caller_id=caller),
    "hold": lambda s, scope, caller: s.place_legal_hold(scope, "e1", caller_id=caller),
    "release": lambda s, scope, caller: s.release_legal_hold(scope, "e1", caller_id=caller),
    "compact": lambda s, scope, caller: s.compact(scope, caller_id=caller),
    "purge": lambda s, scope, caller: s.purge_scope(scope, caller_id=caller),
}
_OPERATIONS = {**_READ_OPERATIONS, **_ADMINISTER_OPERATIONS}


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[_Store]:
    service: _Store
    if request.param == "memory":
        service = InMemoryTrustedExperienceService(authorized_publishers={_A: frozenset({"pub"})})
    else:
        service = SQLiteTrustedExperienceService(str(tmp_path / "exp.db"))
        service.grant_publisher(_A, "pub")
    service.publish(_req())
    yield service
    if isinstance(service, SQLiteTrustedExperienceService):
        service.close()


def _still_stored(store: _Store) -> bool:
    store.grant(_A, "witness", ExperiencePermission.READ)
    return [item.experience_id for item in store.retrieve(_q(), caller_id="witness")] == ["e1"]


@pytest.mark.parametrize("operation", sorted(_OPERATIONS))
@pytest.mark.parametrize("caller", ["stranger", "pub", "", "   "])
def test_an_operation_without_a_grant_is_refused_and_changes_nothing(
    store: _Store, operation: str, caller: str
) -> None:
    with pytest.raises(ExperienceAuthorizationDenied):
        _OPERATIONS[operation](store, _A, caller)
    assert _still_stored(store)


@pytest.mark.parametrize("operation", sorted(_OPERATIONS))
@pytest.mark.parametrize("scope", [_OTHER, _B], ids=["foreign-tenant", "foreign-workspace"])
def test_a_grant_covers_only_its_tenant_and_workspace(store: _Store, operation: str, scope: ExperienceScope) -> None:
    _grant_ops(store, _A)
    with pytest.raises(ExperienceAuthorizationDenied):
        _OPERATIONS[operation](store, scope, _OPS)
    assert _still_stored(store)


@pytest.mark.parametrize("operation", sorted(_ADMINISTER_OPERATIONS))
def test_read_does_not_grant_administration(store: _Store, operation: str) -> None:
    store.grant(_A, _OPS, ExperiencePermission.READ)
    with pytest.raises(ExperienceAuthorizationDenied):
        _ADMINISTER_OPERATIONS[operation](store, _A, _OPS)
    assert _still_stored(store)


@pytest.mark.parametrize("operation", sorted(_OPERATIONS))
def test_a_revoked_grant_is_refused(store: _Store, operation: str) -> None:
    _grant_ops(store, _A)
    permission = ExperiencePermission.READ if operation in _READ_OPERATIONS else ExperiencePermission.ADMINISTER
    assert store.revoke(_A, _OPS, permission)
    assert not store.revoke(_A, _OPS, permission)
    with pytest.raises(ExperienceAuthorizationDenied):
        _OPERATIONS[operation](store, _A, _OPS)
    assert _still_stored(store)


def test_a_revoked_publisher_cannot_publish(store: _Store) -> None:
    assert store.revoke(_A, "pub", ExperiencePermission.PUBLISH)
    with pytest.raises(ExperienceAuthorizationDenied):
        store.publish(_req(eid="e2"))


def test_the_in_memory_record_status_needs_a_read_grant() -> None:
    service = InMemoryTrustedExperienceService(authorized_publishers={_A: frozenset({"pub"})})
    service.publish(_req())
    with pytest.raises(ExperienceAuthorizationDenied):
        service.status_of(_A, "e1", caller_id="pub")
    service.grant(_A, _OPS, ExperiencePermission.READ)
    assert service.status_of(_A, "e1", caller_id=_OPS) is ExperienceRecordStatus.TRUSTED


def test_the_caller_bound_quality_view_is_checked_on_every_call(store: _Store) -> None:
    _grant_ops(store, _A)
    bound = CallerBoundExperienceQuality(store, caller_id=_OPS)
    assert bound.contradictions(_A) == ()
    store.revoke(_A, _OPS, ExperiencePermission.READ)
    with pytest.raises(ExperienceAuthorizationDenied):
        bound.contradictions(_A)
    with pytest.raises(ExperienceAuthorizationDenied):
        CallerBoundExperienceQuality(store, caller_id=" ")


def test_a_grant_row_written_before_permissions_means_publish_only(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as connection:
        connection.execute(
            "CREATE TABLE trusted_experience_grants (tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, "
            "publisher_id TEXT NOT NULL, PRIMARY KEY (tenant_id, workspace_id, publisher_id))"
        )
        connection.execute("INSERT INTO trusted_experience_grants VALUES (?, ?, ?)", ("tenant-a", "ws-a", "pub"))
    connection.close()
    service = SQLiteTrustedExperienceService(str(db))
    service.publish(_req())
    for operation in _OPERATIONS.values():
        with pytest.raises(ExperienceAuthorizationDenied):
            operation(service, _A, "pub")
    service.close()
