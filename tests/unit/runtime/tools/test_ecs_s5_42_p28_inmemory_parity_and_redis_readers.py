# © Artur Czarnecki. All rights reserved.
"""ECS-S5-42-P28 F1 and F2: in-memory/SQLite redrive parity; Redis readers apply the legacy-key guard.

No live Redis: a fake client records the commands. Real Redis was NOT exercised.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.idempotency_store import (
    SCHEMA_TOOL_IDEMPOTENCY_LEDGER_V1,
    ClaimOutcome,
    IdempotencyOperationConflictError,
    IdempotencyStore,
    InvocationOperationIdentity,
    InvocationStatus,
    PreEffectSuspendedWorkRecoveryAuthority,
)
from intergrax.distributed.providers.redis_idempotency_store import RedisIdempotencyStore
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_IDENTITY = InvocationOperationIdentity(tool_id="tool.a", operation_fingerprint="sha256:" + "a" * 64)
_AUTH = PreEffectSuspendedWorkRecoveryAuthority(owner_id="worker-1", fence=1)

# (factory, expire_lease): expire_lease rewrites the stored lease into the past.


def _memory(tmp_path: Path) -> tuple[IdempotencyStore, Callable[[], None]]:
    store = InMemoryIdempotencyStore()

    def expire() -> None:
        for entry in store._store.values():  # noqa: SLF001
            assert entry.claim is not None
            entry.claim = entry.claim.model_copy(update={"lease_expires_at": datetime.now(UTC) - timedelta(seconds=5)})

    return store, expire


def _sqlite(tmp_path: Path) -> tuple[IdempotencyStore, Callable[[], None]]:
    db = str(tmp_path / "ledger.sqlite3")
    store = SQLiteIdempotencyStore(db)

    def expire() -> None:
        conn = sqlite3.connect(db)
        try:
            past = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
            conn.execute("UPDATE idempotency_ledger SET lease_expires_at = ?", (past,))
            conn.commit()
        finally:
            conn.close()

    return store, expire


@pytest.fixture(params=[_memory, _sqlite], ids=["in_memory", "sqlite"])
def parity(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[IdempotencyStore, Callable[[], None]]:
    return request.param(tmp_path)


def _admitted(store: IdempotencyStore) -> Any:
    res = store.claim("t", "k", "owner-a", 60, _IDENTITY)
    assert res.outcome is ClaimOutcome.ACQUIRED and res.claim is not None
    store.admit_external_effect_may_have_started_with_claim("t", "k", res.claim)
    return res.claim


def _redrive(store: IdempotencyStore) -> bool:
    return store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
        "t", "k", _IDENTITY, recovery_authority=_AUTH
    )


def test_redrive_refuses_started_row_with_live_lease(parity: Any) -> None:
    store, _expire = parity
    _admitted(store)
    assert _redrive(store) is False
    assert store.get_status("t", "k") is InvocationStatus.STARTED
    assert store.external_effect_may_have_started("t", "k") is True


def test_redrive_clears_expired_started_row_and_allows_new_claim(parity: Any) -> None:
    store, expire = parity
    _admitted(store)
    expire()
    assert _redrive(store) is True
    assert store.get_status("t", "k") is None
    assert store.claim("t", "k", "owner-b", 60, _IDENTITY).outcome is ClaimOutcome.ACQUIRED


def test_redrive_does_not_touch_started_row_without_admission_flag(parity: Any) -> None:
    store, expire = parity
    res = store.claim("t", "k", "owner-a", 60, _IDENTITY)
    assert res.claim is not None
    expire()
    assert _redrive(store) is False
    assert store.get_status("t", "k") is InvocationStatus.STARTED


def test_redrive_still_clears_uncertain_row(parity: Any) -> None:
    store, _expire = parity
    claim = _admitted(store)
    store.mark_uncertain_with_claim("t", "k", claim)
    assert _redrive(store) is True
    assert store.get_status("t", "k") is None


# --------------------------------------------------------------------------- Redis readers (F2)


class _ReaderRedis:
    def __init__(self, rows: dict[str, dict[Any, Any]] | None = None) -> None:
        self.rows = rows or {}
        self.exists_calls: list[str] = []

    def register_script(self, _text: str) -> Any:
        return lambda **_k: 0

    def hgetall(self, key: str) -> dict[Any, Any]:
        return dict(self.rows.get(key, {}))

    def exists(self, key: str) -> int:
        self.exists_calls.append(key)
        return 1 if key in self.rows else 0


_LEGACY_TENANT = "a:b"
_LEGACY_KEY = "idempotency:a:b:k"
_NEW_KEY = "idempotency:a%3Ab:k"


@pytest.mark.parametrize(
    "reader",
    [
        lambda s: s.get_status(_LEGACY_TENANT, "k"),
        lambda s: s.get_completed_result(_LEGACY_TENANT, "k"),
        lambda s: s.external_effect_may_have_started(_LEGACY_TENANT, "k"),
    ],
    ids=["get_status", "get_completed_result", "external_effect_may_have_started"],
)
def test_redis_readers_fail_closed_when_only_a_legacy_row_exists(reader: Callable[[Any], Any]) -> None:
    fake = _ReaderRedis({_LEGACY_KEY: {b"status": b"completed", b"result_blob": b"x"}})
    with pytest.raises(IdempotencyOperationConflictError, match="legacy"):
        reader(RedisIdempotencyStore(fake))
    assert fake.exists_calls == [_LEGACY_KEY]


def test_redis_readers_answer_none_when_no_row_anywhere() -> None:
    store = RedisIdempotencyStore(_ReaderRedis())
    assert store.get_status(_LEGACY_TENANT, "k") is None
    assert store.get_completed_result(_LEGACY_TENANT, "k") is None
    assert store.external_effect_may_have_started(_LEGACY_TENANT, "k") is False


def test_redis_readers_do_not_probe_legacy_key_for_plain_tenant() -> None:
    fake = _ReaderRedis()
    assert RedisIdempotencyStore(fake).get_status("plain", "k") is None
    assert fake.exists_calls == []


def test_redis_readers_use_current_row_without_probing_legacy_key() -> None:
    fake = _ReaderRedis(
        {_NEW_KEY: {b"status": b"started", b"schema_version": SCHEMA_TOOL_IDEMPOTENCY_LEDGER_V1.encode()}}
    )
    assert RedisIdempotencyStore(fake).get_status(_LEGACY_TENANT, "k") is InvocationStatus.STARTED
    assert fake.exists_calls == []
