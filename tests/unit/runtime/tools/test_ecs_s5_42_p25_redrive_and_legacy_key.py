# © Artur Czarnecki. All rights reserved.
"""ECS-S5-42-P25 F3 and F5: redrive reconcile refuses a live lease and is one atomic Redis script; legacy key guard.

No live Redis: a recording fake client proves the call shape and the script text. Real Redis was NOT exercised.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    IdempotencyOperationConflictError,
    InvocationOperationIdentity,
    InvocationStatus,
    PreEffectSuspendedWorkRecoveryAuthority,
)
from intergrax.distributed.providers.redis_idempotency_store import RedisIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_IDENTITY = InvocationOperationIdentity(tool_id="tool.a", operation_fingerprint="sha256:" + "a" * 64)
_AUTH = PreEffectSuspendedWorkRecoveryAuthority(owner_id="worker-1", fence=1)


class _Out(BaseModel):
    result: int


# --------------------------------------------------------------------------- SQLite (F3)


def _expire_lease(db: str) -> None:
    conn = sqlite3.connect(db)
    try:
        past = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
        conn.execute("UPDATE idempotency_ledger SET lease_expires_at = ?", (past,))
        conn.commit()
    finally:
        conn.close()


def _started_admitted(tmp_path: Path) -> tuple[SQLiteIdempotencyStore, str, Any]:
    db = str(tmp_path / "ledger.sqlite3")
    store = SQLiteIdempotencyStore(db)
    res = store.claim("t", "k", "owner-a", 60, _IDENTITY)
    assert res.outcome is ClaimOutcome.ACQUIRED and res.claim is not None
    store.admit_external_effect_may_have_started_with_claim("t", "k", res.claim)
    return store, db, res.claim


def test_sqlite_redrive_refuses_started_row_with_live_lease(tmp_path: Path) -> None:
    store, _db, _claim = _started_admitted(tmp_path)
    assert (
        store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            "t", "k", _IDENTITY, recovery_authority=_AUTH
        )
        is False
    )
    assert store.get_status("t", "k") is InvocationStatus.STARTED
    assert store.external_effect_may_have_started("t", "k") is True


def test_sqlite_redrive_still_clears_expired_started_row_and_allows_new_claim(tmp_path: Path) -> None:
    store, db, _claim = _started_admitted(tmp_path)
    _expire_lease(db)
    assert (
        store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            "t", "k", _IDENTITY, recovery_authority=_AUTH
        )
        is True
    )
    assert store.get_status("t", "k") is None
    again = store.claim("t", "k", "owner-b", 60, _IDENTITY)
    assert again.outcome is ClaimOutcome.ACQUIRED


def test_sqlite_redrive_still_clears_uncertain_row(tmp_path: Path) -> None:
    store, _db, claim = _started_admitted(tmp_path)
    store.mark_uncertain_with_claim("t", "k", claim)
    assert (
        store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            "t", "k", _IDENTITY, recovery_authority=_AUTH
        )
        is True
    )
    assert store.get_status("t", "k") is None


def test_sqlite_redrive_identity_mismatch_still_fails_closed(tmp_path: Path) -> None:
    store, db, _claim = _started_admitted(tmp_path)
    _expire_lease(db)
    other = InvocationOperationIdentity(tool_id="tool.a", operation_fingerprint="sha256:" + "b" * 64)
    with pytest.raises(IdempotencyOperationConflictError):
        store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive("t", "k", other, recovery_authority=_AUTH)
    assert store.get_status("t", "k") is InvocationStatus.STARTED


def test_sqlite_redrive_never_deletes_completed_row(tmp_path: Path) -> None:
    db = str(tmp_path / "ledger.sqlite3")
    store = SQLiteIdempotencyStore(db)
    res = store.claim("t", "k", "o", 60, _IDENTITY)
    assert res.claim is not None
    store.complete_with_claim("t", "k", res.claim, ToolExecutionResult.ok(_Out(result=1)))
    assert (
        store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            "t", "k", _IDENTITY, recovery_authority=_AUTH
        )
        is False
    )
    assert store.get_status("t", "k") is InvocationStatus.COMPLETED


# --------------------------------------------------------------------------- Redis (F3, F5)


class _Script:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []
        self.result: Any = 0

    def __call__(self, *, keys: list[str], args: list[Any]) -> Any:
        self.calls.append({"keys": list(keys), "args": list(args)})
        return self.result


class _ScriptOnlyRedis:
    """Records scripts; any non-script command (read-then-delete) is a test failure."""

    def __init__(self) -> None:
        self.scripts: list[_Script] = []
        self.commands: list[str] = []

    def register_script(self, text: str) -> _Script:
        script = _Script(text)
        self.scripts.append(script)
        return script

    def hgetall(self, *_a: Any, **_k: Any) -> Any:
        self.commands.append("hgetall")
        return {}

    def delete(self, *_a: Any, **_k: Any) -> Any:
        self.commands.append("delete")
        return 0

    def hget(self, *_a: Any, **_k: Any) -> Any:
        self.commands.append("hget")
        return None


def _redrive_script(store: RedisIdempotencyStore) -> _Script:
    script = store._reconcile_redrive_script  # noqa: SLF001
    assert isinstance(script, _Script)
    return script


def test_redis_redrive_is_one_atomic_script_call_without_python_side_read_or_delete() -> None:
    fake = _ScriptOnlyRedis()
    store = RedisIdempotencyStore(fake)
    script = _redrive_script(store)
    script.result = 1
    assert (
        store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            "t", "k", _IDENTITY, recovery_authority=_AUTH
        )
        is True
    )
    assert fake.commands == []
    assert len(script.calls) == 1
    assert script.calls[0]["keys"] == [RedisIdempotencyStore._ledger_key("t", "k")]  # noqa: SLF001
    assert script.calls[0]["args"][:2] == ["tool.a", "sha256:" + "a" * 64]


@pytest.mark.parametrize(("code", "expected"), [(0, False), (1, True), (4, False)])
def test_redis_redrive_maps_script_result(code: int, expected: bool) -> None:
    store = RedisIdempotencyStore(_ScriptOnlyRedis())
    _redrive_script(store).result = code
    assert (
        store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            "t", "k", _IDENTITY, recovery_authority=_AUTH
        )
        is expected
    )


def test_redis_redrive_identity_conflict_raises() -> None:
    store = RedisIdempotencyStore(_ScriptOnlyRedis())
    _redrive_script(store).result = 2
    with pytest.raises(IdempotencyOperationConflictError):
        store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            "t", "k", _IDENTITY, recovery_authority=_AUTH
        )


def test_redis_redrive_lua_checks_schema_identity_status_flag_and_lease_before_every_del() -> None:
    text = _redrive_script(RedisIdempotencyStore(_ScriptOnlyRedis())).text
    dels = [m.start() for m in re.finditer(r'redis\.call\("DEL"', text)]
    assert len(dels) == 2
    for needle in ('"schema_version"', '"operation_tool_id"', '"operation_fingerprint"', '"status"'):
        assert text.index(needle) < dels[0]
    # The STARTED-only DEL comes after the admission flag and the live-lease check.
    assert text.index('"external_effect_may_have_started"') < dels[1]
    assert text.index('"lease_expires_at"') < dels[1]
    assert text.index('"lease_expires_at"') > dels[0]
    assert re.search(r"lease_expires_at > ARGV\[3\] then\s+return 4", text)


def _claim_script(store: RedisIdempotencyStore) -> _Script:
    script = store._claim_script  # noqa: SLF001
    assert isinstance(script, _Script)
    return script


def test_redis_claim_passes_legacy_key_only_when_it_differs() -> None:
    store = RedisIdempotencyStore(_ScriptOnlyRedis())
    script = _claim_script(store)
    script.result = ["1", "o", datetime.now(UTC).isoformat(), "1", ""]

    store.claim("plain-tenant", "k", "o", 30)
    assert script.calls[-1]["keys"] == ["idempotency:plain-tenant:k"]

    store.claim("a:b", "k", "o", 30)
    assert script.calls[-1]["keys"] == ["idempotency:a%3Ab:k", "idempotency:a:b:k"]

    store.claim("50%", "k", "o", 30)
    assert script.calls[-1]["keys"] == ["idempotency:50%25:k", "idempotency:50%:k"]


def test_redis_claim_fails_closed_when_a_legacy_row_exists() -> None:
    store = RedisIdempotencyStore(_ScriptOnlyRedis())
    _claim_script(store).result = ["7", "", "", "", ""]
    with pytest.raises(IdempotencyOperationConflictError, match="legacy"):
        store.claim("a:b", "k", "o", 30)


def test_redis_claim_lua_checks_the_legacy_key_before_creating_a_row() -> None:
    text = _claim_script(RedisIdempotencyStore(_ScriptOnlyRedis())).text
    guard = text.index('redis.call("EXISTS", KEYS[2])')
    first_write = text.index('redis.call("HSET", KEYS[1]')
    assert guard < first_write
    assert 'return {"7"' in text
