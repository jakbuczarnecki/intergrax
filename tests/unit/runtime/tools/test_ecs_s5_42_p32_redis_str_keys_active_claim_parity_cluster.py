# © Artur Czarnecki. All rights reserved.
"""ECS-S5-42-P32: Redis str-keyed hashes (V3-INFO-N1), active-claim parity (V3-INFO-N9), cluster claim.

No live Redis or Redis Cluster: fake clients only. Real Redis and Cluster were NOT exercised.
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
)
from intergrax.distributed.providers.redis_idempotency_store import (
    RedisClusterLegacyGuardError,
    RedisIdempotencyStore,
)
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ID_A = InvocationOperationIdentity(tool_id="tool.a", operation_fingerprint="sha256:" + "a" * 64)
_ID_B = InvocationOperationIdentity(tool_id="tool.b", operation_fingerprint="sha256:" + "b" * 64)
_SCHEMA = SCHEMA_TOOL_IDEMPOTENCY_LEDGER_V1


class _Out(BaseModel):
    result: int


# --------------------------------------------------------------------------- fakes


class _HashRedis:
    """Hash-only fake. ``str_keys`` mimics ``decode_responses=True``. Scripts are no-ops."""

    def __init__(self, rows: dict[str, dict[str, str]] | None = None, *, str_keys: bool = True) -> None:
        self.rows = rows or {}
        self.str_keys = str_keys

    def register_script(self, _text: str) -> Any:
        return lambda **_k: 0

    def hgetall(self, key: str) -> dict[Any, Any]:
        row = self.rows.get(key, {})
        if self.str_keys:
            return dict(row)
        return {k.encode(): v.encode() for k, v in row.items()}

    def hget(self, key: str, field: str) -> Any:
        return self.rows.get(key, {}).get(field)

    def exists(self, key: str) -> int:
        return 1 if key in self.rows else 0


def _completed_row(result: ToolExecutionResult[Any]) -> dict[str, str]:
    return {
        "status": "completed",
        "schema_version": _SCHEMA,
        "result_blob": RedisIdempotencyStore._serialize_result(result),  # noqa: SLF001
    }


# --------------------------------------------------------------------------- V3-INFO-N1


@pytest.mark.parametrize("str_keys", [True, False], ids=["str_keys", "bytes_keys"])
def test_get_status_reads_an_existing_row_in_both_key_forms(str_keys: bool) -> None:
    fake = _HashRedis({"idempotency:t:k": {"status": "started", "schema_version": _SCHEMA}}, str_keys=str_keys)
    assert RedisIdempotencyStore(fake).get_status("t", "k") is InvocationStatus.STARTED


@pytest.mark.parametrize("str_keys", [True, False], ids=["str_keys", "bytes_keys"])
def test_get_completed_result_reads_an_existing_row_in_both_key_forms(str_keys: bool) -> None:
    result = ToolExecutionResult[_Out](data=_Out(result=7), error=None)
    fake = _HashRedis({"idempotency:t:k": _completed_row(result)}, str_keys=str_keys)
    got = RedisIdempotencyStore(fake).get_completed_result("t", "k")
    assert got is not None and got.data == _Out(result=7)


def test_get_completed_result_of_a_started_str_keyed_row_is_none_not_absent_by_accident() -> None:
    fake = _HashRedis({"idempotency:t:k": {"status": "started", "schema_version": _SCHEMA}})
    assert RedisIdempotencyStore(fake).get_completed_result("t", "k") is None


def test_completed_str_keyed_row_without_blob_is_corruption_not_none() -> None:
    fake = _HashRedis({"idempotency:t:k": {"status": "completed", "schema_version": _SCHEMA}})
    with pytest.raises(RuntimeError, match="without result_blob"):
        RedisIdempotencyStore(fake).get_completed_result("t", "k")


@pytest.mark.parametrize("str_keys", [True, False], ids=["str_keys", "bytes_keys"])
def test_external_effect_flag_is_read_in_both_key_forms(str_keys: bool) -> None:
    row = {"status": "started", "schema_version": _SCHEMA, "external_effect_may_have_started": "1"}
    fake = _HashRedis({"idempotency:t:k": row}, str_keys=str_keys)
    assert RedisIdempotencyStore(fake).external_effect_may_have_started("t", "k") is True


def test_record_completed_sees_a_str_keyed_started_row() -> None:
    """record_completed also read bytes keys only; with str keys it saw no owner and refused a valid row."""
    lease = (datetime.now(UTC) + timedelta(seconds=60)).isoformat()
    row = {"status": "started", "schema_version": _SCHEMA, "owner_id": "o", "lease_expires_at": lease, "fence": "3"}
    calls: list[list[Any]] = []

    class _Fake(_HashRedis):
        def register_script(self, text: str) -> Any:
            if "completed_ttl_seconds" in text:
                return lambda *, keys, args: calls.append(args) or 1
            return lambda **_k: 0

    store = RedisIdempotencyStore(_Fake({"idempotency:t:k": row}))
    store.record_completed("t", "k", ToolExecutionResult[_Out](data=_Out(result=1), error=None))
    assert calls and calls[0][0] == "o" and calls[0][1] == "3"


# --------------------------------------------------------------------------- V3-INFO-N9


class _ClaimRedis:
    """Emulates the live-lease branch of the claim script over a dict (identity first, as in the Lua)."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, str]] = {}

    def register_script(self, text: str) -> Any:
        if "legacy-key row present" not in text:
            return lambda **_k: 0
        return self._claim

    def _claim(self, *, keys: list[str], args: list[Any]) -> list[str]:
        owner, lease, _now, op_tool, op_fp = args
        row = self.rows.get(keys[0])
        if row is None:
            self.rows[keys[0]] = {"owner_id": owner, "tool": op_tool, "fp": op_fp, "lease": lease}
            return ["1", owner, lease, "1", ""]
        if (row["tool"], row["fp"]) != (op_tool, op_fp):
            return ["5", "", "", "", ""]
        if row["owner_id"] == owner:
            return ["1", owner, row["lease"], "1", ""]
        return ["3", row["owner_id"], row["lease"], "1", ""]


def _memory(tmp_path: Path) -> IdempotencyStore:
    return InMemoryIdempotencyStore()


def _sqlite(tmp_path: Path) -> IdempotencyStore:
    return SQLiteIdempotencyStore(str(tmp_path / "ledger.sqlite3"))


def _redis(tmp_path: Path) -> IdempotencyStore:
    return RedisIdempotencyStore(_ClaimRedis())


@pytest.fixture(params=[_memory, _sqlite, _redis], ids=["in_memory", "sqlite", "redis_fake"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> IdempotencyStore:
    factory: Callable[[Path], IdempotencyStore] = request.param
    return factory(tmp_path)


def test_live_claim_of_another_owner_under_a_different_operation_conflicts_in_every_store(
    store: IdempotencyStore,
) -> None:
    first = store.claim("t", "k", "owner-a", 60, _ID_A)
    assert first.outcome is ClaimOutcome.ACQUIRED

    # Contract: a different logical operation under the same key fails closed, before ownership is judged.
    with pytest.raises(IdempotencyOperationConflictError):
        store.claim("t", "k", "owner-b", 60, _ID_B)
    with pytest.raises(IdempotencyOperationConflictError):
        store.claim("t", "k", "owner-a", 60, _ID_B)

    # Same operation by another owner is still plainly blocked; the holder keeps its claim.
    assert store.claim("t", "k", "owner-b", 60, _ID_A).outcome is ClaimOutcome.BLOCKED_ACTIVE
    assert store.claim("t", "k", "owner-a", 60, _ID_A).outcome is ClaimOutcome.ACQUIRED


@pytest.mark.parametrize("factory", [_memory, _sqlite], ids=["in_memory", "sqlite"])
def test_settled_row_with_a_different_operation_keeps_its_behaviour(
    factory: Callable[[Path], IdempotencyStore], tmp_path: Path
) -> None:
    store = factory(tmp_path)
    res = store.claim("t", "k", "owner-a", 60, _ID_A)
    assert res.claim is not None
    store.complete_with_claim("t", "k", res.claim, ToolExecutionResult[_Out](data=_Out(result=1), error=None))
    with pytest.raises(IdempotencyOperationConflictError):
        store.claim("t", "k", "owner-b", 60, _ID_B)
    assert store.claim("t", "k", "owner-b", 60, _ID_A).outcome is ClaimOutcome.REPLAY_COMPLETED


@pytest.mark.parametrize("factory", [_memory, _sqlite], ids=["in_memory", "sqlite"])
def test_expired_claim_with_a_different_operation_still_becomes_uncertain(
    factory: Callable[[Path], IdempotencyStore], tmp_path: Path
) -> None:
    store = factory(tmp_path)
    store.claim("t", "k", "owner-a", 60, _ID_A)
    if isinstance(store, InMemoryIdempotencyStore):
        for entry in store._store.values():  # noqa: SLF001
            assert entry.claim is not None
            entry.claim = entry.claim.model_copy(update={"lease_expires_at": datetime.now(UTC) - timedelta(seconds=5)})
    else:
        conn = sqlite3.connect(str(tmp_path / "ledger.sqlite3"))
        conn.execute(
            "UPDATE idempotency_ledger SET lease_expires_at = ?",
            ((datetime.now(UTC) - timedelta(seconds=5)).isoformat(),),
        )
        conn.commit()
        conn.close()
    assert store.claim("t", "k", "owner-b", 60, _ID_B).outcome is ClaimOutcome.UNCERTAIN


def test_redis_lua_checks_identity_before_ownership_in_the_live_lease_branch() -> None:
    text = ""

    class _Capture(_HashRedis):
        def register_script(self, script: str) -> Any:
            nonlocal text
            if "legacy-key row present" in script:
                text = script
            return lambda **_k: 0

    RedisIdempotencyStore(_Capture())
    live = text.index("if lease_expires_at > ARGV[3] then")
    assert live < text.index("identity_matches()", live) < text.index("if owner_id == ARGV[1]", live)


# --------------------------------------------------------------------------- R-REDIS-CLUSTER-CLAIM


def _crc16(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _slot(key: str) -> int:
    start = key.find("{")
    if start != -1:
        end = key.find("}", start + 1)
        if end > start + 1:
            key = key[start + 1 : end]
    return _crc16(key.encode()) % 16384


class _ClusterLikeRedis(_ClaimRedis):
    """Rejects any script whose KEYS span more than one hash slot, like a Redis Cluster (CROSSSLOT)."""

    def __init__(self) -> None:
        super().__init__()
        self.script_calls = 0

    def _claim(self, *, keys: list[str], args: list[Any]) -> list[str]:
        self.script_calls += 1
        if len({_slot(k) for k in keys}) > 1:
            raise RuntimeError("CROSSSLOT Keys in request don't hash to the same slot")
        return super()._claim(keys=keys, args=args)


class RedisCluster(_ClusterLikeRedis):
    """Named like the redis-py cluster client so the store detects it before any command."""


def test_cluster_rejects_the_two_key_script_as_the_fake_models_it() -> None:
    assert _slot("idempotency:a%3Ab:k") != _slot("idempotency:a:b:k")
    with pytest.raises(RuntimeError, match="CROSSSLOT"):
        _ClusterLikeRedis()._claim(keys=["idempotency:a%3Ab:k", "idempotency:a:b:k"], args=["o", "l", "n", "", ""])  # noqa: SLF001


@pytest.mark.parametrize("client_cls", [RedisCluster, _ClusterLikeRedis], ids=["detected_cluster", "crossslot_error"])
def test_cluster_claim_with_differing_legacy_key_fails_closed_before_any_row(client_cls: type) -> None:
    fake = client_cls()
    with pytest.raises(RedisClusterLegacyGuardError) as info:
        RedisIdempotencyStore(fake).claim("a:b", "k", "owner", 30, _ID_A)
    assert isinstance(info.value, IdempotencyOperationConflictError)
    assert fake.rows == {}


def test_cluster_detected_client_does_not_even_run_the_script() -> None:
    fake = RedisCluster()
    with pytest.raises(RedisClusterLegacyGuardError):
        RedisIdempotencyStore(fake).claim("50%", "k", "owner", 30)
    assert fake.script_calls == 0


@pytest.mark.parametrize("client_cls", [RedisCluster, _ClusterLikeRedis], ids=["detected_cluster", "crossslot_error"])
def test_cluster_claim_without_a_legacy_key_is_single_key_and_works(client_cls: type) -> None:
    fake = client_cls()
    res = RedisIdempotencyStore(fake).claim("plain", "k", "owner", 30, _ID_A)
    assert res.outcome is ClaimOutcome.ACQUIRED
    assert list(fake.rows) == ["idempotency:plain:k"]


def test_other_script_errors_are_not_masked_as_the_cluster_error() -> None:
    class _Broken(_ClaimRedis):
        def _claim(self, *, keys: list[str], args: list[Any]) -> list[str]:
            raise RuntimeError("connection reset")

    with pytest.raises(RuntimeError, match="connection reset"):
        RedisIdempotencyStore(_Broken()).claim("a:b", "k", "owner", 30)


def test_single_node_client_keeps_the_atomic_two_key_script() -> None:
    fake = _ClaimRedis()
    seen: list[list[str]] = []
    original = fake._claim  # noqa: SLF001

    def spy(*, keys: list[str], args: list[Any]) -> list[str]:
        seen.append(list(keys))
        return original(keys=keys, args=args)

    fake._claim = spy  # type: ignore[method-assign]  # noqa: SLF001
    RedisIdempotencyStore(fake).claim("a:b", "k", "owner", 30)
    assert seen == [["idempotency:a%3Ab:k", "idempotency:a:b:k"]]
