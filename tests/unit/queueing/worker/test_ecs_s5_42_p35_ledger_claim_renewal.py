# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""ECS-S5-42-P35: the ledger claim of a logical task handler is renewed while the handler runs.

Time is injected: the stores and ``execute_logical_task`` read ``datetime`` from their own module, so a
test replaces it with a controllable clock. The beat interval is injected too, so no test sleeps for a
lease to run out.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    IdempotencyStore,
    InvocationClaim,
    InvocationOperationIdentity,
    InvocationStatus,
)
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.distributed.providers import redis_idempotency_store as redis_module
from intergrax.distributed.providers.redis_idempotency_store import RedisIdempotencyStore
from intergrax.queueing.contracts.task_queue import TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.queueing.providers.document_store.colocated_worker import DocumentStoreTaskWorker
from intergrax.queueing.worker import execution as execution_module
from intergrax.queueing.worker.execution import RetryableHandlerError, execute_logical_task
from intergrax.queueing.worker.ledger_claim_heartbeat import LedgerClaimHeartbeat
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.background_execution.admission_wiring import (
    wire_background_execution_admission_dependencies,
)
from intergrax.runtime.background_execution.bootstrap import (
    BackgroundExecutionIdentity,
    bootstrap_background_execution,
)
from intergrax.runtime.background_execution.identity_persistence import (
    KvBackgroundExecutionIdentityPersistence,
)
from intergrax.runtime.background_execution.transport_ref import BackgroundTransportExecutionRef
from intergrax.runtime.observability.document_store_causal_evidence_persistence import (
    wire_causal_evidence_persistence,
)
from intergrax.runtime.tools import in_memory_idempotency_store as in_memory_module
from intergrax.runtime.tools import sqlite_idempotency_store as sqlite_module
from intergrax.runtime.tools.in_memory_idempotency_store import InMemoryIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

pytestmark = pytest.mark.unit

_BEAT_THREAD = "intergrax-ledger-claim-heartbeat"
_ROW_BEAT_THREAD = "intergrax-document-store-task-lease-heartbeat"
_LEASE = 10
_SCHEMA = "tool_idempotency_ledger.v1"
_IDENTITY = InvocationOperationIdentity(tool_id="tool.a", operation_fingerprint="sha256:" + "a" * 64)


class _Out(BaseModel):
    value: str = "ok"


# --------------------------------------------------------------------------- clock


class _Clock:
    """Controllable wall clock; the offset is one float, assigned by the test or handler thread."""

    def __init__(self) -> None:
        self._start = datetime.now(UTC)
        self.offset = 0.0

    def now(self) -> datetime:
        return self._start + timedelta(seconds=self.offset)

    def advance(self, seconds: float) -> None:
        self.offset = self.offset + seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()

    class _FakeDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return fake.now()

    for module in (in_memory_module, sqlite_module, redis_module, execution_module):
        monkeypatch.setattr(module, "datetime", _FakeDatetime)
    return fake


# --------------------------------------------------------------------------- redis fake


class _ScriptRedis:
    """Hash fake whose scripts emulate the claim, complete and renewal Lua scripts over a dict."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, str]] = {}
        self.script_texts: list[str] = []

    def register_script(self, text: str) -> Any:
        self.script_texts.append(text)
        if "legacy-key row present" in text:
            return self._claim
        if "proposed lease_expires_at" in text:
            return self._renew
        if "completed_ttl_seconds" in text:
            return self._complete
        return lambda **_k: 0

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.rows.get(key, {}))

    def hget(self, key: str, field: str) -> Any:
        return self.rows.get(key, {}).get(field)

    def exists(self, key: str) -> int:
        return 1 if key in self.rows else 0

    def _claim(self, *, keys: list[str], args: list[Any]) -> list[str]:
        owner, lease, now, tool, fp = args
        row = self.rows.get(keys[0])
        if row is None:
            self.rows[keys[0]] = {
                "status": "started",
                "owner_id": owner,
                "lease_expires_at": lease,
                "fence": "1",
                "operation_tool_id": tool,
                "operation_fingerprint": fp,
                "external_effect_may_have_started": "0",
                "schema_version": _SCHEMA,
            }
            return ["1", owner, lease, "1", ""]
        if row["status"] == "completed":
            return ["2", "", "", "", row.get("result_blob", "")]
        if row["status"] == "uncertain":
            return ["4", "", "", "", ""]
        if row["lease_expires_at"] > now:
            if row["owner_id"] == owner:
                return ["1", owner, row["lease_expires_at"], row["fence"], ""]
            return ["3", row["owner_id"], row["lease_expires_at"], row["fence"], ""]
        row["status"] = "uncertain"
        return ["4", row["owner_id"], row["lease_expires_at"], row["fence"], ""]

    def _complete(self, *, keys: list[str], args: list[Any]) -> int:
        owner, fence, blob, _ttl, now = args
        row = self.rows.get(keys[0])
        if row is None:
            return 0
        if row["status"] != "started" or row["owner_id"] != owner or row["fence"] != fence:
            return 2
        if row["lease_expires_at"] <= now:
            return 2
        row.update(status="completed", result_blob=blob)
        return 1

    def _renew(self, *, keys: list[str], args: list[Any]) -> list[Any]:
        owner, fence, now, proposed = args
        row = self.rows.get(keys[0])
        if row is None:
            return [0, ""]
        if row["status"] != "started" or row["owner_id"] != owner or row["fence"] != fence:
            return [2, ""]
        if row["lease_expires_at"] <= now:
            return [2, ""]
        if proposed > row["lease_expires_at"]:
            row["lease_expires_at"] = proposed
        return [1, row["lease_expires_at"]]


# --------------------------------------------------------------------------- stores


def _memory(tmp_path: Path) -> IdempotencyStore:
    return InMemoryIdempotencyStore()


def _sqlite(tmp_path: Path) -> IdempotencyStore:
    return SQLiteIdempotencyStore(str(tmp_path / "ledger.sqlite3"))


def _redis(tmp_path: Path) -> IdempotencyStore:
    return RedisIdempotencyStore(_ScriptRedis())


_DURABLE_FACTORIES = [_memory, _sqlite]
_ALL_FACTORIES = [_memory, _sqlite, _redis]


@pytest.fixture(params=_ALL_FACTORIES, ids=["in_memory", "sqlite", "redis_fake"])
def store(request: pytest.FixtureRequest, tmp_path: Path, clock: _Clock) -> IdempotencyStore:
    factory: Callable[[Path], IdempotencyStore] = request.param
    return factory(tmp_path)


@pytest.fixture(params=_DURABLE_FACTORIES, ids=["in_memory", "sqlite"])
def real_store(request: pytest.FixtureRequest, tmp_path: Path, clock: _Clock) -> IdempotencyStore:
    factory: Callable[[Path], IdempotencyStore] = request.param
    return factory(tmp_path)


def _acquire(store: IdempotencyStore, key: str = "k", owner: str = "o1", lease: int = _LEASE) -> InvocationClaim:
    result = store.claim("t", key, owner, lease, operation_identity=_IDENTITY)
    assert result.outcome is ClaimOutcome.ACQUIRED and result.claim is not None
    return result.claim


def _stored_lease(store: IdempotencyStore, key: str, owner: str) -> datetime:
    """The lease end the store holds, read through a same-owner claim (live lease only)."""
    result = store.claim("t", key, owner, 1, operation_identity=_IDENTITY)
    assert result.outcome is ClaimOutcome.ACQUIRED and result.claim is not None
    return result.claim.lease_expires_at


# --------------------------------------------------------------------------- port parity


def test_renewal_moves_only_the_lease_end_and_the_next_claim_carries_it(store: IdempotencyStore, clock: _Clock) -> None:
    claim = _acquire(store)
    clock.advance(4)

    renewed = store.renew_lease_with_claim("t", "k", claim, _LEASE)

    assert renewed.lease_expires_at == claim.lease_expires_at + timedelta(seconds=4)
    assert (renewed.owner_id, renewed.fence, renewed.key, renewed.tenant_id) == ("o1", claim.fence, "k", "t")
    assert renewed.operation_identity == _IDENTITY
    assert _stored_lease(store, "k", "o1") == renewed.lease_expires_at
    assert store.get_status("t", "k") is InvocationStatus.STARTED


def test_renewal_never_shortens_a_lease(store: IdempotencyStore, clock: _Clock) -> None:
    claim = _acquire(store, lease=100)
    clock.advance(1)

    renewed = store.renew_lease_with_claim("t", "k", claim, 5)

    assert renewed.lease_expires_at == claim.lease_expires_at
    assert _stored_lease(store, "k", "o1") == claim.lease_expires_at


def test_a_stale_owner_or_fence_cannot_renew_and_nothing_is_written(store: IdempotencyStore, clock: _Clock) -> None:
    claim = _acquire(store)
    clock.advance(2)
    before = _stored_lease(store, "k", "o1")

    with pytest.raises(StaleClaimError):
        store.renew_lease_with_claim("t", "k", claim.model_copy(update={"owner_id": "intruder"}), 1000)
    with pytest.raises(StaleClaimError):
        store.renew_lease_with_claim("t", "k", claim.model_copy(update={"fence": claim.fence + 1}), 1000)

    assert _stored_lease(store, "k", "o1") == before


def test_a_renewal_does_not_resurrect_an_expired_claim(store: IdempotencyStore, clock: _Clock) -> None:
    claim = _acquire(store)
    clock.advance(_LEASE + 1)

    with pytest.raises(StaleClaimError):
        store.renew_lease_with_claim("t", "k", claim, 1000)

    # Nothing was written: the dead claim still ends UNCERTAIN, and stays refused afterwards.
    assert store.claim("t", "k", "o2", _LEASE, operation_identity=_IDENTITY).outcome is ClaimOutcome.UNCERTAIN
    with pytest.raises(StaleClaimError):
        store.renew_lease_with_claim("t", "k", claim, 1000)
    with pytest.raises(StaleClaimError):
        store.complete_with_claim("t", "k", claim, ToolExecutionResult.ok(_Out()))


def test_a_missing_settled_or_uncertain_claim_cannot_be_renewed(store: IdempotencyStore, clock: _Clock) -> None:
    claim = _acquire(store)
    with pytest.raises(StaleClaimError):
        store.renew_lease_with_claim("t", "absent", claim, 5)

    store.complete_with_claim("t", "k", claim, ToolExecutionResult.ok(_Out()))
    with pytest.raises(StaleClaimError):
        store.renew_lease_with_claim("t", "k", claim, 5)
    assert store.get_status("t", "k") is InvocationStatus.COMPLETED
    assert store.get_completed_result("t", "k") is not None

    other = _acquire(store, key="k2")
    clock.advance(_LEASE + 1)
    assert store.claim("t", "k2", "o2", _LEASE, operation_identity=_IDENTITY).outcome is ClaimOutcome.UNCERTAIN
    with pytest.raises(StaleClaimError):
        store.renew_lease_with_claim("t", "k2", other, 5)
    assert store.get_status("t", "k2") is InvocationStatus.UNCERTAIN


def test_a_renewal_after_settlement_writes_nothing_and_a_settlement_with_the_old_claim_still_matches(
    store: IdempotencyStore, clock: _Clock
) -> None:
    """The lease end is not part of any store's claim match: owner, fence and a live lease are."""
    claim = _acquire(store)
    clock.advance(3)
    renewed = store.renew_lease_with_claim("t", "k", claim, _LEASE)
    assert renewed.lease_expires_at != claim.lease_expires_at

    # The settlement presents the ORIGINAL claim (older lease end), as a renewal that lands in between
    # would leave it: it is accepted, never falsely refused.
    store.complete_with_claim("t", "k", claim, ToolExecutionResult.ok(_Out()))

    with pytest.raises(StaleClaimError):
        store.renew_lease_with_claim("t", "k", renewed, _LEASE)
    assert store.get_status("t", "k") is InvocationStatus.COMPLETED


@pytest.mark.parametrize("lease", [0, -3])
def test_a_non_positive_lease_is_refused(store: IdempotencyStore, lease: int) -> None:
    claim = _acquire(store)
    with pytest.raises(ValueError):
        store.renew_lease_with_claim("t", "k", claim, lease)


def test_renewal_preserves_effect_admission_and_the_fence(real_store: IdempotencyStore, clock: _Clock) -> None:
    claim = _acquire(real_store)
    real_store.admit_external_effect_may_have_started_with_claim("t", "k", claim)
    clock.advance(2)

    renewed = real_store.renew_lease_with_claim("t", "k", claim, _LEASE)

    assert real_store.external_effect_may_have_started("t", "k") is True
    assert renewed.fence == claim.fence
    with pytest.raises(StaleClaimError):  # still admitted: a pre-effect abandon stays refused
        real_store.abandon_pre_effect_with_claim("t", "k", renewed)


def test_the_redis_script_is_one_atomic_script_that_only_moves_the_lease_end() -> None:
    fake = _ScriptRedis()
    RedisIdempotencyStore(fake)
    (script,) = [t for t in fake.script_texts if "proposed lease_expires_at" in t]

    assert script.count('redis.call("HSET"') == 1
    assert 'redis.call("HSET", KEYS[1], "lease_expires_at", ARGV[4])' in script
    assert "DEL" not in script and "EXPIRE" not in script
    for guard in ('"schema_version"', '"status"', "owner_id ~= ARGV[1]", "fence ~= ARGV[2]", "<= ARGV[3]"):
        assert guard in script
    assert "ARGV[4] > lease_expires_at" in script  # never shortens


def test_the_redis_renewal_keeps_the_legacy_and_tenant_escaped_keys_untouched() -> None:
    fake = _ScriptRedis()
    store = RedisIdempotencyStore(fake)
    tenant = "a:b%c"
    result = store.claim(tenant, "k", "o1", _LEASE)
    assert result.claim is not None

    store.renew_lease_with_claim(tenant, "k", result.claim, _LEASE)

    assert list(fake.rows) == [RedisIdempotencyStore._ledger_key(tenant, "k")]  # noqa: SLF001


# --------------------------------------------------------------------------- execute_logical_task


def _identity() -> BackgroundExecutionIdentity:
    class _KV(DistributedKVStore):
        def __init__(self) -> None:
            self._data: dict[tuple[str, str], bytes] = {}

        def get(self, tenant_id: str, key: str) -> bytes | None:
            return self._data.get((tenant_id, key))

        def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
            self._data[(tenant_id, key)] = value

        def delete(self, tenant_id: str, key: str) -> None:
            self._data.pop((tenant_id, key), None)

        def compare_and_set(
            self, tenant_id: str, key: str, expected: bytes | None, new_value: bytes, *, ttl_seconds: int | None = None
        ) -> bool:
            if self.get(tenant_id, key) != expected:
                return False
            self.set(tenant_id, key, new_value, ttl_seconds=ttl_seconds)
            return True

    return bootstrap_background_execution(
        transport_ref=BackgroundTransportExecutionRef(tenant_id="t1", provider="test", transport_task_id="exec-1"),
        identity_persistence=KvBackgroundExecutionIdentityPersistence(_KV()),
    )


class _Renewals:
    """Spy over ``renew_lease_with_claim``: counts calls, records threads, can fail on demand."""

    def __init__(self, store: IdempotencyStore) -> None:
        self.calls = 0
        self.ok = 0
        self.threads: list[str] = []
        self.fail_with: list[Exception] = []
        self._changed = threading.Condition()
        original = store.renew_lease_with_claim

        def spy(tenant_id: str, key: str, claim: InvocationClaim, lease_seconds: int) -> InvocationClaim:
            with self._changed:
                self.calls += 1
                self.threads.append(threading.current_thread().name)
                self._changed.notify_all()
            if self.fail_with:
                raise self.fail_with.pop(0)
            renewed = original(tenant_id, key, claim, lease_seconds)
            with self._changed:
                self.ok += 1
                self._changed.notify_all()
            return renewed

        store.renew_lease_with_claim = spy  # type: ignore[method-assign]

    def wait_for(self, ok: int, timeout: float = 10.0) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: self.ok >= ok, timeout=timeout)

    def wait_for_calls(self, calls: int, timeout: float = 10.0) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: self.calls >= calls, timeout=timeout)


def _beats() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == _BEAT_THREAD and t.is_alive()]


def _registry(body: Callable[[], None]) -> TaskExecutionRegistry:
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(*, tenant_id, run_id, payload, idempotency_key, execution_identity):  # type: ignore[no-untyped-def]
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        body()
        return ToolExecutionResult.ok(_Out())

    registry.register("task.a", handler)
    return registry


def _run(
    registry: TaskExecutionRegistry,
    store: IdempotencyStore,
    *,
    existing_claim: InvocationClaim | None = None,
    interval: float | None = 0.005,
    lease_seconds: int | None = _LEASE,
) -> ToolExecutionResult[BaseModel]:
    return execute_logical_task(
        registry=registry,
        logical_task_name="task.a",
        tenant_id="t1",
        run_id="r1",
        payload=b"",
        idempotency_key="k1",
        idempotency_store=store,
        execution_identity=_identity(),
        lease_seconds=lease_seconds,
        existing_claim=existing_claim,
        lease_renewal_interval_seconds=interval,
    )


def _long_handler(
    clock: _Clock, renewals: _Renewals, *, steps: int = 4, step_seconds: float = 4.0
) -> Callable[[], None]:
    """Runs for steps * step_seconds of fake time (longer than the lease), one renewal per step."""

    def body() -> None:
        for step in range(steps):
            clock.advance(step_seconds)
            assert renewals.wait_for(step + 1), "the beat did not renew the ledger claim"

    return body


def test_a_handler_that_outlives_the_lease_still_completes_its_ledger_entry(
    real_store: IdempotencyStore, clock: _Clock
) -> None:
    renewals = _Renewals(real_store)
    result = _run(_registry(_long_handler(clock, renewals)), real_store)

    assert result.success is True
    assert clock.offset > _LEASE  # the handler ran longer than the lease it was granted
    assert real_store.get_status("t1", "task.a:k1") is InvocationStatus.COMPLETED
    assert real_store.get_completed_result("t1", "task.a:k1") is not None
    assert renewals.ok >= 4 and set(renewals.threads) == {_BEAT_THREAD}
    assert _beats() == []


def test_the_same_handler_without_the_beat_is_refused_as_stale(
    real_store: IdempotencyStore, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Characterizes the defect: with the beat disabled the work is done but settlement is refused."""
    monkeypatch.setattr(LedgerClaimHeartbeat, "start", lambda self: None)
    renewals = _Renewals(real_store)

    def body() -> None:
        for _ in range(4):
            clock.advance(4)

    with pytest.raises(StaleClaimError):
        _run(_registry(body), real_store)

    assert renewals.calls == 0
    assert real_store.get_status("t1", "task.a:k1") is InvocationStatus.STARTED  # next claim: UNCERTAIN
    assert real_store.claim("t1", "task.a:k1", "o2", _LEASE).outcome is ClaimOutcome.UNCERTAIN


def test_a_dead_workers_claim_still_expires_into_uncertain(real_store: IdempotencyStore, clock: _Clock) -> None:
    renewals = _Renewals(real_store)

    class _Died(BaseException):
        pass

    def body() -> None:
        raise _Died

    with pytest.raises(_Died):
        _run(_registry(body), real_store, interval=30.0)

    # The process died with the claim held: nothing renews it, so it ends UNCERTAIN, never a safe retry.
    assert _beats() == []
    calls_at_death = renewals.calls
    clock.advance(_LEASE + 1)
    assert real_store.claim("t1", "task.a:k1", "o2", _LEASE).outcome is ClaimOutcome.UNCERTAIN
    assert renewals.calls == calls_at_death


@pytest.mark.parametrize("failure", ["success", "retryable", "other"])
def test_the_beat_ends_on_every_exit_path_before_settlement(
    real_store: IdempotencyStore, clock: _Clock, failure: str
) -> None:
    renewals = _Renewals(real_store)
    seen: dict[str, int] = {}

    def body() -> None:
        assert renewals.wait_for(1)
        seen["beats_in_handler"] = len(_beats())
        if failure == "retryable":
            raise RetryableHandlerError("transient")
        if failure == "other":
            raise ValueError("boom")

    registry = _registry(body)
    if failure == "success":
        _run(registry, real_store)
    else:
        with pytest.raises(RetryableHandlerError if failure == "retryable" else ValueError):
            _run(registry, real_store)

    assert seen == {"beats_in_handler": 1}  # one beat per running handler
    assert _beats() == []
    status = real_store.get_status("t1", "task.a:k1")
    assert (
        status
        is {
            "success": InvocationStatus.COMPLETED,
            "retryable": None,  # released: nothing was admitted
            "other": InvocationStatus.STARTED,  # held until its lease ends, then UNCERTAIN
        }[failure]
    )
    calls = renewals.calls
    clock.advance(1)
    assert renewals.calls == calls  # no renewal after the beat ended


def test_a_handler_that_returns_before_the_first_interval_causes_no_renewal(
    real_store: IdempotencyStore, clock: _Clock
) -> None:
    renewals = _Renewals(real_store)

    _run(_registry(lambda: None), real_store, interval=None)

    assert renewals.calls == 0
    assert _beats() == []


def test_a_lost_claim_ends_the_beat_with_one_warning_and_settlement_stays_fenced(
    real_store: IdempotencyStore, clock: _Clock, caplog: pytest.LogCaptureFixture
) -> None:
    renewals = _Renewals(real_store)
    renewals.fail_with = [StaleClaimError("lost")]
    caplog.set_level(logging.WARNING)

    def body() -> None:
        assert renewals.wait_for_calls(1)
        # The beat ended by itself while the handler still runs.
        for thread in [t for t in threading.enumerate() if t.name == _BEAT_THREAD]:
            thread.join(timeout=10)
        assert _beats() == []

    _run(_registry(body), real_store)

    lost = [r for r in caplog.records if "ledger_claim_heartbeat_renewal_lost" in r.getMessage()]
    assert len(lost) == 1
    assert renewals.calls == 1  # the beat did not try again
    assert real_store.get_status("t1", "task.a:k1") is InvocationStatus.COMPLETED  # claim was in fact intact


def test_a_transient_store_error_is_logged_and_retried_at_the_next_interval(
    real_store: IdempotencyStore, clock: _Clock, caplog: pytest.LogCaptureFixture
) -> None:
    renewals = _Renewals(real_store)
    renewals.fail_with = [RuntimeError("store hiccup")]
    caplog.set_level(logging.WARNING)

    def body() -> None:
        assert renewals.wait_for(1)

    _run(_registry(body), real_store)

    assert renewals.calls >= 2 and renewals.ok >= 1
    assert any("ledger_claim_heartbeat_renewal_failed" in r.getMessage() for r in caplog.records)
    assert real_store.get_status("t1", "task.a:k1") is InvocationStatus.COMPLETED


def test_the_beat_needs_no_context_of_the_handler(real_store: IdempotencyStore, clock: _Clock) -> None:
    import contextvars

    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="unset")
    seen: list[str] = []
    original = real_store.renew_lease_with_claim

    def observing(*args: Any) -> InvocationClaim:
        seen.append(marker.get())
        return original(*args)

    real_store.renew_lease_with_claim = observing  # type: ignore[method-assign]

    def body() -> None:
        marker.set("handler-context")
        clock.advance(4)
        deadline_calls = len(seen)
        for _ in range(2000):
            if len(seen) > deadline_calls:
                break
            threading.Event().wait(0.005)

    _run(_registry(body), real_store)

    assert seen and set(seen) == {"unset"}  # the thread ran in a fresh context and still worked


def test_an_existing_row_claim_is_renewed_once_by_the_ledger_beat_only(
    real_store: IdempotencyStore, clock: _Clock
) -> None:
    """The row heartbeat renews the task ROW, never the ledger entry; the ledger beat does exactly that."""
    row_claim = real_store.claim("t1", "task.a:k1", "document-worker-1", _LEASE).claim
    assert row_claim is not None
    renewals = _Renewals(real_store)
    seen: dict[str, int] = {}

    def body() -> None:
        seen["beats"] = len(_beats())
        _long_handler(clock, renewals)()

    result = _run(_registry(body), real_store, existing_claim=row_claim, lease_seconds=None)

    assert result.success is True
    assert seen == {"beats": 1}
    assert set(renewals.threads) == {_BEAT_THREAD}
    assert real_store.get_status("t1", "task.a:k1") is InvocationStatus.COMPLETED


# --------------------------------------------------------------------------- colocated worker, end to end


def _worker_over(store: IdempotencyStore, body: Callable[[], None], interval: float):
    documents = ProcessRestartQualificationDocumentStore()
    queue = DocumentStoreTaskQueue(documents, idempotency_store=store)
    registry = TaskExecutionRegistry()

    @mark_background_task_without_external_side_effects
    def handler(*, tenant_id, run_id, payload, idempotency_key=None, execution_identity):  # type: ignore[no-untyped-def]
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        body()
        return ToolExecutionResult.ok(_Out())

    registry.register("demo.loop", handler)
    admission = wire_background_execution_admission_dependencies(document_store=documents)
    worker = DocumentStoreTaskWorker(
        queue,
        registry,
        identity_persistence=admission.identity_persistence,
        attempt_lifecycle=admission.attempt_lifecycle,
        execution_terminal=admission.execution_terminal,
        causal_evidence_persistence=wire_causal_evidence_persistence(document_store=documents),
        poll_interval_seconds=0.02,
        claim_limit=1,
        lease_heartbeat_interval_seconds=interval,
    )
    return queue, worker


def test_the_colocated_worker_settles_a_keyed_row_whose_handler_outlives_the_ledger_lease(
    real_store: IdempotencyStore, clock: _Clock
) -> None:
    renewals = _Renewals(real_store)
    row_renewals: list[str] = []

    def body() -> None:
        # 300 s is the lease the worker asks for: three steps of 120 s outlive it twice over.
        _long_handler(clock, renewals, steps=3, step_seconds=120.0)()

    queue, worker = _worker_over(real_store, body, interval=0.005)
    original_row_renew = queue.renew_row_claim

    def row_spy(*args: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
        row_renewals.append(threading.current_thread().name)
        return original_row_renew(*args, **kwargs)

    queue.renew_row_claim = row_spy  # type: ignore[method-assign]
    handle = queue.enqueue(
        TaskRequest(tenant_id="t1", run_id="r1", task_name="demo.loop", payload=b"p", idempotency_key="k1")
    )
    worker.start()
    try:
        for _ in range(3000):
            if queue.get_status(handle) is TaskStatus.SUCCEEDED:
                break
            threading.Event().wait(0.01)
    finally:
        assert worker.stop(timeout_seconds=10)

    assert queue.get_status(handle) is TaskStatus.SUCCEEDED
    assert real_store.get_status("t1", "demo.loop:k1") is InvocationStatus.COMPLETED
    assert set(renewals.threads) == {_BEAT_THREAD}  # the ledger is renewed by its own beat only
    assert set(row_renewals) <= {_ROW_BEAT_THREAD}  # the row beat never touches the ledger
    assert _beats() == []
