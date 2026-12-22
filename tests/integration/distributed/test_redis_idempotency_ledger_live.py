# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Live Redis behaviour of the idempotency ledger: claim, renew, fence, expiry and schema gate.

Every test reads the stored hash, so a script that answers correctly but writes wrongly fails.
Without a Redis server on localhost:6379 the tests are skipped.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime

import pytest
from intergrax.contracts.idempotency_store import (
    ClaimOutcome,
    IdempotencyLedgerSchemaError,
    IdempotencyOperationConflictError,
    InvocationClaim,
    InvocationOperationIdentity,
    InvocationStatus,
    PreEffectSuspendedWorkRecoveryAuthority,
)
from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.distributed.providers.redis_idempotency_store import (
    RedisIdempotencyStore,
)
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from redis.retry import Retry

pytestmark = pytest.mark.integration

_IDENTITY = InvocationOperationIdentity(tool_id="tool.a", operation_fingerprint="sha256:" + "a" * 64)
_OTHER_IDENTITY = InvocationOperationIdentity(tool_id="tool.b", operation_fingerprint="sha256:" + "b" * 64)
_AUTHORITY = PreEffectSuspendedWorkRecoveryAuthority(owner_id="recovery", fence=1)
_LONG_LEASE = 60
_SHORT_LEASE = 1
_PAST_SHORT_LEASE = 1.3


class DummyOutput(BaseModel):
    value: int


def _result(value: int) -> ToolExecutionResult:
    return ToolExecutionResult(success=True, output=DummyOutput(value=value), error=None)


def _client() -> Redis:
    return Redis(host="localhost", port=6379, decode_responses=False)


@dataclass(frozen=True)
class _Ledger:
    client: Redis
    store: RedisIdempotencyStore
    tenant: str
    key: str

    @property
    def redis_key(self) -> str:
        return f"idempotency:{self.tenant}:{self.key}"

    def row(self) -> dict[str, str]:
        stored = self.client.hgetall(self.redis_key)
        return {name.decode(): value.decode() for name, value in stored.items()}

    def claim(self, owner_id: str, lease_seconds: int = _LONG_LEASE) -> InvocationClaim:
        outcome = self.store.claim(self.tenant, self.key, owner_id, lease_seconds, _IDENTITY)
        assert outcome.outcome == ClaimOutcome.ACQUIRED
        assert outcome.claim is not None
        return outcome.claim


@pytest.fixture(scope="module")
def redis_unavailable() -> str | None:
    """Probe once without retries, so an absent server costs one connection attempt, not one per test."""
    probe = Redis(host="localhost", port=6379, socket_connect_timeout=2, retry=Retry(NoBackoff(), 0))
    try:
        probe.ping()
    except (RedisConnectionError, RedisTimeoutError) as exc:
        return str(exc)
    finally:
        probe.close()
    return None


@pytest.fixture
def ledger(redis_unavailable: str | None) -> Iterator[_Ledger]:
    if redis_unavailable is not None:
        pytest.skip(f"no Redis server on localhost:6379: {redis_unavailable}")
    client = _client()
    tenant = f"tenant_live_{uuid.uuid4().hex}"
    yield _Ledger(client, RedisIdempotencyStore(redis_client=client), tenant, f"test:{uuid.uuid4().hex}")
    leftovers = list(client.scan_iter(match=f"idempotency:{tenant}*"))
    if leftovers:
        client.delete(*leftovers)


def _assert_refused_unchanged(ledger: _Ledger, operation: Callable[[], object]) -> None:
    before = ledger.row()
    with pytest.raises(StaleClaimError):
        operation()
    assert ledger.row() == before


def _assert_terminal_and_renew_refused(ledger: _Ledger, claim: InvocationClaim) -> None:
    store, tenant, key = ledger.store, ledger.tenant, ledger.key
    _assert_refused_unchanged(ledger, lambda: store.complete_with_claim(tenant, key, claim, _result(-1)))
    _assert_refused_unchanged(ledger, lambda: store.mark_uncertain_with_claim(tenant, key, claim))
    _assert_refused_unchanged(ledger, lambda: store.renew_lease_with_claim(tenant, key, claim, _LONG_LEASE))


def test_concurrent_claimers_exactly_one_wins(ledger: _Ledger) -> None:
    claimers = 8
    for attempt in range(20):
        key = f"{ledger.key}:{attempt}"
        current = _Ledger(ledger.client, ledger.store, ledger.tenant, key)
        barrier = threading.Barrier(claimers)

        def _claim(index: int, key: str = key, barrier: threading.Barrier = barrier):
            client = _client()
            store = RedisIdempotencyStore(redis_client=client)
            client.ping()
            barrier.wait(timeout=10)
            try:
                return index, store.claim(ledger.tenant, key, f"owner-{index}", _LONG_LEASE, _IDENTITY)
            finally:
                client.close()

        with ThreadPoolExecutor(max_workers=claimers) as pool:
            outcomes = list(pool.map(_claim, range(claimers)))

        winners = [(index, o) for index, o in outcomes if o.outcome == ClaimOutcome.ACQUIRED]
        assert len(winners) == 1
        assert [o.outcome for _, o in outcomes].count(ClaimOutcome.BLOCKED_ACTIVE) == claimers - 1
        row = current.row()
        assert row["status"] == InvocationStatus.STARTED.value
        assert row["owner_id"] == f"owner-{winners[0][0]}"
        assert row["fence"] == "1"


def test_holder_renews_and_only_the_lease_end_changes(ledger: _Ledger) -> None:
    claim = ledger.claim("owner-a", lease_seconds=5)
    before = ledger.row()

    renewed = ledger.store.renew_lease_with_claim(ledger.tenant, ledger.key, claim, _LONG_LEASE)

    after = ledger.row()
    assert datetime.fromisoformat(after["lease_expires_at"]) > claim.lease_expires_at
    assert renewed.lease_expires_at == datetime.fromisoformat(after["lease_expires_at"])
    assert after == {**before, "lease_expires_at": after["lease_expires_at"]}

    ledger.store.renew_lease_with_claim(ledger.tenant, ledger.key, renewed, 1)
    assert ledger.row() == after


@pytest.mark.parametrize("stale", [{"owner_id": "owner-b"}, {"fence": 2}], ids=["other-owner", "other-fence"])
def test_non_holder_cannot_renew_complete_or_fail(ledger: _Ledger, stale: dict[str, object]) -> None:
    claim = ledger.claim("owner-a")

    _assert_terminal_and_renew_refused(ledger, claim.model_copy(update=stale))

    assert ledger.row()["status"] == InvocationStatus.STARTED.value


def test_expired_lease_cannot_be_renewed_completed_or_failed(ledger: _Ledger) -> None:
    claim = ledger.claim("owner-a", lease_seconds=_SHORT_LEASE)
    time.sleep(_PAST_SHORT_LEASE)

    _assert_terminal_and_renew_refused(ledger, claim)

    assert ledger.row()["status"] == InvocationStatus.STARTED.value
    assert "result_blob" not in ledger.row()


def test_expired_claim_becomes_uncertain_and_is_not_taken_over(ledger: _Ledger) -> None:
    claim = ledger.claim("owner-a", lease_seconds=_SHORT_LEASE)
    time.sleep(_PAST_SHORT_LEASE)

    for owner in ("owner-b", "owner-b", "owner-a"):
        outcome = ledger.store.claim(ledger.tenant, ledger.key, owner, _LONG_LEASE, _IDENTITY)
        assert outcome.outcome == ClaimOutcome.UNCERTAIN
        assert outcome.claim is None

    row = ledger.row()
    assert row["status"] == InvocationStatus.UNCERTAIN.value
    assert row["owner_id"] == "owner-a"
    assert datetime.fromisoformat(row["lease_expires_at"]) == claim.lease_expires_at
    _assert_terminal_and_renew_refused(ledger, claim)


@pytest.mark.parametrize("admitted", [False, True], ids=["effect-not-admitted", "effect-admitted"])
def test_reclaim_after_expiry_refuses_the_stale_owner(ledger: _Ledger, admitted: bool) -> None:
    store, tenant, key = ledger.store, ledger.tenant, ledger.key
    stale = ledger.claim("owner-a", lease_seconds=_SHORT_LEASE)
    if admitted:
        store.admit_external_effect_may_have_started_with_claim(tenant, key, stale)
    time.sleep(_PAST_SHORT_LEASE)
    assert store.claim(tenant, key, "owner-b", _LONG_LEASE, _IDENTITY).outcome == ClaimOutcome.UNCERTAIN

    assert store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
        tenant, key, _IDENTITY, recovery_authority=_AUTHORITY
    )
    assert ledger.row() == {}
    ledger.claim("owner-b")

    _assert_terminal_and_renew_refused(ledger, stale)
    assert ledger.row()["status"] == InvocationStatus.STARTED.value
    assert ledger.row()["owner_id"] == "owner-b"

    current = InvocationClaim(
        tenant_id=tenant,
        key=key,
        owner_id="owner-b",
        lease_expires_at=datetime.fromisoformat(ledger.row()["lease_expires_at"]),
        fence=int(ledger.row()["fence"]),
        operation_identity=_IDENTITY,
    )
    store.complete_with_claim(tenant, key, current, _result(2))
    completed = ledger.row()
    assert completed["status"] == InvocationStatus.COMPLETED.value
    assert completed["owner_id"] == "owner-b"

    _assert_terminal_and_renew_refused(ledger, stale)
    assert ledger.row() == completed
    replay = store.claim(tenant, key, "owner-a", _LONG_LEASE, _IDENTITY)
    assert replay.outcome == ClaimOutcome.REPLAY_COMPLETED
    assert replay.completed_result is not None
    assert replay.completed_result.output.value == 2
    assert ledger.row() == completed


def test_live_admitted_claim_is_not_reconciled(ledger: _Ledger) -> None:
    claim = ledger.claim("owner-a")
    ledger.store.admit_external_effect_may_have_started_with_claim(ledger.tenant, ledger.key, claim)
    before = ledger.row()
    assert before["external_effect_may_have_started"] == "1"
    assert ledger.store.external_effect_may_have_started(ledger.tenant, ledger.key)

    assert not ledger.store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
        ledger.tenant, ledger.key, _IDENTITY, recovery_authority=_AUTHORITY
    )
    assert not ledger.store.reconcile_abandoned_pre_effect_not_started(
        ledger.tenant, ledger.key, _IDENTITY, recovery_authority=_AUTHORITY
    )
    _assert_refused_unchanged(
        ledger, lambda: ledger.store.abandon_pre_effect_with_claim(ledger.tenant, ledger.key, claim)
    )
    assert ledger.row() == before


@pytest.mark.parametrize("via", ["abandon", "reconcile"])
def test_pre_effect_release_deletes_the_row_and_refuses_the_old_claim(ledger: _Ledger, via: str) -> None:
    stale = ledger.claim("owner-a")
    if via == "abandon":
        ledger.store.abandon_pre_effect_with_claim(ledger.tenant, ledger.key, stale)
    else:
        assert ledger.store.reconcile_abandoned_pre_effect_not_started(
            ledger.tenant, ledger.key, _IDENTITY, recovery_authority=_AUTHORITY
        )
    assert ledger.row() == {}

    ledger.claim("owner-b")

    _assert_terminal_and_renew_refused(ledger, stale)
    assert ledger.row()["owner_id"] == "owner-b"
    assert ledger.row()["status"] == InvocationStatus.STARTED.value


def test_completed_row_expires_with_its_ttl_and_can_be_claimed_again(ledger: _Ledger) -> None:
    claim = ledger.claim("owner-a")
    ledger.store.complete_with_claim(ledger.tenant, ledger.key, claim, _result(1), completed_ttl_seconds=1)
    assert 0 < ledger.client.pttl(ledger.redis_key) <= 1000
    time.sleep(_PAST_SHORT_LEASE)
    assert ledger.row() == {}

    ledger.claim("owner-b")

    assert ledger.row()["owner_id"] == "owner-b"
    assert "result_blob" not in ledger.row()


def test_other_operation_identity_is_refused_without_a_write(ledger: _Ledger) -> None:
    ledger.claim("owner-a")
    before = ledger.row()

    with pytest.raises(IdempotencyOperationConflictError):
        ledger.store.claim(ledger.tenant, ledger.key, "owner-b", _LONG_LEASE, _OTHER_IDENTITY)
    with pytest.raises(IdempotencyOperationConflictError):
        ledger.store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
            ledger.tenant, ledger.key, _OTHER_IDENTITY, recovery_authority=_AUTHORITY
        )

    assert ledger.row() == before


def test_legacy_key_row_blocks_the_claim_and_no_row_is_written(ledger: _Ledger) -> None:
    tenant = f"{ledger.tenant}:sub"
    legacy_key = f"idempotency:{tenant}:{ledger.key}"
    ledger.client.hset(legacy_key, "status", "completed")

    with pytest.raises(IdempotencyOperationConflictError):
        ledger.store.claim(tenant, ledger.key, "owner-a", _LONG_LEASE, _IDENTITY)

    assert list(ledger.client.scan_iter(match=f"idempotency:{ledger.tenant}*")) == [legacy_key.encode()]
    assert ledger.client.hgetall(legacy_key) == {b"status": b"completed"}


_LEDGER_PATHS: dict[str, Callable[[_Ledger, InvocationClaim], object]] = {
    "claim": lambda lg, c: lg.store.claim(lg.tenant, lg.key, "owner-a", _LONG_LEASE, _IDENTITY),
    "read-status": lambda lg, c: lg.store.get_status(lg.tenant, lg.key),
    "replay-read": lambda lg, c: lg.store.get_completed_result(lg.tenant, lg.key),
    "effect-read": lambda lg, c: lg.store.external_effect_may_have_started(lg.tenant, lg.key),
    "complete": lambda lg, c: lg.store.complete_with_claim(lg.tenant, lg.key, c, _result(1)),
    "record-completed": lambda lg, c: lg.store.record_completed(lg.tenant, lg.key, _result(1)),
    "uncertain": lambda lg, c: lg.store.mark_uncertain_with_claim(lg.tenant, lg.key, c),
    "renew": lambda lg, c: lg.store.renew_lease_with_claim(lg.tenant, lg.key, c, _LONG_LEASE),
    "abandon": lambda lg, c: lg.store.abandon_pre_effect_with_claim(lg.tenant, lg.key, c),
    "admit": lambda lg, c: lg.store.admit_external_effect_may_have_started_with_claim(lg.tenant, lg.key, c),
    "reconcile-abandoned": lambda lg, c: lg.store.reconcile_abandoned_pre_effect_not_started(
        lg.tenant, lg.key, _IDENTITY, recovery_authority=_AUTHORITY
    ),
    "reconcile-redrive": lambda lg, c: lg.store.reconcile_suspended_pre_effect_for_sanctioned_physical_redrive(
        lg.tenant, lg.key, _IDENTITY, recovery_authority=_AUTHORITY
    ),
}


@pytest.mark.parametrize("schema_version", [None, "tool_idempotency_ledger.v0"], ids=["missing", "unsupported"])
@pytest.mark.parametrize("path", list(_LEDGER_PATHS))
def test_every_ledger_path_fails_closed_on_the_schema(ledger: _Ledger, path: str, schema_version: str | None) -> None:
    claim = ledger.claim("owner-a")
    if schema_version is None:
        ledger.client.hdel(ledger.redis_key, "schema_version")
    else:
        ledger.client.hset(ledger.redis_key, "schema_version", schema_version)
    before = ledger.row()

    with pytest.raises(IdempotencyLedgerSchemaError):
        _LEDGER_PATHS[path](ledger, claim)

    assert ledger.row() == before
