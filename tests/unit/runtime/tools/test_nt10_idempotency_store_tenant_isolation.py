# © Artur Czarnecki. All rights reserved.

"""NT-10 (X-TLX, AFS-W2-09-R2): two tenants using one idempotency key stay independent on the durable stores.

SQLite: a real temporary file, reopened. Redis: no live service; a recording fake client proves that the ledger
key built for one (tenant, key) pair never equals the key of another pair, including pairs whose tenant id or key
contains the key separator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.idempotency_store import ClaimOutcome, InvocationStatus
from intergrax.distributed.providers.redis_idempotency_store import RedisIdempotencyStore
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _Out(BaseModel):
    result: int


def test_sqlite_same_key_two_tenants_are_independent_across_reopen(tmp_path: Path) -> None:
    db = str(tmp_path / "ledger.sqlite3")
    store = SQLiteIdempotencyStore(db)
    claim_a = store.claim("tenant-a", "shared-key", "owner-a", lease_seconds=30)
    claim_b = store.claim("tenant-b", "shared-key", "owner-b", lease_seconds=30)
    assert claim_a.outcome is ClaimOutcome.ACQUIRED and claim_b.outcome is ClaimOutcome.ACQUIRED
    assert claim_a.claim is not None and claim_b.claim is not None
    store.complete_with_claim("tenant-a", "shared-key", claim_a.claim, ToolExecutionResult.ok(_Out(result=1)))

    # tenant-b is still active: A's completion did not complete B's record, and B cannot read A's result.
    assert store.get_status("tenant-b", "shared-key") is InvocationStatus.STARTED
    assert store.get_completed_result("tenant-b", "shared-key") is None
    assert store.get_status("tenant-c", "shared-key") is None
    assert store.get_completed_result("tenant-c", "shared-key") is None

    store.complete_with_claim("tenant-b", "shared-key", claim_b.claim, ToolExecutionResult.ok(_Out(result=2)))

    reopened = SQLiteIdempotencyStore(db)
    result_a = reopened.get_completed_result("tenant-a", "shared-key")
    result_b = reopened.get_completed_result("tenant-b", "shared-key")
    assert result_a is not None and result_b is not None
    assert result_a.output.result == 1 and result_b.output.result == 2
    replay_a = reopened.claim("tenant-a", "shared-key", "owner-x", lease_seconds=30)
    replay_b = reopened.claim("tenant-b", "shared-key", "owner-x", lease_seconds=30)
    assert replay_a.outcome is ClaimOutcome.REPLAY_COMPLETED and replay_b.outcome is ClaimOutcome.REPLAY_COMPLETED
    assert replay_a.completed_result is not None and replay_a.completed_result.output.result == 1
    assert replay_b.completed_result is not None and replay_b.completed_result.output.result == 2
    assert reopened.get_status("tenant-c", "shared-key") is None


class _RecordingRedis:
    """Fake client: the claim script acquires a ledger key once and blocks on a second claim of that key."""

    def __init__(self) -> None:
        self.claimed: list[str] = []

    def register_script(self, _script: str) -> Any:
        def _run(*, keys: list[str], args: list[Any]) -> list[str]:
            ledger_key = keys[0]
            if ledger_key in self.claimed:
                return ["3", "", "", "0", ""]
            self.claimed.append(ledger_key)
            return ["1", str(args[0]), str(args[1]), "1", ""]

        return _run


_COLLISION_PAIRS = [
    (("a:b", "c"), ("a", "b:c")),
    (("a", "b:c"), ("a:b", "c")),
    (("a%3Ab", "c"), ("a:b", "c")),
    (("t", ":x"), ("t:", "x")),
    (("", "a:b"), ("a", "b")),
]


@pytest.mark.parametrize(("first", "second"), _COLLISION_PAIRS)
def test_redis_ledger_key_separator_cannot_make_two_tenants_collide(
    first: tuple[str, str], second: tuple[str, str]
) -> None:
    assert RedisIdempotencyStore._ledger_key(*first) != RedisIdempotencyStore._ledger_key(*second)  # noqa: SLF001
    fake = _RecordingRedis()
    store = RedisIdempotencyStore(fake)
    one = store.claim(first[0], first[1], "owner-1", lease_seconds=30)
    two = store.claim(second[0], second[1], "owner-2", lease_seconds=30)
    assert one.outcome is ClaimOutcome.ACQUIRED
    assert two.outcome is ClaimOutcome.ACQUIRED


def test_redis_same_key_two_tenants_get_distinct_ledger_keys_and_the_same_pair_is_stable() -> None:
    key_a = RedisIdempotencyStore._ledger_key("tenant-a", "shared-key")  # noqa: SLF001
    key_b = RedisIdempotencyStore._ledger_key("tenant-b", "shared-key")  # noqa: SLF001
    assert key_a != key_b
    assert key_a == RedisIdempotencyStore._ledger_key("tenant-a", "shared-key")  # noqa: SLF001
    assert key_a == "idempotency:tenant-a:shared-key"


def test_redis_key_part_with_separators_keeps_the_historical_ledger_key() -> None:
    """Existing records keyed by "...:run:...:exec:..." must stay addressable after the collision fix."""
    assert RedisIdempotencyStore._ledger_key("a", "x:run:1:exec:2") == "idempotency:a:x:run:1:exec:2"  # noqa: SLF001
    assert RedisIdempotencyStore._ledger_key("a", "50%:done") == "idempotency:a:50%:done"  # noqa: SLF001


def test_redis_tenants_with_a_separator_or_the_escape_text_do_not_collide() -> None:
    assert RedisIdempotencyStore._ledger_key("a:b", "k") != RedisIdempotencyStore._ledger_key("a%3Ab", "k")  # noqa: SLF001
    assert RedisIdempotencyStore._ledger_key("a%", "k") != RedisIdempotencyStore._ledger_key("a%25", "k")  # noqa: SLF001
