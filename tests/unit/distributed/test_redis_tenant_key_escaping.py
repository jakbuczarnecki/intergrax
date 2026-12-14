# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P15: Redis KV and rate-limiter keys do not alias across (tenant, key) pairs."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.distributed.providers.redis_idempotency_store import RedisIdempotencyStore
from intergrax.distributed.providers.redis_kv_store import RedisKVStore
from intergrax.distributed.providers.redis_rate_limiter import RedisDistributedRateLimiter
from intergrax.distributed.providers.redis_tenant_key import escape_tenant_key_part

pytestmark = pytest.mark.unit


class _Client:
    def __init__(self) -> None:
        self.keys: list[str] = []
        self.script_keys: list[str] = []

    def get(self, key: str) -> None:
        self.keys.append(key)

    def register_script(self, _src: str) -> Any:
        def run(*, keys: list[str], args: list[Any]) -> list[Any]:
            self.script_keys.extend(keys)
            return [1, 1.0, 0.0]

        return run


def _kv_key(tenant: str, key: str) -> str:
    client = _Client()
    RedisKVStore(client).get(tenant, key)
    return client.keys[0]


def _rate_key(tenant: str, key: str) -> str:
    client = _Client()
    RedisDistributedRateLimiter(client).acquire(tenant_id=tenant, key=key, capacity=1, refill_rate_per_second=1.0)
    return client.script_keys[0]


@pytest.mark.parametrize("build", [_kv_key, _rate_key])
def test_ambiguous_pairs_do_not_share_a_key(build: Any) -> None:
    assert build("a:b", "c") != build("a", "b:c")
    assert build("a%3Ab", "c") != build("a:b", "c")


def test_plain_tenants_keep_historical_keys() -> None:
    assert _kv_key("tenant-1", "k:v") == "intergrax:tenant-1:k:v"
    assert _rate_key("tenant-1", "k:v") == "rate:tenant-1:k:v"


def test_idempotency_store_shares_the_same_escape() -> None:
    assert RedisIdempotencyStore._ledger_key("a:b%", "k") == f"idempotency:{escape_tenant_key_part('a:b%')}:k"
    assert escape_tenant_key_part("a:b%") == "a%3Ab%25"
