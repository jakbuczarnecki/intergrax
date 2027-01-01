# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""The tenants a broker worker may write task rows for, and the entry kept for a refused record."""

from __future__ import annotations

import json
from dataclasses import dataclass

from intergrax.distributed.contracts.kv_store import DistributedKVStore

DEFAULT_REFUSAL_TTL_SECONDS = 30 * 24 * 60 * 60


@dataclass(frozen=True, slots=True)
class TenantCoverage:
    """
    The tenants one worker may write task rows for.

    A record of any other tenant is refused; the refusal is recorded under ``host_tenant_id`` for
    ``refusal_ttl_seconds`` (``None``: no lifetime). A key-value store without expiry keeps it.
    """

    host_tenant_id: str
    tenant_ids: frozenset[str]
    refusal_ttl_seconds: int | None = DEFAULT_REFUSAL_TTL_SECONDS

    def __post_init__(self) -> None:
        if self.refusal_ttl_seconds is not None and self.refusal_ttl_seconds < 1:
            raise ValueError("refusal_ttl_seconds must be at least 1 or None")


def record_refused_record(
    kv_store: DistributedKVStore,
    *,
    coverage: TenantCoverage,
    entry_id: str,
    tenant_id: str,
    task_id: str,
    task_name: str,
    position: str,
) -> None:
    """Keep the refusal under the host tenant. A failed write raises."""
    refusal = {
        "reason": "tenant_not_covered",
        "tenant_id": tenant_id,
        "task_id": task_id,
        "task_name": task_name,
        "position": position,
    }
    kv_store.set(
        tenant_id=coverage.host_tenant_id,
        key=f"refused-record:{entry_id}",
        value=json.dumps(refusal).encode("utf-8"),
        ttl_seconds=coverage.refusal_ttl_seconds,
    )
