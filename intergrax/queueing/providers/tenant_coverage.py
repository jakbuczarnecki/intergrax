# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""The tenants a broker worker may write task rows for, and the entry kept for a refused record."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass

from intergrax.distributed.contracts.kv_store import DistributedKVStore

DEFAULT_REFUSAL_TTL_SECONDS = 30 * 24 * 60 * 60


@dataclass(frozen=True, slots=True)
class TenantCoverage:
    """
    The tenants one worker may write task rows for.

    ``tenant_ids`` must hold ``host_tenant_id``. A record of ``host_tenant_id`` runs. A record of
    another tenant in ``tenant_ids`` runs only when its task name is in ``foreign_tenant_task_names``;
    without such names only the host's records run. A record of any other tenant or task is refused;
    the refusal is recorded under ``host_tenant_id`` for ``refusal_ttl_seconds`` (``None``: no
    lifetime). A key-value store without expiry keeps it. A blank tenant id, or one with surrounding
    blanks, raises ``ValueError``.
    """

    host_tenant_id: str
    tenant_ids: frozenset[str]
    refusal_ttl_seconds: int | None = DEFAULT_REFUSAL_TTL_SECONDS
    foreign_tenant_task_names: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if any(not value or value != value.strip() for value in (self.host_tenant_id, *self.tenant_ids)):
            raise ValueError("tenant ids must not be blank or padded")
        if self.host_tenant_id not in self.tenant_ids:
            raise ValueError("tenant_ids must contain host_tenant_id")
        if self.refusal_ttl_seconds is not None and self.refusal_ttl_seconds < 1:
            raise ValueError("refusal_ttl_seconds must be at least 1 or None")

    def admits(self, tenant_id: str, task_name: str) -> bool:
        """True when the worker may run ``task_name`` and write task rows for ``tenant_id``."""
        if tenant_id not in self.tenant_ids:
            return False
        return tenant_id == self.host_tenant_id or task_name in self.foreign_tenant_task_names


def require_named_coverage_parameter(constructor: Callable[..., object]) -> None:
    """Refuse a worker constructor that does not declare ``tenant_coverage`` by name."""
    parameter = inspect.signature(constructor).parameters.get("tenant_coverage")
    if parameter is None or parameter.kind not in (parameter.KEYWORD_ONLY, parameter.POSITIONAL_OR_KEYWORD):
        raise TypeError("a worker constructor must declare the tenant_coverage parameter")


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
