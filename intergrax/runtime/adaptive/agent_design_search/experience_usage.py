# © Artur Czarnecki. All rights reserved.

"""Trace from a proposal to the experience it used (AHS-W4-03), read later by feedback (AHS-W4-04).

References only: no experience payload is kept here and nothing here makes knowledge trusted.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Protocol

from intergrax.runtime.adaptive.agent_design_search.archive import purge_selects, require_archive_read_scope
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAuthorization,
    require_run_purge_authorization,
)

SCHEMA_ADAS_EXPERIENCE_USAGE_V1 = "adas_experience_usage.v1"
#: v2 adds ``recall_reason_code``; v1 records are still read.
SCHEMA_ADAS_EXPERIENCE_USAGE_V2 = "adas_experience_usage.v2"


@dataclass(frozen=True, slots=True)
class ExperienceUsageRecord:
    """One proposal (or deliberate withholding, ``candidate_id=None``) and the experience behind it.

    ``used_experience_ids`` supported the proposal, ``blocking_experience_ids`` are counterexamples that
    constrained it, ``retrieved_experience_ids`` is everything Memory returned. A non-empty
    ``recall_reason_code`` says Memory refused the read, which is not the same as no experience.
    """

    tenant_id: str
    workspace_id: str
    objective_id: str
    search_run_id: str
    candidate_id: str | None
    retrieved_experience_ids: tuple[str, ...]
    used_experience_ids: tuple[str, ...]
    blocking_experience_ids: tuple[str, ...]
    truncated: bool
    recorded_at: datetime
    recall_reason_code: str = ""

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["recorded_at"] = self.recorded_at.isoformat()
        payload["schema_version"] = SCHEMA_ADAS_EXPERIENCE_USAGE_V2
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ExperienceUsageRecord:
        data = dict(payload)
        version = data.pop("schema_version", None)
        if version not in (SCHEMA_ADAS_EXPERIENCE_USAGE_V1, SCHEMA_ADAS_EXPERIENCE_USAGE_V2):
            raise ValueError(f"unsupported experience usage schema version {version!r}")
        for key in ("retrieved_experience_ids", "used_experience_ids", "blocking_experience_ids"):
            data[key] = tuple(data[key])
        data["recorded_at"] = datetime.fromisoformat(data["recorded_at"])
        return cls(**data)


class ExperienceUsageJournal(Protocol):
    def record(self, usage: ExperienceUsageRecord) -> None: ...

    def for_search(
        self, *, tenant_id: str, workspace_id: str, search_run_id: str
    ) -> tuple[ExperienceUsageRecord, ...]: ...


class InMemoryExperienceUsageJournal:
    """Process-local journal; a durable backing serializes with ``to_payload``."""

    def __init__(self) -> None:
        self._records: list[ExperienceUsageRecord] = []
        self._lock = threading.Lock()

    def record(self, usage: ExperienceUsageRecord) -> None:
        with self._lock:
            self._records.append(usage)

    def for_search(self, *, tenant_id: str, workspace_id: str, search_run_id: str) -> tuple[ExperienceUsageRecord, ...]:
        with self._lock:
            return tuple(
                r
                for r in self._records
                if (r.tenant_id, r.workspace_id, r.search_run_id) == (tenant_id, workspace_id, search_run_id)
            )

    def purge_scope(
        self,
        tenant_id: str,
        workspace_id: str,
        *,
        authorization: AdasDataAuthorization,
        held_search_run_ids: frozenset[str] = frozenset(),
        only_search_run_ids: frozenset[str] | None = None,
    ) -> int:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        require_run_purge_authorization(
            authorization,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            only_search_run_ids=only_search_run_ids,
        )
        with self._lock:
            kept = [
                r
                for r in self._records
                if (r.tenant_id, r.workspace_id) != (tenant_id, workspace_id)
                or not purge_selects(r.search_run_id, held_search_run_ids, only_search_run_ids)
            ]
            removed = len(self._records) - len(kept)
            self._records = kept
        return removed
