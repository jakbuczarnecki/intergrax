# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from intergrax.fastapi_core.runs.models import RunResponse, RunStatus


class RunStore(ABC):
    """
    Abstract run storage contract.

    API layer MUST depend only on this interface.
    """

    @abstractmethod
    def create(self) -> RunResponse:
        raise NotImplementedError

    def record_owner(self, run_id: str, tenant_id: str) -> None:
        """Record the tenant that owns a run. A store that does not override this keeps no owner."""

    def owner_tenant(self, run_id: str) -> str | None:
        """Owning tenant, or None when unknown; the API then serves the run to nobody."""
        return None

    @abstractmethod
    def get(self, run_id: str) -> RunResponse:
        raise NotImplementedError

    @abstractmethod
    def cancel(self, run_id: str) -> RunResponse:
        raise NotImplementedError

    @abstractmethod
    def update_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        error_type: str | None = None,
        error_message: str | None = None,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
        duration_ms: int | None = None,
        result_payload: dict | None = None,
    ) -> RunResponse:
        raise NotImplementedError
