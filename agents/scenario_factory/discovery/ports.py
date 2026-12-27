# © Artur Czarnecki. All rights reserved.

"""Record access the discovery agent needs from the persistence owner (SFS-W1-02)."""

from __future__ import annotations

from typing import Protocol

from agents.scenario_factory.contracts import BusinessProblemStatement, DiscoveryRecord


class DiscoveryRecords(Protocol):
    """Tenant-scoped reads and an append of CON-01/CON-02 versions.

    A load returns the latest version or ``None``. ``append_discovery`` must refuse a version
    that does not follow the stored one.
    """

    def load_problem(
        self, *, tenant_id: str, workspace_id: str, artifact_id: str
    ) -> BusinessProblemStatement | None: ...

    def load_discovery(self, *, tenant_id: str, workspace_id: str, artifact_id: str) -> DiscoveryRecord | None: ...

    def append_discovery(self, record: DiscoveryRecord) -> None: ...
