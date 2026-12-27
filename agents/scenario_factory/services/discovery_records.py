# © Artur Czarnecki. All rights reserved.

"""``discovery.ports.DiscoveryRecords`` over the SFX artifact store."""

from __future__ import annotations

from ..contracts import BusinessProblemStatement, DiscoveryRecord
from ..persistence import SfxArtifactStore, SfxScope


class StoredDiscoveryRecords:
    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records

    def load_problem(self, *, tenant_id: str, workspace_id: str, artifact_id: str) -> BusinessProblemStatement | None:
        return self._records.current(SfxScope(tenant_id, workspace_id), artifact_id, BusinessProblemStatement)

    def load_discovery(self, *, tenant_id: str, workspace_id: str, artifact_id: str) -> DiscoveryRecord | None:
        return self._records.current(SfxScope(tenant_id, workspace_id), artifact_id, DiscoveryRecord)

    def append_discovery(self, record: DiscoveryRecord) -> None:
        self._records.append(SfxScope(record.tenant_id, record.workspace_id), record)
