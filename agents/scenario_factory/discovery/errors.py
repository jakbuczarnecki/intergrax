# © Artur Czarnecki. All rights reserved.

"""Typed fail-closed errors and the tenant scope guard of discovery and specification."""

from __future__ import annotations

from dataclasses import dataclass

from agents.scenario_factory.contracts import SfxArtifactRecord


class DiscoveryError(ValueError):
    """A discovery or specification operation was refused; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class ScopeMismatchError(DiscoveryError):
    """A record belongs to another tenant, workspace, work item or scenario."""

    def __init__(self, message: str) -> None:
        super().__init__("sfx.discovery.scope_mismatch", message)


@dataclass(frozen=True, slots=True)
class Scope:
    """The caller's authenticated tenant and workspace."""

    tenant_id: str
    workspace_id: str

    def __post_init__(self) -> None:
        if not self.tenant_id.strip() or not self.workspace_id.strip():
            raise ScopeMismatchError("tenant_id and workspace_id are required")

    def require(self, *records: SfxArtifactRecord) -> None:
        """Refuse foreign or tampered records; all must belong to one scenario."""
        for record in records:
            if (record.tenant_id, record.workspace_id) != (self.tenant_id, self.workspace_id):
                raise ScopeMismatchError(f"{record.SCHEMA_ID} is outside the caller's tenant scope")
            record.verify_digest()
        owners = {(record.work_item_id, record.scenario_id) for record in records}
        if len(owners) > 1:
            raise ScopeMismatchError("records belong to different work items or scenarios")
