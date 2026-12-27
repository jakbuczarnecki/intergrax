# © Artur Czarnecki. All rights reserved.

"""Tenant and scenario scope checks shared by the blueprint modules."""

from __future__ import annotations

from ..contracts import SfxArtifactRecord
from .errors import BlueprintError


def _scope(record: SfxArtifactRecord) -> tuple[str, str, str, str]:
    return (record.tenant_id, record.workspace_id, record.work_item_id, record.scenario_id)


def require_same_scope(anchor: SfxArtifactRecord, *others: SfxArtifactRecord) -> None:
    """Verify every record's digest and that all records belong to one scope."""
    anchor.verify_digest()
    for other in others:
        other.verify_digest()
        if _scope(other) != _scope(anchor):
            raise BlueprintError("SFX records of different scopes", code="sfx.blueprint.scope_mismatch")
