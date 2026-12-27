# © Artur Czarnecki. All rights reserved.

"""Read one referenced SFX record with its scope, scenario and digest verified."""

from __future__ import annotations

from ..contracts import ArtifactVersionRef, SfxArtifactRecord
from ..persistence import SfxArtifactStore, SfxIntegrityError, SfxNotFound, SfxScope


def load_ref[RecordT: SfxArtifactRecord](
    records: SfxArtifactStore,
    scope: SfxScope,
    scenario_id: str,
    ref: ArtifactVersionRef,
    record_type: type[RecordT],
) -> RecordT:
    """The exact version ``ref`` names, inside the caller scope and ``scenario_id``."""
    if ref.schema_id != record_type.SCHEMA_ID:
        raise SfxIntegrityError("reference names another contract")
    records.require_reference(scope, scenario_id, ref)
    record = records.get(scope, ref.artifact_id, ref.version, record_type)
    if record is None:
        raise SfxNotFound("referenced record does not exist in the caller scope")
    if record.scenario_id != scenario_id or record.canonical_digest != ref.canonical_digest:
        raise SfxIntegrityError("record does not match its reference")
    return record
