# © Artur Czarnecki. All rights reserved.

"""Read of a record that the mission order pins by reference and digest."""

from __future__ import annotations

from ..contracts import ArtifactVersionRef
from ..contracts.base import SfxArtifactRecord
from ..persistence import SfxArtifactStore, SfxScope
from .errors import MissionRefused


def read_pinned[RecordT: SfxArtifactRecord](
    records: SfxArtifactStore, scope: SfxScope, ref: ArtifactVersionRef, record_type: type[RecordT]
) -> RecordT:
    record = records.get(scope, ref.artifact_id, ref.version, record_type)
    if record is None or record.verify_digest().artifact_ref() != ref:
        raise MissionRefused("record_unavailable", f"no record {ref.artifact_id} with the pinned digest")
    return record
