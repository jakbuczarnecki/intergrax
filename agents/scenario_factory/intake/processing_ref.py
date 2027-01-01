# © Artur Czarnecki. All rights reserved.

"""Where a processing record lives."""

from __future__ import annotations

from dataclasses import dataclass

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.persistence import SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import PROCESSING_RECORD_KIND


@dataclass(frozen=True, slots=True)
class ProcessingRef:
    """Where a processing record lives; the scope comes from the caller's authenticated context."""

    scope: SfxScope
    work_item_id: str
    scenario_id: str
    processing_id: str

    def artifact_id(self, kind: str = PROCESSING_RECORD_KIND) -> str:
        # Hashed: a processing id may hold characters an artifact id segment cannot.
        key = canonical_digest({"processing_id": self.processing_id}).removeprefix("sha256:")[:32]
        return sfx_artifact_id(self.scenario_id, kind, key)
