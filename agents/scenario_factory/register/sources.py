# © Artur Czarnecki. All rights reserved.

"""Reading the source records of one scenario; what cannot be read becomes a named gap, never a silent hole."""

from __future__ import annotations

from collections.abc import Callable

from ..persistence import SfxArtifactStore, SfxNotFound, SfxPersistenceError, SfxScope
from .contracts import GapSource, RegisterGap

#: What a missing, foreign, tampered or malformed stored record raises.
UNREADABLE = (SfxPersistenceError, ValueError, OSError)


class ScenarioSources:
    def __init__(self, records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> None:
        self.records = records
        self.scope = scope
        self.scenario_id = scenario_id
        self.gaps: set[RegisterGap] = set()

    def gap(self, source: GapSource, code: str, detail: str) -> None:
        self.gaps.add(RegisterGap(scenario_id=self.scenario_id, source=source, code=code, detail=detail))

    def read[T](self, source: GapSource, name: str, load: Callable[[], T | None]) -> T | None:
        """The record ``load`` answers; a missing or unreadable one is a gap named ``name``."""
        try:
            found = load()
        except SfxNotFound:
            self.gap(source, "sfx.register.source_missing", f"{name} is missing")
            return None
        except UNREADABLE:
            self.gap(source, "sfx.register.source_unreadable", f"{name} cannot be read; restore the record")
            return None
        if found is None:
            self.gap(source, "sfx.register.source_missing", f"{name} is missing")
        return found
