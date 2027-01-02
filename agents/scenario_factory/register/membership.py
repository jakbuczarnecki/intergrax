# © Artur Czarnecki. All rights reserved.

"""Which scenarios the register of one customer holds, and which of them are live (SFP-S16-01).

One rule for the register and for everything that asks "what does this customer already have".
"""

from __future__ import annotations

from collections import defaultdict
from typing import Final

from ..contracts import ScenarioCatalogEntry
from ..persistence import SfxArtifactStore, SfxScope
from ..persistence.scope import (
    CATALOG_ENTRY_KIND,
    DEPLOYMENT_RECORD_KIND,
    INTEGRATION_USE_APPROVAL_KIND,
    INTEGRATION_USE_KIND,
    LIFECYCLE_KIND,
    SCENARIO_OWNER_KIND,
)
from .sources import UNREADABLE

MEMBERSHIP_KINDS: Final = frozenset(
    {
        LIFECYCLE_KIND,
        CATALOG_ENTRY_KIND,
        DEPLOYMENT_RECORD_KIND,
        INTEGRATION_USE_KIND,
        INTEGRATION_USE_APPROVAL_KIND,
        SCENARIO_OWNER_KIND,
    }
)


def scenario_artifacts(records: SfxArtifactStore, scope: SfxScope) -> dict[str, list[tuple[str, str]]]:
    """``(kind, artifact_id)`` of every scenario of the register, only from the caller's partition."""
    found: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for artifact_id in records.workspace_artifact_ids(scope):
        parts = artifact_id.split(":")
        if len(parts) >= 3 and parts[0] == "sfx":
            found[parts[1]].append((parts[2], artifact_id))
    return {
        scenario_id: artifacts
        for scenario_id, artifacts in found.items()
        if any(kind in MEMBERSHIP_KINDS for kind, _ in artifacts)
    }


def live_scenarios(records: SfxArtifactStore, scope: SfxScope) -> tuple[str, ...]:
    """Scenarios that are not retired. A catalog entry that cannot be read does not retire anything."""
    live: list[str] = []
    for scenario_id, artifacts in scenario_artifacts(records, scope).items():
        states: list[str] = []
        for kind, artifact_id in artifacts:
            if kind != CATALOG_ENTRY_KIND:
                continue
            try:
                entry = records.current(scope, artifact_id, ScenarioCatalogEntry)
            except UNREADABLE:
                entry = None
            states.append("unknown" if entry is None else entry.listing_state)
        if not states or any(state != "retired" for state in states):
            live.append(scenario_id)
    return tuple(sorted(live))
