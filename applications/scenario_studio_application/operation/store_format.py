# © Artur Czarnecki. All rights reserved.

"""The marker of a data directory: which installation it is and which format it has."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from scenario_studio_application.operation.errors import OperationRefused

MARKER = "studio_store.json"
#: Format this program writes and reads.
FORMAT = 1


@dataclass(frozen=True)
class StoreMarker:
    format: int
    installation_id: str


def read_marker(data: Path) -> StoreMarker | None:
    path = data / MARKER
    if not path.is_file():
        return None
    damaged = OperationRefused("sfx.store.marker_damaged", f"{MARKER} cannot be read; restore it from a backup")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise damaged from error
    match document:
        case {"format": int(version), "installation_id": str(identity)} if version >= 1 and identity:
            return StoreMarker(version, identity)
    raise damaged


def write_marker(data: Path, marker: StoreMarker) -> None:
    """Replaced as a whole, so an interrupted write leaves the marker before it."""
    temporary = data / f".{MARKER}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(
        json.dumps({"format": marker.format, "installation_id": marker.installation_id}), encoding="utf-8"
    )
    os.replace(temporary, data / MARKER)


def new_marker() -> StoreMarker:
    return StoreMarker(FORMAT, str(uuid.uuid4()))
