# © Artur Czarnecki. All rights reserved.

"""The marker of a data directory: which installation it is and which format it has.

Format 0 is a directory filled before the marker existed. A program never reads a newer format:
:func:`read_marker` refuses it for the host and for every command.
"""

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
        case {"format": int(version), "installation_id": str(identity)} if version >= 0 and identity:
            if version > FORMAT:
                raise OperationRefused(
                    "sfx.store.newer",
                    f"the data directory has format {version}, this program knows {FORMAT}; use the newer program",
                )
            return StoreMarker(version, identity)
    raise damaged


def write_marker(data: Path, marker: StoreMarker) -> None:
    """Replaced as a whole, so an interrupted write leaves the marker before it."""
    temporary = data / f".{MARKER}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(
        json.dumps({"format": marker.format, "installation_id": marker.installation_id}), encoding="utf-8"
    )
    os.replace(temporary, data / MARKER)


def new_marker(version: int = FORMAT) -> StoreMarker:
    return StoreMarker(version, str(uuid.uuid4()))


def holds_stores(data: Path) -> bool:
    """Whether something was already stored here."""
    return any(data.glob("*.sqlite")) or (data / "objects").is_dir()
