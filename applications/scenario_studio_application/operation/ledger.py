# © Artur Czarnecki. All rights reserved.

"""The deletions of an installation as a file, kept beside the backups for when the data directory is lost."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from scenario_studio_application.host.resources import long_path
from scenario_studio_application.operation.deletions import Deletion, read_deletions
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.store_format import read_marker

_SCHEMA = "scenario-studio-deletions-1"


def export_deletions(data: Path, out: Path) -> int:
    """Writes every deletion proven in ``data``; safe while hosts run. Returns their number."""
    data = long_path(data)
    marker = read_marker(data)
    if marker is None:
        raise OperationRefused("sfx.store.unmarked", "the data directory has no marker; start the host or upgrade it")
    entries = read_deletions(data)
    document = {
        "schema": _SCHEMA,
        "installation_id": marker.installation_id,
        "exported_at": datetime.now(UTC).isoformat(),
        "deletions": [
            {
                "tenant_id": item.tenant_id,
                "proof_digest": item.proof_digest,
                "closure": item.closure,
                "targets": [list(target) for target in item.targets],
            }
            for item in entries
        ],
    }
    out.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return len(entries)


def read_ledger(path: Path, installation_id: str) -> tuple[Deletion, ...]:
    damaged = OperationRefused("sfx.restore.ledger_damaged", "the file of deletions is not readable as one")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["schema"] != _SCHEMA:
            raise damaged
        if document["installation_id"] != installation_id:
            raise OperationRefused("sfx.restore.other_installation", "the deletions are of another installation")
        return tuple(
            Deletion(
                str(item["tenant_id"]),
                str(item["proof_digest"]),
                bool(item["closure"]),
                tuple((str(workspace), str(digest)) for workspace, digest in item["targets"]),
            )
            for item in document["deletions"]
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise damaged from error
