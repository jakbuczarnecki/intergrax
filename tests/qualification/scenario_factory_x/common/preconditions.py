# © Artur Czarnecki. All rights reserved.

"""What a runner needs before a real run. Anything not provably there is listed as missing.

A gate or task acceptance counts only as a record file
``<qualification docs>/gate_records/<ID>.json`` = ``{"id": <ID>, "status": "REACHED" |
"ACCEPTED", "recorded_by": <person or owner>, "record_ref": <where it was decided>}``. This is
the convention of these runners; no runner writes such a file. A decision counts only when
``operator_decisions/<ID>.md`` states ``| **Status** | **DECIDED``. A clean tree also means
the records are committed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from .run_bundle import RunBundleRefused, TreeReader, read_tree_state

QUALIFICATION_DOCS = Path("docs/project/maintainers/qualification/scenario_factory_x")
_REACHED = ("REACHED", "ACCEPTED")


def missing_record(repo_root: Path, record_id: str) -> str | None:
    path = repo_root / QUALIFICATION_DOCS / "gate_records" / f"{record_id}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"record {record_id}: no readable {path.relative_to(repo_root).as_posix()}"
    if (
        not isinstance(record, dict)
        or record.get("id") != record_id
        or record.get("status") not in _REACHED
        or not record.get("recorded_by")
        or not record.get("record_ref")
    ):
        return f"record {record_id}: does not state a reached or accepted result with its source"
    return None


def missing_decision(repo_root: Path, decision_id: str) -> str | None:
    path = repo_root / QUALIFICATION_DOCS / "operator_decisions" / f"{decision_id}.md"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return f"decision {decision_id}: not signed (no record)"
    if "| **Status** | **DECIDED" not in text:
        return f"decision {decision_id}: its record is not DECIDED"
    return None


def missing_preconditions(
    repo_root: Path,
    *,
    records: Sequence[str],
    decisions: Sequence[str] = (),
    tree_state: TreeReader = read_tree_state,
) -> list[str]:
    missing: list[str] = []
    try:
        dirty = tree_state(repo_root).dirty_paths
        if dirty:
            missing.append(f"clean tree: {len(dirty)} modified or untracked paths")
    except RunBundleRefused as error:
        missing.append(f"clean tree: {error}")
    found = [missing_record(repo_root, item) for item in records]
    found += [missing_decision(repo_root, item) for item in decisions]
    return missing + [item for item in found if item is not None]
