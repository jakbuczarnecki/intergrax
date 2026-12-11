#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""AFS-W2-03: EDER freeze counters (read-only).

Maps every row of the enterprise debt register to one freeze disposition and prints the counters.

PARTIAL has no register field (``disposition`` and ``lifecycle_state`` exclude it in ``register_schema.json``), so
it comes from ``partial_inventory.jsonl`` next to the register: one ``{"reg_id", "partial", "basis"}`` line per
assessed row. A row is partial when its source states that only part of the obligation is delivered; ``basis``
names that source or the closing evidence. While any register row is unassessed the state is NOT_ESTABLISHED
(EDER-F-0182). ``--check`` exits 1 unless PARTIAL is ESTABLISHED_ZERO and no row is DEFERRED, undisposed, or N/A
without evidence. A row is N/A only in a decided lifecycle state (SUPERSEDED, WITHDRAWN).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTER = REPO_ROOT / "docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl"

FIXED = "FIXED"
ACCEPTED_RESIDUAL = "ACCEPTED-RESIDUAL"
NA_EVIDENCED = "N/A-EVIDENCED"
NA_UNEVIDENCED = "N/A-UNEVIDENCED"
PARTIAL_STATE = "NOT_ESTABLISHED"
ESTABLISHED_ZERO = "ESTABLISHED_ZERO"
ESTABLISHED_NONZERO = "ESTABLISHED_NONZERO"
INVENTORY_NAME = "partial_inventory.jsonl"
DEFERRED = "DEFERRED"
UNDISPOSED = "UNDISPOSED"

Row = Mapping[str, Any]


def classify(row: Row) -> str:
    """Return the freeze disposition of one register row."""
    lifecycle = str(row.get("lifecycle_state") or "")
    disposition = str(row.get("disposition") or "")
    if disposition.startswith("DEFERRED"):
        return DEFERRED
    if lifecycle == "CLOSED":
        return FIXED
    if lifecycle == "EXCEPTION_ACCEPTED":
        return ACCEPTED_RESIDUAL
    if lifecycle in {"SUPERSEDED", "WITHDRAWN"}:
        return NA_EVIDENCED if row.get("closure_evidence") or row.get("superseded_by") else NA_UNEVIDENCED
    return UNDISPOSED


def load_rows(path: Path) -> list[Row]:
    rows: list[Row] = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_inventory(path: Path, rows: Sequence[Row]) -> dict[str, bool]:
    """Return ``reg_id -> partial``; a missing file means no row is assessed, an invalid entry is an error."""
    if not path.is_file():
        return {}
    known = {str(row.get("reg_id")) for row in rows}
    inventory: dict[str, bool] = {}
    for entry in load_rows(path):
        reg_id, partial = str(entry.get("reg_id")), entry.get("partial")
        if reg_id not in known or reg_id in inventory:
            raise ValueError(f"{path.name}: unknown or duplicate reg_id {reg_id}")
        if not isinstance(partial, bool) or not str(entry.get("basis") or "").strip():
            raise ValueError(f"{path.name}: {reg_id} needs a boolean 'partial' and a non-empty 'basis'")
        inventory[reg_id] = partial
    return inventory


def partial_state(unassessed: int, partial: int) -> str:
    if unassessed:
        return PARTIAL_STATE
    return ESTABLISHED_NONZERO if partial else ESTABLISHED_ZERO


def is_freeze_ready(by_class: Mapping[str, int], partial: str) -> bool:
    """Pure freeze condition: PARTIAL established at zero and no DEFERRED, UNDISPOSED or unevidenced N/A row."""
    return (
        partial == ESTABLISHED_ZERO
        and by_class.get(DEFERRED, 0) == 0
        and by_class.get(UNDISPOSED, 0) == 0
        and by_class.get(NA_UNEVIDENCED, 0) == 0
    )


def counters(rows: Sequence[Row], inventory: Mapping[str, bool] | None = None) -> dict[str, Any]:
    inventory = inventory or {}
    assessed = [inventory[str(r.get("reg_id"))] for r in rows if str(r.get("reg_id")) in inventory]
    unassessed, partial_rows = len(rows) - len(assessed), sum(assessed)
    partial = partial_state(unassessed, partial_rows)
    by_class = Counter(classify(row) for row in rows)
    undisposed_by_disposition = Counter(str(row.get("disposition")) for row in rows if classify(row) == UNDISPOSED)
    return {
        "rows": len(rows),
        "freeze_disposition": dict(sorted(by_class.items())),
        "undisposed_by_disposition": dict(sorted(undisposed_by_disposition.items())),
        "partial": partial,
        "partial_inventory": {"assessed": len(assessed), "partial": partial_rows, "unassessed": unassessed},
        "freeze_ready": is_freeze_ready(by_class, partial),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    parser.add_argument("--check", action="store_true", help="exit 1 unless the register is freezable")
    parser.add_argument("--partial-inventory", type=Path, help=f"default: {INVENTORY_NAME} next to the register")
    args = parser.parse_args(argv)
    rows = load_rows(args.register)
    result = counters(rows, load_inventory(args.partial_inventory or args.register.parent / INVENTORY_NAME, rows))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if args.check and not result["freeze_ready"] else 0


if __name__ == "__main__":
    sys.exit(main())
