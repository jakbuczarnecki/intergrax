#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""AFS-W2-03: EDER freeze counters (read-only).

Maps every row of the enterprise debt register to one freeze disposition and prints the counters.
PARTIAL cannot be derived: no field has a defined PARTIAL vocabulary (``disposition`` and ``lifecycle_state``
exclude it in ``register_schema.json``; ``snapshot_currency`` and ``entry_kind`` are unconstrained and no row uses
them for PARTIAL), so it is reported as NOT_ESTABLISHED and ``--check`` fails on that state
(EDER-F-0182). ``--check`` also exits 1 while any row is DEFERRED, undisposed, or N/A without
evidence. A row is N/A only in a decided lifecycle state (SUPERSEDED, WITHDRAWN).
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


ESTABLISHED_ZERO = "ESTABLISHED_ZERO"


def is_freeze_ready(by_class: Mapping[str, int], partial: str) -> bool:
    """Pure freeze condition: PARTIAL established at zero and no DEFERRED, UNDISPOSED or unevidenced N/A row."""
    return (
        partial == ESTABLISHED_ZERO
        and by_class.get(DEFERRED, 0) == 0
        and by_class.get(UNDISPOSED, 0) == 0
        and by_class.get(NA_UNEVIDENCED, 0) == 0
    )


def counters(rows: Sequence[Row], partial: str = PARTIAL_STATE) -> dict[str, Any]:
    by_class = Counter(classify(row) for row in rows)
    undisposed_by_disposition = Counter(str(row.get("disposition")) for row in rows if classify(row) == UNDISPOSED)
    return {
        "rows": len(rows),
        "freeze_disposition": dict(sorted(by_class.items())),
        "undisposed_by_disposition": dict(sorted(undisposed_by_disposition.items())),
        "partial": partial,
        "freeze_ready": is_freeze_ready(by_class, partial),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    parser.add_argument("--check", action="store_true", help="exit 1 unless the register is freezable")
    args = parser.parse_args(argv)
    result = counters(load_rows(args.register))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if args.check and not result["freeze_ready"] else 0


if __name__ == "__main__":
    sys.exit(main())
