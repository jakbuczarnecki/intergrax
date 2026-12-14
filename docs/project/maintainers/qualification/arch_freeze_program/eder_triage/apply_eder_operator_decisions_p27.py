#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""AFS-W2-03-P27: apply the register edits of the Operator's final EDER decisions.

``EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl`` holds, per row, the exact fields to set (all text is final, nothing is
filled in at apply time). Groups: ``SHAFIX`` (correct the cited commit of the 101 rows accepted in P18; no other
field changes), ``F1``, ``F1X``, ``RATIFY``, ``D0171`` and ``Q`` (new EXCEPTION_ACCEPTED rows). A row is changed only
when it is byte-identical to the one the edit was prepared against (``base_sha256``); a changed row refuses the whole
run and nothing is written. The tool never writes a name, a date or a signature.

Usage (repository root)::

    python <this file> [--dry-run]

Exit codes: 0 applied (or dry run clean), 1 refused (nothing written).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[6]
QUAL = "docs/project/maintainers/qualification"
DEFAULT_REGISTER = ROOT / QUAL / "enterprise_debt_register/register.jsonl"
DEFAULT_EDITS = Path(__file__).resolve().parent / "EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl"


def row_hash(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def plan(
    edits: list[dict[str, Any]], rows: dict[str, dict[str, Any]], groups: list[str] | None = None
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """(new rows by id, problems). Problems refuse the whole run."""
    changed: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    seen: set[str] = set()
    for edit in edits:
        if groups and edit["group"] not in groups:
            continue
        rid = edit["reg_id"]
        row = rows.get(rid)
        if rid in seen:
            problems.append(f"{rid}: listed twice")
        elif row is None:
            problems.append(f"{rid}: not in the register")
        elif row_hash(row) != edit["base_sha256"]:
            state = row.get("lifecycle_state")
            problems.append(f"{rid}: the register row changed since the edit was prepared (state {state})")
        else:
            changed[rid] = {**row, **edit["set"]}
        seen.add(rid)
    return changed, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    parser.add_argument("--edits", type=Path, default=DEFAULT_EDITS)
    parser.add_argument("--groups", nargs="*", help="apply only these groups")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    edits = [json.loads(x) for x in args.edits.read_text(encoding="utf-8").splitlines() if x.strip()]
    lines = args.register.read_text(encoding="utf-8").split("\n")
    rows = {json.loads(x)["reg_id"]: json.loads(x) for x in lines if x.strip()}
    changed, problems = plan(edits, rows, args.groups)
    if problems:
        print("REFUSED, nothing written:")
        print("\n".join(f"  {p}" for p in problems))
        return 1
    out = []
    for line in lines:
        rid = json.loads(line)["reg_id"] if line.strip() else None
        out.append(json.dumps(changed[rid], ensure_ascii=False) if rid in changed else line)
    print(f"{len(changed)} rows changed" + (" (dry run, not written)" if args.dry_run else ""))
    if not args.dry_run:
        args.register.write_text("\n".join(out), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
