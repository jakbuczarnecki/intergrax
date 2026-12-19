#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""AFS-W2-03-P30 (PR B): apply the Operator-tier register edits of the Operator's EDER decisions of 2026-12-14.

``EDER_REGISTER_EDITS_AFS_W2_03_P30_B.jsonl`` holds per row the exact fields to set (all text is final). A row is
changed only when it is byte-identical to the row the edit was prepared against, ignoring the fields the agent-tier PR
(P30 A) and the triage gate write (``needs_independent_audit``, ``needs_independent_audit_reason``,
``frz_arch_freeze_impact``, ``current_head_evidence``, ``lifecycle_state``, ``triage_blockers``); a changed row or a row
already in a terminal state refuses the whole run and nothing is written. The tool writes no name, date or signature.
After applying, run ``scripts/qualification/ec_register_triage.py`` and then with ``--check``.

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
DEFAULT_EDITS = Path(__file__).resolve().parent / "EDER_REGISTER_EDITS_AFS_W2_03_P30_B.jsonl"
IGNORED = frozenset(
    {
        "needs_independent_audit",
        "needs_independent_audit_reason",
        "frz_arch_freeze_impact",
        "current_head_evidence",
        "lifecycle_state",
        "triage_blockers",
    }
)
TERMINAL = frozenset({"CLOSED", "EXCEPTION_ACCEPTED", "SUPERSEDED", "WITHDRAWN"})


def row_hash(row: dict[str, Any]) -> str:
    kept = {k: v for k, v in row.items() if k not in IGNORED}
    return hashlib.sha256(json.dumps(kept, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def plan(edits: list[dict[str, Any]], rows: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """(new rows by id, problems). Problems refuse the whole run."""
    changed: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for edit in edits:
        rid = edit["reg_id"]
        row = rows.get(rid)
        if rid in changed:
            problems.append(f"{rid}: listed twice")
        elif row is None:
            problems.append(f"{rid}: not in the register")
        elif row.get("lifecycle_state") in TERMINAL:
            problems.append(f"{rid}: already in the terminal state {row.get('lifecycle_state')}")
        elif row_hash(row) != edit["base_sha256"]:
            problems.append(f"{rid}: the register row changed since the edit was prepared")
        else:
            changed[rid] = {**row, **edit["set"]}
    return changed, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    parser.add_argument("--edits", type=Path, default=DEFAULT_EDITS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    edits = [json.loads(x) for x in args.edits.read_text(encoding="utf-8").splitlines() if x.strip()]
    lines = args.register.read_text(encoding="utf-8").split("\n")
    rows = {json.loads(x)["reg_id"]: json.loads(x) for x in lines if x.strip()}
    changed, problems = plan(edits, rows)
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
