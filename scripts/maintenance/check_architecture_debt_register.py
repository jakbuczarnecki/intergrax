#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""IDEAL-32.2 — architecture debt register content gate: every debt row of the main table is Closed."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTER = REPO_ROOT / "docs" / "project" / "technical" / "guides" / "ARCHITECTURE_DEBT_REGISTER.md"
COLUMNS = ("ID", "Layer", "Description", "Owner", "Target wave", "AUDIT-IDEAL ID", "Status")


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def check_register(path: Path) -> list[str]:
    """Return the sorted findings of the register at ``path``; an empty list means it passes."""
    if not path.is_file():
        return [f"missing register: {path}"]
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith("|") and tuple(_cells(line)) == COLUMNS), None)
    if header is None:
        return [f"debt table header not found: {' | '.join(COLUMNS)}"]
    rows: list[list[str]] = []
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        rows.append(_cells(line))
    if not rows:
        return ["debt table has no rows"]
    findings: list[str] = []
    for cells in rows:
        if len(cells) != len(COLUMNS):
            findings.append(f"{cells[0]}: expected {len(COLUMNS)} cells, found {len(cells)}")
        elif not cells[-1].startswith("**Closed**"):
            findings.append(f"{cells[0]}: not closed: {cells[-1]}")
    return sorted(findings)


def main() -> int:
    findings = check_register(REGISTER)
    for finding in findings:
        print(finding, file=sys.stderr)
    if findings:
        return 1
    print("OK: architecture debt register has no open rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
