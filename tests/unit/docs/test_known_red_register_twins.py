# © Artur Czarnecki. All rights reserved.

"""The known-red register and its markdown twin must agree on which rows are resolved."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
PROGRAM = REPO / "docs" / "project" / "maintainers" / "qualification" / "arch_freeze_program"

_ROW_ID = re.compile(r"^\|\s*(KR-\d+)\s*\|")


def _fixed_in_json() -> set[str]:
    register = json.loads((PROGRAM / "known_red_register.v1.json").read_text(encoding="utf-8"))
    return {row["id"] for row in register["rows"] if row.get("status") == "FIXED"}


def _resolved_in_markdown() -> set[str]:
    text = (PROGRAM / "KNOWN_RED_REGISTER.md").read_text(encoding="utf-8")
    return {match.group(1) for line in text.splitlines() if "(resolved)" in line and (match := _ROW_ID.match(line))}


def test_fixed_rows_match_resolved_markers() -> None:
    fixed = _fixed_in_json()
    resolved = _resolved_in_markdown()

    assert fixed, "no FIXED rows read from known_red_register.v1.json"
    assert fixed == resolved, (
        f"FIXED in JSON but not marked (resolved) in markdown: {sorted(fixed - resolved)}; "
        f"marked (resolved) in markdown but not FIXED in JSON: {sorted(resolved - fixed)}"
    )
