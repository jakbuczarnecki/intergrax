# © Artur Czarnecki. All rights reserved.

"""PT-E03 (EQOA-A6-001): the architecture debt gate reads register rows, not only the file's presence."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.maintenance.check_architecture_debt_register import check_register

HEADER = (
    "| ID | Layer | Description | Owner | Target wave | AUDIT-IDEAL ID | Status |\n"
    "|----|-------|-------------|-------|-------------|----------------|--------|\n"
)
CLOSED = "| DEBT-1 | L | d | platform | W1 | AUDIT-IDEAL-1.1 | **Closed** (2026-01-01) |\n"
PLANNED = "| P1-X | L | d | platform | W1 | - | **Planned** - accepted |\n"


def _register(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "register.md"
    path.write_text(f"# Register\n\n{body}", encoding="utf-8")
    return path


def test_all_closed_register_has_no_findings(tmp_path: Path) -> None:
    assert check_register(_register(tmp_path, HEADER + CLOSED)) == []


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("DEBT-1 mentioned in prose only\n", id="header-missing"),
        pytest.param(HEADER, id="no-rows"),
        pytest.param(HEADER + CLOSED + PLANNED, id="planned-row"),
        pytest.param(HEADER + "| DEBT-2 | L | **Closed** |\n", id="malformed-row"),
    ],
)
def test_defective_register_is_reported(tmp_path: Path, body: str) -> None:
    assert check_register(_register(tmp_path, body))


def test_missing_register_is_reported(tmp_path: Path) -> None:
    assert check_register(tmp_path / "absent.md")


def test_annex_table_is_ignored(tmp_path: Path) -> None:
    annex = "\n## Annex\n\n| ID | Status |\n|----|--------|\n| A-1 | **Planned** |\n"
    assert check_register(_register(tmp_path, HEADER + CLOSED + annex)) == []


def test_tracked_register_passes() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    register = repo_root / "docs/project/technical/guides/ARCHITECTURE_DEBT_REGISTER.md"
    assert check_register(register) == []
