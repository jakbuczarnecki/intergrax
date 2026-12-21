# © Artur Czarnecki. All rights reserved.

"""INV-30: every row of the agent-layer threat table names real evidence (AFS-W7-05).

Parses the threat table of ``AGENT_CONTRACTS_AND_ASSEMBLY_production_gates.md`` (section 40.7) and fails when a
row lacks one of the evidence columns, or names a file, symbol or test that does not exist. The check is on
existence only: it does not run the named tests and proves no control works.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DOC = _REPO_ROOT / "docs/project/architecture/satellites/AGENT_CONTRACTS_AND_ASSEMBLY_production_gates.md"
_HEADING = "## 40.7 Threat model (agent layer)"
_COLUMNS = (
    "Threat",
    "Vector",
    "Mitigation",
    "Enforcement point (file::symbol)",
    "Test (file::name)",
    "Limit of the claim",
    "Residual risk",
)
_REF = re.compile(r"`([^`\s]+\.py)::([A-Za-z_][A-Za-z0-9_]*)`")
_NO_TEST = "no dedicated test"


def _section_table(text: str) -> list[list[str]]:
    start = text.index(_HEADING)
    lines = text[start:].splitlines()[1:]
    rows: list[list[str]] = []
    in_table = False
    for line in lines:
        if line.startswith("## ") or line.startswith("---"):
            break
        if line.startswith("|"):
            in_table = True
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif in_table:
            break
    return rows


def _defined_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def check_threat_table(text: str, repo_root: Path) -> list[str]:
    """Return violations; an empty list means every row names existing evidence."""
    rows = _section_table(text)
    if not rows:
        return ["threat table not found"]
    header = rows[0]
    if tuple(header) != _COLUMNS:
        return [f"header differs from the required columns: {header}"]
    violations: list[str] = []
    data = [row for row in rows[2:]]
    if not data:
        return ["threat table has no rows"]
    for row in data:
        name = row[0] if row else "?"
        if len(row) != len(_COLUMNS):
            violations.append(f"{name}: expected {len(_COLUMNS)} cells, found {len(row)}")
            continue
        for column, cell in zip(_COLUMNS, row, strict=True):
            if not cell.strip():
                violations.append(f"{name}: empty column {column!r}")
        enforcement, tests = row[3], row[4]
        enforcement_refs = _REF.findall(enforcement)
        if not enforcement_refs:
            violations.append(f"{name}: no `file.py::symbol` reference in Enforcement point")
        test_refs = _REF.findall(tests)
        if not test_refs and _NO_TEST not in tests:
            violations.append(f"{name}: Test names no `file.py::test` and does not say '{_NO_TEST}'")
        for column, refs in (("Enforcement point", enforcement_refs), ("Test", test_refs)):
            for rel, symbol in refs:
                path = repo_root / rel
                if not path.is_file():
                    violations.append(f"{name}: {column} file does not exist: {rel}")
                elif symbol not in _defined_names(path):
                    violations.append(f"{name}: {column} symbol {symbol!r} is not defined in {rel}")
        for rel, symbol in test_refs:
            if not symbol.startswith("test_"):
                violations.append(f"{name}: Test reference {symbol!r} is not a test name")
    return violations


def _doc_text() -> str:
    return _DOC.read_text(encoding="utf-8")


def test_inv30_threat_table_rows_name_existing_evidence() -> None:
    assert check_threat_table(_doc_text(), _REPO_ROOT) == []


def test_inv30_threat_table_covers_every_documented_threat() -> None:
    rows = _section_table(_doc_text())
    names = {row[0].strip("*") for row in rows[2:]}
    assert len(names) == len(rows) - 2
    assert len(names) >= 11


def test_inv30_check_rejects_an_empty_evidence_column() -> None:
    text = _doc_text()
    mutated = text.replace("| An agent that can read the shared context view reads all keys in it. |", "|  |", 1)
    assert mutated != text
    violations = check_threat_table(mutated, _REPO_ROOT)
    assert any("empty column 'Residual risk'" in v for v in violations)


def test_inv30_check_rejects_a_missing_file() -> None:
    text = _doc_text().replace(
        "scripts/maintenance/check_agents_vendor_imports.py::main",
        "scripts/maintenance/no_such_gate_script.py::main",
        1,
    )
    violations = check_threat_table(text, _REPO_ROOT)
    assert any("file does not exist: scripts/maintenance/no_such_gate_script.py" in v for v in violations)


def test_inv30_check_rejects_a_missing_test_name() -> None:
    text = _doc_text().replace(
        "test_agents_do_not_import_vendor_sdks_directly",
        "test_agents_do_not_import_anything_at_all",
        1,
    )
    violations = check_threat_table(text, _REPO_ROOT)
    assert any("symbol 'test_agents_do_not_import_anything_at_all' is not defined" in v for v in violations)


def test_inv30_check_rejects_a_missing_enforcement_symbol() -> None:
    text = _doc_text().replace("::PromptDefenseMiddleware`", "::NoSuchMiddleware`", 1)
    violations = check_threat_table(text, _REPO_ROOT)
    assert any("symbol 'NoSuchMiddleware' is not defined" in v for v in violations)


def test_inv30_check_rejects_a_dropped_column() -> None:
    text = _doc_text().replace("| Limit of the claim | Residual risk |\n|", "| Residual risk |\n|", 1)
    assert check_threat_table(text, _REPO_ROOT) != []
