# © Artur Czarnecki. All rights reserved.

"""AHS-W1-01: every node named in the W1 witness matrix exists, and every required row is present."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

_REPO_ROOT = Path(__file__).resolve().parents[5]
_MATRIX = _REPO_ROOT / "docs/project/maintainers/qualification/ahe_w1/AHS_W1_01_WITNESS_MATRIX.md"
_PREFIXES = {
    "U": "tests/unit/runtime/adaptive/agent_design_search",
    "I": "tests/integration/runtime/adaptive/agent_design_search",
}
_NODE = re.compile(r"`([UI])/([A-Za-z0-9_]+\.py)::([A-Za-z0-9_]+)`")
_REQUIRED_ROWS = (
    *(f"AHE-0004 R0{n}" for n in range(1, 5)),
    *(f"AHE-0005 R0{n}" for n in range(1, 7)),
    *(f"| AUD-{n:02d} |" for n in (1, 2, 3, 4, 5, 6, 7, 8, 10)),
    "| N10 ",
    "| Positive:",
)


def _nodes() -> list[tuple[str, str, str]]:
    return [(m.group(1), m.group(2), m.group(3)) for m in _NODE.finditer(_MATRIX.read_text(encoding="utf-8"))]


def test_matrix_names_nodes_and_required_rows() -> None:
    text = _MATRIX.read_text(encoding="utf-8")
    assert len(_nodes()) >= 60
    assert [row for row in _REQUIRED_ROWS if row not in text] == []


def test_every_matrix_node_exists() -> None:
    missing: list[str] = []
    for prefix, filename, name in _nodes():
        path = _REPO_ROOT / _PREFIXES[prefix] / filename
        if not path.is_file():
            missing.append(f"{prefix}/{filename}")
            continue
        defined = {
            node.name
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if name not in defined:
            missing.append(f"{prefix}/{filename}::{name}")
    assert missing == []
