# © Artur Czarnecki. All rights reserved.

"""AHS-W1-01: the W1 witness matrix is complete, and every node it names is a real, active test."""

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
_BOUND_SHA = re.compile(r"merge commit `([0-9a-f]{40})`")
_TR_ROWS = (
    "cancellation",
    "baseline accounting failure",
    "candidate accounting failure",
    "admission rejection",
    "no sealed bundle on failure",
    "unknown consumption never zero",
    "scoped reads",
    "deterministic digests",
    "import without side effects",
)
REQUIRED_LABELS = (
    *(f"AHE-0004 R0{n}" for n in range(1, 5)),
    *(f"AHE-0005 R0{n}" for n in range(1, 7)),
    *(f"AUD-{n:02d}" for n in (1, 2, 3, 4, 5, 6, 7, 8, 10)),
    *_TR_ROWS,
    *(f"N{n:02d}" for n in range(1, 11)),
    "Positive: distinct identities",
    "Positive: canonical root",
    "Positive: independent",
    "Positive: no external effects",
    "Positive: product profile",
    "5.29 controller imports",
    *("C06", "C10", "C11", "C12", "P4", "P8"),
)
_SKIP_NAMES = {"skip", "skipif", "xfail"}


def row_nodes(text: str) -> dict[str, list[tuple[str, str, str]]]:
    """Table rows keyed by their first cell, each with the nodes named anywhere in the row."""
    rows: dict[str, list[tuple[str, str, str]]] = {}
    for line in text.splitlines():
        if not line.startswith("| ") or line.startswith("|---"):
            continue
        label = line.split("|")[1].strip()
        rows[label] = [(m.group(1), m.group(2), m.group(3)) for m in _NODE.finditer(line)]
    return rows


def missing_labels(rows: dict[str, list[tuple[str, str, str]]]) -> list[str]:
    missing: list[str] = []
    for required in REQUIRED_LABELS:
        matches = [nodes for label, nodes in rows.items() if label.startswith(required)]
        if not matches or not any(matches):
            missing.append(required)
    return missing


def _is_skip_marker(expr: ast.expr) -> bool:
    target = expr.func if isinstance(expr, ast.Call) else expr
    return isinstance(target, ast.Attribute) and target.attr in _SKIP_NAMES


def node_problem(source: str, name: str) -> str | None:
    """None when `name` is an active module-level test function or a test-class method; else the reason."""
    tree = ast.parse(source)
    for stmt in tree.body:  # module-level skip marks
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets):
            if any(_is_skip_marker(n) for n in ast.walk(stmt.value) if isinstance(n, ast.expr)):
                return "module pytestmark skips or xfails"
    candidates: list[tuple[ast.AST, list[ast.expr]]] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == name:
            candidates.append((stmt, stmt.decorator_list))
        if isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            for inner in stmt.body:
                if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)) and inner.name == name:
                    candidates.append((inner, [*stmt.decorator_list, *inner.decorator_list]))
    if not candidates:
        return "not a module-level test function or test-class method"
    if not name.startswith("test"):
        return "not a test name"
    for func, decorators in candidates:
        for deco in decorators:
            if any(_is_skip_marker(n) for n in ast.walk(deco) if isinstance(n, ast.expr)):
                return "decorated with skip, skipif or xfail"
        for call in ast.walk(func):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in _SKIP_NAMES
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "pytest"
            ):
                return "calls pytest.skip or pytest.xfail in its body"
    return None


def node_problems(nodes: list[tuple[str, str, str]]) -> list[str]:
    problems: list[str] = []
    for prefix, filename, name in sorted(set(nodes)):
        path = _REPO_ROOT / _PREFIXES[prefix] / filename
        if not path.is_file():
            problems.append(f"{prefix}/{filename}: file missing")
            continue
        problem = node_problem(path.read_text(encoding="utf-8"), name)
        if problem:
            problems.append(f"{prefix}/{filename}::{name}: {problem}")
    return problems


def test_every_required_row_label_has_a_node() -> None:
    assert missing_labels(row_nodes(_MATRIX.read_text(encoding="utf-8"))) == []


def test_every_matrix_node_is_an_active_test() -> None:
    nodes = [n for found in row_nodes(_MATRIX.read_text(encoding="utf-8")).values() for n in found]
    assert len(nodes) >= 60
    assert node_problems(nodes) == []


def test_matrix_is_bound_to_a_full_sha() -> None:
    assert _BOUND_SHA.search(_MATRIX.read_text(encoding="utf-8")) is not None


def test_negative_missing_label_and_empty_row_are_detected() -> None:
    table = (
        "| AUD-01 | x | `U/a.py::test_a` |\n"
        "| N01 foreign tenant | `I/b.py::test_b` |\n"
        "| N02 foreign workspace | no node |\n"
    )
    missing = missing_labels(row_nodes(table))
    assert "N02" in missing and "AUD-02" in missing
    assert "AUD-01" not in missing and "N01" not in missing


def test_negative_nested_helper_is_refused() -> None:
    source = "def test_outer():\n    def test_inner():\n        pass\n"
    assert node_problem(source, "test_outer") is None
    assert node_problem(source, "test_inner") is not None
    assert node_problem("def helper():\n    pass\n", "helper") is not None


def test_negative_skip_and_xfail_are_refused() -> None:
    skipped = "import pytest\n@pytest.mark.skip(reason='x')\ndef test_a():\n    pass\n"
    xfailed = "import pytest\n@pytest.mark.xfail\ndef test_a():\n    pass\n"
    skipif = "import pytest\n@pytest.mark.skipif(True, reason='x')\nasync def test_a():\n    pass\n"
    module_skip = "import pytest\npytestmark = [pytest.mark.skip]\ndef test_a():\n    pass\n"
    class_skip = "import pytest\n@pytest.mark.skip\nclass TestX:\n    def test_a(self):\n        pass\n"
    for source in (skipped, xfailed, skipif, module_skip, class_skip):
        assert node_problem(source, "test_a") is not None
    body_skip = "import pytest\ndef test_a():\n    pytest.skip('x')\n"
    body_xfail = "import pytest\ndef test_a():\n    if True:\n        pytest.xfail('x')\n"
    assert node_problem(body_skip, "test_a") is not None
    assert node_problem(body_xfail, "test_a") is not None
    assert node_problem("class TestX:\n    def test_a(self):\n        pass\n", "test_a") is None
    assert node_problem("def test_a():\n    pass\n", "test_a") is None
