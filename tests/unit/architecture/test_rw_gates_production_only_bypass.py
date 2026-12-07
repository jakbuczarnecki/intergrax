"""T-IGX-043-J production-only bypass gate (NT-PRD-08-1).

A branch taken only in production mode must not skip a control: its body may not
consist solely of ``pass`` / ``continue`` / log calls / a permissive ``return``.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]
_PRODUCT_ROOTS = ("intergrax", "agents", "applications")
_PRODUCTION_FLAGS = ("production_mode", "is_production", "is_production_mode")
_STRICT_MEMBERS = ("ExecutionMode.STRICT",)


def _is_production_condition(test: ast.expr) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_production_condition(value) for value in test.values)
    if isinstance(test, ast.Name):
        return test.id in _PRODUCTION_FLAGS
    if isinstance(test, ast.Attribute):
        return test.attr in _PRODUCTION_FLAGS
    if isinstance(test, ast.Call):
        return ast.unparse(test.func).split(".")[-1].lstrip("_").startswith("is_production")
    if isinstance(test, ast.Compare) and isinstance(test.ops[0], (ast.Eq, ast.Is)):
        return ast.unparse(test.comparators[0]) in _STRICT_MEMBERS
    return False


def _is_skip_statement(node: ast.stmt) -> bool:
    if isinstance(node, (ast.Pass, ast.Continue)):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return ast.unparse(node.value.func).startswith(("logger.", "log.", "warnings."))
    if isinstance(node, ast.Return):
        value = node.value
        return value is None or isinstance(value, (ast.Constant, ast.Name, ast.List, ast.Tuple))
    return False


def _production_only_bypasses(path: str, source: str) -> Iterator[str]:
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(function):
            if (
                isinstance(node, ast.If)
                and _is_production_condition(node.test)
                and all(_is_skip_statement(item) for item in node.body)
            ):
                yield f"{path}::{function.name}"


def test_nt_prd_08_1_no_production_only_control_bypass() -> None:
    findings: set[str] = set()
    for root in _PRODUCT_ROOTS:
        for file in sorted((_REPO / root).rglob("*.py")):
            rel = file.relative_to(_REPO).as_posix()
            if "/tests/" in rel:
                continue
            source = file.read_text(encoding="utf-8-sig")
            if "production" in source or "ExecutionMode.STRICT" in source:
                findings.update(_production_only_bypasses(rel, source))
    assert sorted(findings) == []


@pytest.mark.parametrize(
    "condition",
    [
        "production_mode",
        "config.production_mode and unknown",
        "_is_production_environment(env)",
        "env.execution_mode is ExecutionMode.STRICT",
    ],
)
def test_nt_prd_08_1_gate_detects_seeded_bypass(condition: str) -> None:
    seeded = (
        "def check(env):\n"
        f"    if {condition}:\n"
        "        logger.warning('skipped')\n"
        "        return None\n"
        "    raise ValueError('control')\n"
    )
    assert list(_production_only_bypasses("applications/seeded.py", seeded))
