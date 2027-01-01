# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""One execution budget ledger owner: no competing ledger (IIS-W2-03 N3, IIS-W5-07 N2)."""

from __future__ import annotations

import ast
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[5]
_PACKAGES = ("intergrax", "agents", "applications")
_BUDGET = "intergrax/runtime/execution/budget"
_LEDGER_CLASSES = frozenset(
    {"InMemoryExecutionBudgetLedger", "DurableExecutionBudgetLedger", "SharedDurableExecutionBudgetLedger"}
)


def _production_sources() -> Iterator[Path]:
    # Pruned while walking: application folders carry large untracked build trees.
    for package in _PACKAGES:
        for directory, folders, names in os.walk(_REPO_ROOT / package):
            folders[:] = [name for name in folders if name not in {"tests", "__pycache__", ".venv", "node_modules"}]
            yield from (Path(directory) / name for name in names if name.endswith(".py"))


def _production_trees() -> list[tuple[str, ast.Module]]:
    trees: list[tuple[str, ast.Module]] = []
    for path in _production_sources():
        relative = path.relative_to(_REPO_ROOT)
        trees.append((relative.as_posix(), ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))))
    return trees


def test_child_budget_accounting_is_implemented_only_by_the_budget_package() -> None:
    implementations: set[tuple[str, str]] = set()
    constructions: set[str] = set()
    for file, tree in _production_trees():
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                methods = {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
                if "grant_child_budget" in methods:
                    implementations.add((file, node.name))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _LEDGER_CLASSES:
                constructions.add(file)

    assert implementations == {
        # the two protocols: the runtime one and its contract-level port
        (f"{_BUDGET}/ledger.py", "ExecutionBudgetLedger"),
        ("intergrax/contracts/execution_budget_ledger_port.py", "ExecutionBudgetLedgerPort"),
        (f"{_BUDGET}/ledger.py", "InMemoryExecutionBudgetLedger"),
        (f"{_BUDGET}/persistence.py", "DurableExecutionBudgetLedger"),
    }
    # Everyone else receives a ledger or asks the canonical factory for it.
    assert constructions <= {f"{_BUDGET}/ledger.py", f"{_BUDGET}/persistence.py"}
