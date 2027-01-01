# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""No production path starts a child Execution or an agent around child admission (IIS-W2-02, IIS-W4-02)."""

from __future__ import annotations

import ast
import os
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PACKAGES = ("intergrax", "agents", "applications")
_EXECUTION = "intergrax/runtime/execution"


def _production_sources() -> Iterator[Path]:
    # Pruned while walking: application folders carry large untracked build trees.
    for package in _PACKAGES:
        for directory, folders, names in os.walk(_REPO_ROOT / package):
            folders[:] = [name for name in folders if name not in {"tests", "__pycache__", ".venv", "node_modules"}]
            yield from (Path(directory) / name for name in names if name.endswith(".py"))


@cache
def _calls() -> tuple[tuple[str, str, bool], ...]:
    """(called name, file, passes parent_execution_id) for every production call."""
    found: list[tuple[str, str, bool]] = []
    for path in _production_sources():
        relative = path.relative_to(_REPO_ROOT)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func.value if isinstance(node.func, ast.Subscript) else node.func
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            else:
                continue
            with_parent = any(keyword.arg == "parent_execution_id" for keyword in node.keywords)
            found.append((name, relative.as_posix(), with_parent))
    return tuple(found)


def _files_calling(*names: str, with_parent: bool = False) -> set[str]:
    return {file for name, file, parent in _calls() if name in names and (parent or not with_parent)}


def test_only_the_child_runner_mints_a_child_execution() -> None:
    assert _files_calling("mint_child_execution_id", "mint_child_execution_identity") == {
        f"{_EXECUTION}/child.py",
        # the identity authority the runner mints through
        f"{_EXECUTION}/identity_authority.py",
    }


def test_only_the_child_runner_and_the_root_runtime_open_an_execution_boundary() -> None:
    assert _files_calling("ExecutionBoundary") == {f"{_EXECUTION}/child.py", f"{_EXECUTION}/runtime.py"}


def test_child_identity_is_bound_only_by_admitted_owners() -> None:
    assert _files_calling("ExecutionIdentityBinding", with_parent=True) == {
        f"{_EXECUTION}/child.py",
        # carry the identity of an already admitted child to a delegated provider; they mint nothing
        f"{_EXECUTION}/delegated_execution/context_projection.py",
        f"{_EXECUTION}/delegated_execution/service.py",
    }


def test_an_agent_is_invoked_only_from_an_admitted_execution() -> None:
    assert _files_calling("run_with_result", "run_agent", "run_agent_with_result") == {
        f"{_EXECUTION}/agentic.py",
        # the root work of an admitted host task
        f"{_EXECUTION}/host_task.py",
    }
    # Graph nodes reach the executor only as the delegate of an admitted child.
    assert _files_calling("AgentExecutor") == {"intergrax/runtime/nexus/execution/graph_executor.py"}
