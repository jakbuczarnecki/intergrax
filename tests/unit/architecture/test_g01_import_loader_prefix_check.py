# © Artur Czarnecki. All rights reserved.

"""PT-G01 (S11) — importlib prefix check of the data-driven loaders (DP-21, A4-007).

Seam ledger ``dynamic_import``: a loader calls ``require_import_allowed`` on the module name before
it imports it. The readiness scoreboard uses its own inventory guard. An import of a literal string
is not data-driven and is not checked.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest
from testing_support.relocated_application_modules import RELOCATED_APPLICATION_MODULES, python_files

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCAN_ROOTS = ("intergrax/applications", "intergrax/agents/readiness", *RELOCATED_APPLICATION_MODULES)
_ALLOWLIST_GUARD = "require_import_allowed"
_SCOREBOARD = "intergrax/agents/readiness/scoreboard.py"
_SCOREBOARD_GUARD = "_require_inventoried_module"
_GUARD_LINE = "    require_import_allowed(name, None, fail_closed=True, purpose='x')\n"
_Function = ast.FunctionDef | ast.AsyncFunctionDef
# The module name is derived from an already resolved agent class, not caller supplied (T-IGX-043-H 4.E).
_EXEMPT: frozenset[tuple[str, str]] = frozenset(
    {("intergrax/applications/_shared/agent_resolution.py", "resolve_agent_contract_from_binding")},
)


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _import_calls(tree: ast.AST) -> Iterator[tuple[_Function | None, ast.Call]]:
    """Yield (enclosing function, call) for every data-driven import call."""

    def visit(node: ast.AST, owner: _Function | None) -> Iterator[tuple[_Function | None, ast.Call]]:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            owner = node
        if isinstance(node, ast.Call) and _call_name(node) in {"import_module", "__import__"}:
            if node.args and not isinstance(node.args[0], ast.Constant):
                yield owner, node
        for child in ast.iter_child_nodes(node):
            yield from visit(child, owner)

    yield from visit(tree, None)


def _is_guarded(function: ast.AST, call: ast.Call, relative: str) -> bool:
    imported = ast.dump(call.args[0])
    for node in ast.walk(function):
        if relative == _SCOREBOARD and isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _call_name(node.value) == _SCOREBOARD_GUARD and node.lineno < call.lineno:
                if any(
                    isinstance(t, ast.Name) and ast.dump(ast.Name(t.id, ast.Load())) == imported for t in node.targets
                ):
                    return True
        if isinstance(node, ast.Call) and _call_name(node) == _ALLOWLIST_GUARD and node.lineno < call.lineno:
            if node.args and ast.dump(node.args[0]) == imported:
                return True
    return False


def _unguarded(repo_root: Path) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for root in _SCAN_ROOTS:
        for path in python_files(repo_root / root):
            relative = path.relative_to(repo_root).as_posix()
            if "tests" in path.relative_to(repo_root).parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=relative)
            for function, call in _import_calls(tree):
                if function is None or not _is_guarded(function, call, relative):
                    found.add((relative, "<module>" if function is None else function.name))
    return found


def test_every_data_driven_import_is_guarded() -> None:
    assert sorted(_unguarded(_REPO_ROOT) - _EXEMPT) == []


def test_exemptions_are_not_stale() -> None:
    assert sorted(_EXEMPT - _unguarded(_REPO_ROOT)) == []


@pytest.mark.parametrize(
    "body",
    [
        "    return importlib.import_module(name)\n",
        "    module = importlib.import_module(name)\n" + _GUARD_LINE,
        _GUARD_LINE.replace("(name,", "(other,") + "    return importlib.import_module(name)\n",
        "    return __import__(name)\n",
    ],
    ids=["no-guard", "guard-after-import", "guard-on-other-name", "dunder-import"],
)
def test_seeded_unguarded_loader_is_reported(tmp_path: Path, body: str) -> None:
    relative = "intergrax/applications/_shared/zz_loader.py"
    (tmp_path / relative).parent.mkdir(parents=True)
    (tmp_path / relative).write_text(f"import importlib\n\n\ndef load(name, other):\n{body}", encoding="utf-8")

    assert _unguarded(tmp_path) == {(relative, "load")}


def test_seeded_guard_in_a_same_named_function_does_not_count(tmp_path: Path) -> None:
    relative = "intergrax/applications/_shared/zz_loader.py"
    (tmp_path / relative).parent.mkdir(parents=True)
    (tmp_path / relative).write_text(
        "import importlib\n\n\nclass A:\n    def load(self, name):\n        return importlib.import_module(name)\n\n\n"
        f"def load(name):\n{_GUARD_LINE}",
        encoding="utf-8",
    )

    assert _unguarded(tmp_path) == {(relative, "load")}


def test_seeded_guarded_loader_is_accepted(tmp_path: Path) -> None:
    relative = "intergrax/applications/_shared/zz_loader.py"
    (tmp_path / relative).parent.mkdir(parents=True)
    (tmp_path / relative).write_text(
        "from importlib import import_module\n\n\ndef load(name):\n"
        "    require_import_allowed(name, None, fail_closed=True, purpose='x')\n    return import_module(name)\n",
        encoding="utf-8",
    )

    assert _unguarded(tmp_path) == set()
