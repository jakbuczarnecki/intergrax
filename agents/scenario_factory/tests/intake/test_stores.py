# © Artur Czarnecki. All rights reserved.

"""SFP-S7-02: a factory module that writes somewhere is in the store inventory of deletion."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from agents.scenario_factory.intake.stores import DATA_STORES

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_WRITE_CALLS = frozenset(
    {
        "append_envelope",
        "create_artifact_with_initial_version",
        "publish",
        "publish_version",
        "put",
        "put_if_absent",
        "save",
        "write_bytes",
        "write_text",
    }
)
_DATABASES = ("sqlite3", "psycopg", "sqlalchemy", "shelve")


def _writes(source: str) -> bool:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            called = node.func
            name = called.attr if isinstance(called, ast.Attribute) else _plain_name(called)
            if name in _WRITE_CALLS:
                return True
            # A record store takes a scope and a record; a list takes one item.
            if name == "append" and len(node.args) + len(node.keywords) > 1:
                return True
            if name == "open" and any(_writing_mode(item) for item in [*node.args[:2], *_modes(node)]):
                return True
        if isinstance(node, ast.Import) and any(alias.name.split(".")[0] in _DATABASES for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in _DATABASES:
            return True
    return False


def _plain_name(called: ast.expr) -> str:
    return called.id if isinstance(called, ast.Name) else ""


def _modes(call: ast.Call) -> list[ast.expr]:
    return [word.value for word in call.keywords if word.arg == "mode"]


def _writing_mode(item: ast.expr) -> bool:
    return isinstance(item, ast.Constant) and item.value in ("w", "a", "x", "wb", "ab", "xb", "w+", "w+b")


def _undeclared(modules: dict[str, str]) -> list[str]:
    declared = {writer for store in DATA_STORES for writer in store.writers}
    return sorted(name for name, source in modules.items() if name not in declared and _writes(source))


def _factory_modules() -> dict[str, str]:
    return {
        path.relative_to(_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in _ROOT.rglob("*.py")
        if path.relative_to(_ROOT).parts[0] != "tests"
    }


def test_every_writing_module_is_in_the_inventory() -> None:
    assert _undeclared(_factory_modules()) == []


@pytest.mark.parametrize(
    "source",
    [
        "def keep(content_store, request):\n    content_store.put(request)\n",
        "def keep(path, body):\n    path.write_bytes(body)\n",
        "def keep(records, scope, record):\n    records.append(scope, record)\n",
        "def keep(name):\n    open(name, 'wb')\n",
        "import sqlite3\n",
    ],
)
def test_a_newly_added_store_is_found(source: str) -> None:
    assert _undeclared({**_factory_modules(), "new_part/cache.py": source}) == ["new_part/cache.py"]


def test_the_inventory_names_real_modules_and_unique_stores() -> None:
    modules = _factory_modules()

    assert [writer for store in DATA_STORES for writer in store.writers if writer not in modules] == []
    assert len({store.store_id for store in DATA_STORES}) == len(DATA_STORES)
    assert all(store.owner and store.detail for store in DATA_STORES)
