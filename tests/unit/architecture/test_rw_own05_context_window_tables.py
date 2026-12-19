# © Artur Czarnecki. All rights reserved.

"""RW-plan architecture guard NT-OWN-05-1 (PDC-D3-R023): one context-window table mechanism.

One resolver (``resolve_context_window_tokens`` in ``intergrax/llm_adapters/registry/context_window.py``)
owns resolution; provider-local ``*CONTEXT_WINDOWS`` dict tables may exist only as fallbacks inside
``intergrax/llm_adapters/providers/``. A second resolver or a table elsewhere fails. Pure guard: it
tightens or loosens no existing gate.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RESOLVER = "resolve_context_window_tokens"
_RESOLVER_MODULE = "intergrax/llm_adapters/registry/context_window.py"
_TABLE_HOME = "intergrax/llm_adapters/providers/"
_TABLE_NAME = re.compile(r"^_?[A-Z_]*CONTEXT_WINDOWS$")


def _scan(*extra_roots: Path) -> tuple[list[str], list[str]]:
    """Return (resolver definitions, ``module:table`` non-empty dict tables)."""
    roots = [(_REPO_ROOT / name, _REPO_ROOT) for name in ("intergrax", "agents", "applications")]
    roots += [(extra, extra) for extra in extra_roots]
    resolvers: list[str] = []
    tables: list[str] = []
    for root, base in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            relative = path.relative_to(base).as_posix()
            if "/tests/" in relative or "/docker/runtime-context/" in relative:
                continue
            text = path.read_text(encoding="utf-8")
            if "CONTEXT_WINDOWS" not in text and _RESOLVER not in text:
                continue
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.FunctionDef) and node.name == _RESOLVER:
                    resolvers.append(relative)
                target = None
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    target = node.targets[0]
                elif isinstance(node, ast.AnnAssign):
                    target = node.target
                if (
                    isinstance(target, ast.Name)
                    and _TABLE_NAME.match(target.id)
                    and isinstance(node.value, ast.Dict)  # type: ignore[union-attr]
                    and node.value.keys  # type: ignore[union-attr]
                ):
                    tables.append(f"{relative}:{target.id}")
    return resolvers, tables


def test_nt_own_05_1_one_context_window_resolver_and_tables_only_as_provider_fallbacks() -> None:
    resolvers, tables = _scan()
    assert resolvers == [_RESOLVER_MODULE]
    assert tables, "provider fallback tables are expected to be discoverable"
    assert [t for t in tables if not t.startswith(_TABLE_HOME)] == []


def test_seeded_second_resolver_is_detected(tmp_path: Path) -> None:
    rogue = tmp_path / "intergrax" / "runtime" / "windows.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text("def resolve_context_window_tokens(p, m):\n    return 1\n", encoding="utf-8")
    resolvers, _ = _scan(tmp_path)
    assert "intergrax/runtime/windows.py" in resolvers
    assert resolvers != [_RESOLVER_MODULE]


def test_seeded_table_outside_providers_is_detected(tmp_path: Path) -> None:
    rogue = tmp_path / "intergrax" / "context" / "windows.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text("_MODEL_CONTEXT_WINDOWS: dict[str, int] = {'m': 1}\n", encoding="utf-8")
    _, tables = _scan(tmp_path)
    outside = [t for t in tables if not t.startswith(_TABLE_HOME)]
    assert outside == ["intergrax/context/windows.py:_MODEL_CONTEXT_WINDOWS"]
