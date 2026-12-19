# © Artur Czarnecki. All rights reserved.

"""RW-plan architecture guard NT-OWN-05-1 (PDC-D6-R013): no unused tool-input guard.

``assert_tool_input_safe`` is defined once (``intergrax/runtime/security/tool_injection_guard.py``) and
must have at least one product call site outside its defining module; the canonical call site is
``ToolInjectionDefenseMiddleware``. A guard that is defined but never called, or a second definition,
fails. Pure guard: it tightens or loosens no existing gate.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GUARD = "assert_tool_input_safe"
_DEFINITION = "intergrax/runtime/security/tool_injection_guard.py"
_CALL_SITE = "intergrax/applications/_shared/application_security_wiring.py"
_MIDDLEWARE = "ToolInjectionDefenseMiddleware"


def _scan(*extra_roots: Path) -> tuple[list[str], list[str]]:
    """Return (modules defining the guard, modules calling it outside their own definition)."""
    roots = [(_REPO_ROOT / name, _REPO_ROOT) for name in ("intergrax", "agents", "applications")]
    roots += [(extra, extra) for extra in extra_roots]
    defined: list[str] = []
    called: list[str] = []
    for root, base in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            relative = path.relative_to(base).as_posix()
            if "/tests/" in relative or "/docker/runtime-context/" in relative:
                continue
            text = path.read_text(encoding="utf-8")
            if _GUARD not in text:
                continue
            tree = ast.parse(text)
            is_definition = any(isinstance(n, ast.FunctionDef) and n.name == _GUARD for n in ast.walk(tree))
            if is_definition:
                defined.append(relative)
            calls = any(
                isinstance(n, ast.Call)
                and (
                    (isinstance(n.func, ast.Name) and n.func.id == _GUARD)
                    or (isinstance(n.func, ast.Attribute) and n.func.attr == _GUARD)
                )
                for n in ast.walk(tree)
            )
            if calls and not is_definition:
                called.append(relative)
    return defined, called


def test_nt_own_05_1_tool_input_guard_single_and_used() -> None:
    defined, called = _scan()
    assert defined == [_DEFINITION]
    assert called, "tool-input guard is defined but never called"
    assert _CALL_SITE in called


def test_guard_is_called_inside_the_canonical_middleware() -> None:
    tree = ast.parse((_REPO_ROOT / _CALL_SITE).read_text(encoding="utf-8"))
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == _MIDDLEWARE)
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == _GUARD for n in ast.walk(cls))


def test_seeded_second_guard_definition_is_detected(tmp_path: Path) -> None:
    rogue = tmp_path / "agents" / "rogue" / "guard.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text("def assert_tool_input_safe(value):\n    return None\n", encoding="utf-8")
    defined, _ = _scan(tmp_path)
    assert "agents/rogue/guard.py" in defined
    assert defined != [_DEFINITION]


def test_unused_guard_is_detected(tmp_path: Path) -> None:
    only = tmp_path / "intergrax" / "runtime" / "security" / "tool_injection_guard.py"
    only.parent.mkdir(parents=True)
    only.write_text("def assert_tool_input_safe(value):\n    return None\n", encoding="utf-8")
    _, called = _scan(tmp_path)
    assert "intergrax/runtime/security/tool_injection_guard.py" not in called
