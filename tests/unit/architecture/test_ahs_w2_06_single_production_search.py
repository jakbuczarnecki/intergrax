# © Artur Czarnecki. All rights reserved.

"""AHS-W2-06: ``W2DesignSearchController`` is the only production search path.

The W1 controller is constructed only by its LAB composition; tests may construct it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]
_SCANNED = ("intergrax", "agents", "applications", "scripts")
_LAB = "intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py"
_W1_ENTRY_POINTS = ("AgentDesignSearchController", "compose_lab_search_controller")


def _constructions(source: str, path: str) -> list[str]:
    """W1 entry points called, subclassed or imported under another name by ``source``."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source, filename=path)):
        if isinstance(node, ast.Call):
            references: list[ast.expr] = [node.func]
        elif isinstance(node, ast.ClassDef):
            references = list(node.bases)
        else:
            references = []
        for reference in references:
            if isinstance(reference, ast.Name) and reference.id in _W1_ENTRY_POINTS:
                found.append(reference.id)
            elif isinstance(reference, ast.Attribute) and reference.attr in _W1_ENTRY_POINTS:
                found.append(reference.attr)
        if isinstance(node, ast.ImportFrom):
            found.extend(a.name for a in node.names if a.name in _W1_ENTRY_POINTS and a.asname not in (None, a.name))
    return found


def test_only_the_lab_composition_constructs_the_w1_controller() -> None:
    offenders: dict[str, list[str]] = {}
    for top in _SCANNED:
        for file in sorted((_ROOT / top).rglob("*.py")):
            path = file.relative_to(_ROOT).as_posix()
            if path == _LAB:
                continue
            source = file.read_text(encoding="utf-8-sig")
            if not any(name in source for name in _W1_ENTRY_POINTS):
                continue
            found = _constructions(source, path)
            if found:
                offenders[path] = found
    assert offenders == {}
    assert "AgentDesignSearchController" in _constructions((_ROOT / _LAB).read_text(encoding="utf-8-sig"), _LAB)


@pytest.mark.parametrize(
    "source",
    [
        "AgentDesignSearchController(archive=a)",
        "module.AgentDesignSearchController()",
        "class X(AgentDesignSearchController): pass",
        "from m import AgentDesignSearchController as Other",
        "compose_lab_search_controller()",
    ],
)
def test_the_scan_sees_every_way_to_construct_it(source: str) -> None:
    assert _constructions(source, "x.py")
