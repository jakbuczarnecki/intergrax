# © Artur Czarnecki. All rights reserved.

"""AHS-W4-04 (H2): experience feedback, effect and objective sources have no activation path."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = _ROOT / "intergrax" / "runtime" / "adaptive" / "agent_design_search"
_MODULES = (
    "experience_usage",
    "experience_feedback",
    "experience_effect",
    "sqlite_experience_usage_journal",
    "pattern_objective_source",
)
_FORBIDDEN = ("promotion", "profile", "canary", "rollback", "deployment")


def _imported(path: Path) -> list[str]:
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.extend(f"{node.module}.{alias.name}" for alias in node.names)
    return names


@pytest.mark.parametrize("module", _MODULES)
def test_no_promotion_or_profile_mutation_import(module: str) -> None:
    offending = [n for n in _imported(_PACKAGE / f"{module}.py") if any(w in n.lower() for w in _FORBIDDEN)]
    assert offending == []
