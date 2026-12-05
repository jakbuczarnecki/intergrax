# © Artur Czarnecki. All rights reserved.

"""RW-EXE-02 (NT-EXE-02-1): production agent modules construct no ``RuntimeContext`` (T-IGX-043-A).

The scan covers every production module under ``agents/``; the sanctioned host composes the
runtime context. The detector is the one owned by the RW-BND-05 gate and is not redefined here.
The DP-14 import-boundary assertions stay in ``tests/unit/agents/test_wa_agent_import_rule.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.architecture.test_rw_bnd05_runtime_context_construction import (
    scan_runtime_context_construction,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_AGENTS = _REPO / "agents"


def _production_agent_files() -> list[Path]:
    files = [
        path
        for path in sorted(_AGENTS.rglob("*.py"))
        if "tests" not in path.relative_to(_REPO).parts
        and not path.name.startswith("test_")
        and path.name != "conftest.py"
    ]
    assert files, "no production agent module found; the scan would pass vacuously"
    return files


def test_rw_exe02_agents_construct_no_runtime_context() -> None:
    violations: list[str] = []
    for path in _production_agent_files():
        rel = path.relative_to(_REPO).as_posix()
        source = path.read_text(encoding="utf-8-sig")
        violations.extend(
            f"{rel}:{violation.line}: {violation.kind}" for violation in scan_runtime_context_construction(rel, source)
        )
    assert violations == [], "\n".join(violations)
