# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05-P192: shipped application hosts do not waive durable human decision persistence."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.scaffold.application_names import ScaffoldApplicationNames
from intergrax.scaffold.new_application_product import factory_py

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_APPLICATIONS = Path(__file__).resolve().parents[3] / "applications"
_FLAG = "disable_human_decision_persistence"


def _waiver_lines(source: str, filename: str) -> list[int]:
    """Lines of calls that pass the acknowledgement; a parse error propagates and fails."""
    return [
        keyword.value.lineno
        for node in ast.walk(ast.parse(source, filename=filename))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == _FLAG and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
    ]


def test_detector_reports_a_seeded_waiver() -> None:
    assert _waiver_lines(f"build(\n    {_FLAG}=True,\n)\n", "seeded.py") == [2]


def test_no_application_host_waives_human_decision_persistence() -> None:
    sources = sorted(
        path for path in _APPLICATIONS.glob("*/host/**/*.py") if "tests" not in path.relative_to(_APPLICATIONS).parts
    )
    assert sources

    waivers = [
        f"{path.relative_to(_APPLICATIONS).as_posix()}:{line}"
        for path in sources
        for line in _waiver_lines(path.read_text(encoding="utf-8-sig"), str(path))
    ]

    # No host keeps the acknowledgement; a kept site would be named here with its reason.
    assert waivers == []


def test_scaffolded_host_factory_hands_over_a_durable_store() -> None:
    source = factory_py(ScaffoldApplicationNames.resolve("human_decision_probe"))
    handed_over = [
        ast.unparse(keyword.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "human_decision_store"
    ]

    assert _waiver_lines(source, "generated_factory.py") == []
    assert handed_over == [
        "create_sqlite_human_decision_store(data_dir=checkpoints_db_path.parent "
        "if checkpoints_db_path is not None else None)"
    ]
