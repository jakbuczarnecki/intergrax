# © Artur Czarnecki. All rights reserved.

"""Exit codes of ``check_legacy_tool_plan_booleans`` (PF-MAINT-LEG-02)."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.maintenance import check_legacy_tool_plan_booleans as audit

pytestmark = [pytest.mark.unit, pytest.mark.gate]

# The quoted-key tokens are enforced only in ``planner_*`` files.
_SCANNED_FILE = "agents/planner_sample.py"


def _repo_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    """Point the script's repository root at ``tmp_path`` holding one scanned file."""
    target = tmp_path / _SCANNED_FILE
    target.parent.mkdir(parents=True)
    target.write_text(source, encoding="utf-8")
    fake_script = tmp_path / "scripts" / "maintenance" / "check_legacy_tool_plan_booleans.py"
    monkeypatch.setattr(audit, "__file__", str(fake_script))


def test_seeded_use_rag_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _repo_with(tmp_path, monkeypatch, 'plan = {"use_rag": True}\n')

    assert audit.main() == 1
    assert f"{_SCANNED_FILE}:1:" in capsys.readouterr().out


def test_clean_tree_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _repo_with(tmp_path, monkeypatch, "plan = {}\n")

    assert audit.main() == 0
