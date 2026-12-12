# © Artur Czarnecki. All rights reserved.

"""Exit-code tests for ``check_agent_typed_state`` (ACP-DX-6c)."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.maintenance import check_agent_typed_state

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _seed_agent(monkeypatch: pytest.MonkeyPatch, repo_root: Path, source: str) -> None:
    """Write one agent module and point the script's repo root at ``repo_root``."""
    agent = repo_root / "agents" / "sample.py"
    agent.parent.mkdir(parents=True)
    agent.write_text(source, encoding="utf-8")
    fake_script = repo_root / "scripts" / "maintenance" / "check_agent_typed_state.py"
    monkeypatch.setattr(check_agent_typed_state, "__file__", str(fake_script))


def test_raw_state_subscript_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _seed_agent(monkeypatch, tmp_path, 'value = state["x"]\n')

    assert check_agent_typed_state.main() == 1
    assert "agents/sample.py:1: forbidden state[" in capsys.readouterr().out


def test_clean_tree_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_agent(monkeypatch, tmp_path, "value = typed_state.x\n")

    assert check_agent_typed_state.main() == 0
