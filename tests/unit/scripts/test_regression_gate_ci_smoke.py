# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "scripts" / "ci"))

from run_regression_gate_ci import fast_steps, smoke_steps, split_command_chain  # noqa: E402


def test_split_command_chain_splits_on_and() -> None:
    segments = split_command_chain(["uv", "run", "&&", "uv", "lock"])
    assert segments == [["uv", "run"], ["uv", "lock"]]


def test_smoke_steps_without_sync_has_five_steps() -> None:
    steps = smoke_steps(include_uv_sync=False)
    assert len(steps) == 5
    names = [step.name for step in steps]
    assert names[-2] == "Tier boundary: agents reflection (smoke)"
    assert names[-1] == "Tier boundary: agents tier-3 imports"


def test_smoke_steps_with_sync_has_six_steps() -> None:
    assert len(smoke_steps(include_uv_sync=True)) == 6


def test_smoke_steps_skip_sync_use_direct_python_not_nested_uv() -> None:
    steps = smoke_steps(include_uv_sync=False)
    for step in steps:
        if step.name == "Workspace lock consistency":
            assert step.command == ["uv", "lock", "--check"]
            continue
        assert step.command[0] == sys.executable
        assert step.command[1] == "-u"
        assert "uv" not in step.command


def test_smoke_steps_with_sync_use_uv_run_for_python_scripts() -> None:
    steps = smoke_steps(include_uv_sync=True)
    pytest_step = next(s for s in steps if s.name == "CI smoke unit tests")
    assert pytest_step.command[:3] == ["uv", "run", "--frozen"]
    assert pytest_step.command[3] == "python"


def test_fast_push_steps_have_no_pytest() -> None:
    steps = fast_steps(direct=True)
    assert len(steps) == 5
    names = " ".join(step.name for step in steps)
    assert "smoke unit tests" not in names.lower()


def _gate_command() -> list[str]:
    from run_regression_gate_ci import _gate_tests_job

    (step,) = (s for s in _gate_tests_job().steps if s.name == "Full unit regression gate")
    return list(step.command)


def test_full_gate_uses_xdist_only_in_ci(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.delenv("CI", raising=False)
    local = _gate_command()
    assert "-n" not in local and "gate and not no_ci" in local  # the test budget forbids xdist for local runs
    monkeypatch.setenv("CI", "true")
    assert _gate_command()[_gate_command().index("-n") + 1] == "auto"
