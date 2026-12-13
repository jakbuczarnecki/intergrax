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


_SMOKE_STEP_NAMES = [
    "Environment conformance (CI profile)",
    "CI smoke unit tests",
    "Tier boundary: agents reflection (smoke)",
    "Tier boundary: agents tier-3 imports",
]


def test_smoke_steps_without_sync_are_the_named_four() -> None:
    # The lock check step was dropped in f85de935a; conformance (LOCK_CONSISTENCY) and `uv sync --frozen` cover it.
    assert [step.name for step in smoke_steps(include_uv_sync=False)] == _SMOKE_STEP_NAMES


def test_smoke_steps_with_sync_prepend_the_install_step() -> None:
    names = [step.name for step in smoke_steps(include_uv_sync=True)]
    assert names[1:] == _SMOKE_STEP_NAMES
    assert names[0] == "Install dependencies (CI minimal)"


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
