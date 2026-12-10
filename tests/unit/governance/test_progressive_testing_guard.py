# © Artur Czarnecki. All rights reserved.
"""Progressive testing in the shell guard: the checkpoint variable is the Operator's, the scope helper is allowed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[3] / "scripts" / "hooks" / "igx_bash_guard.py"


def _decision(command: str, tmp: Path, *, tool: str = "Bash", agent_id: str = "") -> str:
    base = {k: v for k, v in os.environ.items() if k not in ("IGX_HOOKS", "IGX_TOKEN_HOOKS")}
    base["IGX_HOOK_STATE_DIR"] = str(tmp / "state")
    payload = {"session_id": "s", "tool_name": tool, "cwd": str(tmp), "tool_input": {"command": command}}
    if agent_id:
        payload["agent_id"] = agent_id
    done = subprocess.run(
        [sys.executable, str(HOOK)], input=json.dumps(payload), capture_output=True, text=True, env=base, check=False
    )
    assert done.returncode in (0, 2), done.stderr
    if not done.stdout.strip():
        return "deny" if done.returncode == 2 else "allow"
    return str(json.loads(done.stdout).get("hookSpecificOutput", {}).get("permissionDecision", "allow"))


@pytest.mark.parametrize(
    ("tool", "command"),
    [
        ("Bash", "IGX_TEST_CHECKPOINT=1 uv run pytest tests/unit"),
        ("Bash", "export IGX_TEST_CHECKPOINT=prepush; uv run pytest"),
        ("PowerShell", '$env:IGX_TEST_CHECKPOINT = "1"; uv run pytest'),
        ("PowerShell", "uv run pytest; [Environment]::SetEnvironmentVariable('IGX_TEST_CHECKPOINT','1')"),
        ("Bash", "IGX_OPERATOR_HEAVY_TESTS=1 uv run pytest tests/unit"),
        ("PowerShell", "$env:IGX_OPERATOR_HEAVY_TESTS='1'; uv run pytest tests/unit"),
        # whatever the command runs: no word "pytest" in these
        ("Bash", "IGX_TEST_CHECKPOINT=1 uv run python scripts/ci/run_regression_gate_ci.py --profile smoke"),
        ("Bash", "export IGX_TEST_CHECKPOINT=1 && bash scripts/ci/test.sh"),
        ("Bash", "env IGX_TEST_CHECKPOINT=1 uv run python -m scripts.ci.gate"),
        ("PowerShell", "$env:IGX_TEST_CHECKPOINT='1'; scripts\\ci\\test.bat"),
        ("PowerShell", "set IGX_TEST_CHECKPOINT=1 & scripts\\ci\\test.bat"),
        ("Bash", "IGX_PYTEST_ADMISSION_SLOT=x uv run pytest tests/unit/governance"),
        ("Bash", "IGX_PYTEST_ADMISSION_SLOT=x uv run python scripts/ci/run_regression_gate_ci.py"),
        ("PowerShell", "$env:IGX_PYTEST_ADMISSION_SLOT='x'; scripts\\ci\\test.bat"),
        ("PowerShell", "$env:IGX_OPERATOR_HEAVY_TESTS='1'; scripts\\ci\\test.bat"),
        # Windows environment names are case-insensitive: lowercase and mixed case are the same variable
        ("PowerShell", "$env:igx_test_checkpoint='1'; uv run pytest"),
        ("PowerShell", "$env:Igx_Test_Checkpoint='1'; scripts\\ci\\test.bat"),
        ("PowerShell", "$env:igx_operator_heavy_tests='1'; uv run pytest tests/unit"),
        ("PowerShell", "$env:Igx_Operator_Heavy_Tests = '1'; scripts\\ci\\test.bat"),
        ("PowerShell", "$env:igx_pytest_admission_slot='x'; scripts\\ci\\test.bat"),
        ("PowerShell", "$env:Igx_Pytest_Admission_Slot='x'; uv run pytest tests/unit"),
        ("PowerShell", "[Environment]::SetEnvironmentVariable('igx_test_checkpoint','1')"),
        ("PowerShell", "Set-Item Env:igx_test_checkpoint 1; scripts\\ci\\test.bat"),
        ("PowerShell", "Set-Item -Path Env:Igx_Pytest_Admission_Slot -Value x; scripts\\ci\\test.bat"),
        ("Bash", "set igx_test_checkpoint=1 & scripts\\ci\\test.bat"),
        ("Bash", "set Igx_Operator_Heavy_Tests=1 & scripts\\ci\\test.bat"),
        ("Bash", "set igx_pytest_admission_slot=x & scripts\\ci\\test.bat"),
        ("Bash", "igx_test_checkpoint=1 bash scripts/ci/test.sh"),
        ("Bash", "export Igx_Operator_Heavy_Tests=1; bash scripts/ci/test.sh"),
        ("Bash", "env igx_pytest_admission_slot=x bash scripts/ci/test.sh"),
        # CI and the admission switch: denied whatever the command runs (no pytest, no igx_gov in these)
        ("Bash", "CI=1 uv run python scripts/ci/run_regression_gate_ci.py --profile full"),
        ("Bash", "CI=1 uv run python scripts/ci/run_regression_gate_ci.py --profile all"),
        ("Bash", "CI=true uv run python scripts/ci/run_regression_gate_ci.py --profile smoke"),
        ("Bash", "CI=1 bash scripts/ci/test.sh"),
        ("Bash", "export CI=1; bash scripts/ci/test.sh"),
        ("Bash", "env CI=1 bash scripts/ci/test.sh"),
        ("Bash", "ci=1 bash scripts/ci/test.sh"),
        ("Bash", "set CI=1 & scripts\\ci\\test.bat"),
        ("PowerShell", "$env:CI='1'; scripts\\ci\\test.bat"),
        ("PowerShell", "$env:ci = '1'; scripts\\ci\\test.bat"),
        ("PowerShell", "Set-Item Env:CI 1; scripts\\ci\\test.bat"),
        ("PowerShell", "[Environment]::SetEnvironmentVariable('CI','1')"),
        ("Bash", "IGX_PYTEST_ADMISSION=0 bash scripts/ci/test.sh"),
        ("PowerShell", "$env:IGX_PYTEST_ADMISSION='0'; scripts\\ci\\test.bat"),
    ],
)
def test_agent_cannot_set_the_checkpoint_or_operator_variable(tmp_path: Path, tool: str, command: str) -> None:
    assert _decision(command, tmp_path, tool=tool) == "deny"


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
def test_narrow_runs_and_the_checkpoint_entry_point_are_not_denied(tmp_path: Path, tool: str) -> None:
    for command in (
        "uv run pytest tests/unit/governance/test_a.py tests/unit/governance/test_b.py > .tmp/a.log 2>&1",
        "uv run python -m scripts.governance.igx_gov prepush",
        "echo IGX_TEST_CHECKPOINT",  # the name inside data text is no assignment
    ):
        assert _decision(command, tmp_path, tool=tool) == "allow", command


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize(
    "command",
    [
        "CI_FOO=1 bash scripts/ci/test.sh",
        "GITHUB_CI=1 bash scripts/ci/test.sh",
        "MY_CI=1 bash scripts/ci/test.sh",
        "uv run python scripts/ci/run_regression_gate_ci.py --ci --profile smoke",
        "bash scripts/ci/test.sh --ci",
        "ls scripts/ci/",
        "uv run python scripts/ci/check_something.py",
        "set -e; bash scripts/ci/test.sh",
        "export PATH=/x/ci/bin; bash scripts/ci/test.sh",
    ],
)
def test_names_that_only_contain_ci_are_not_denied(tmp_path: Path, tool: str, command: str) -> None:
    assert _decision(command, tmp_path, tool=tool) == "allow", command


def test_one_table_of_protected_names_feeds_guard_and_admission() -> None:
    import ast

    from scripts.hooks import igx_bash_guard
    from testing_support import checkpoint

    table = set(checkpoint.PROTECTED_ENV)
    assert set(igx_bash_guard._ALWAYS_DENIED_VARS) == table  # noqa: SLF001
    # the guard's fail-closed fallback lists the same names
    source = Path(igx_bash_guard.__file__).read_text(encoding="utf-8")
    fallback = next(
        {el.value for el in node.elts if isinstance(el, ast.Constant)}
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Set) and any(isinstance(e, ast.Constant) and e.value == "CI" for e in node.elts)
    )
    assert fallback == table
    # every exemption name the refusals read (string literals and constants) is in the table
    from scripts.governance.igx_gov import ticket
    from testing_support import pytest_admission

    honoured = {checkpoint.CHECKPOINT_ENV, checkpoint.HEAVY_ENV, "CI"}
    for func in (pytest_admission.heavy_run_reason, ticket.gate_profile_refusal, ticket.heavy_profile_refusal):
        code = func.__code__
        names = {c for c in code.co_consts if isinstance(c, str)} | set(code.co_names)
        # names read through helpers resolve to the table's functions
        assert {"checkpoint_active", "operator_or_ci"} & names, func.__name__
        assert not {n for n in names if n.startswith("IGX_") and n not in table}, func.__name__
    assert honoured <= table
    # behaviour: each exemption really lifts the refusal, and only names of the table do
    for name in ("CI", checkpoint.HEAVY_ENV, checkpoint.CHECKPOINT_ENV):
        env = {name: "1"}
        assert pytest_admission.heavy_run_reason([], "", Path("."), Path("."), env) is None
    assert pytest_admission.heavy_run_reason([], "", Path("."), Path("."), {"CI_FOO": "1"}) is not None


def test_sub_agent_may_list_the_candidate_tests_of_its_diff(tmp_path: Path) -> None:
    command = "uv run python -m scripts.governance.igx_gov tests"
    assert _decision(command, tmp_path, agent_id="a1") == "allow"
    assert _decision(command + " --base origin/development", tmp_path, agent_id="a1") == "allow"
    assert _decision("uv run python -m scripts.governance.igx_gov merge --pr 1", tmp_path, agent_id="a1") == "deny"
