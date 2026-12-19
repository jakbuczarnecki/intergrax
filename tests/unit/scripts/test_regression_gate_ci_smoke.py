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


_BROAD_MARKER = "gate and not no_ci"


def _governance_tier_scripts() -> list[tuple[str, str]]:
    """(script file name, marker env) for each script of the gate-governance-tier job, in order."""
    from run_regression_gate_ci import _gate_governance_tier_job

    found: list[tuple[str, str]] = []
    for step in _gate_governance_tier_job().steps:
        if step.name.startswith("Install"):
            continue
        marker = (step.env or {}).get("INTERGRAX_CI_TEST_MARKER", "")
        for segment in split_command_chain(step.command):
            script = next(part for part in segment if part.endswith(".py"))
            found.append((Path(script).name, marker))
    return found


def test_governance_tier_purity_runs_with_ci_smoke_and_others_keep_broad_marker() -> None:
    scripts = _governance_tier_scripts()
    purity = [marker for name, marker in scripts if name == "check_ci_gate_test_purity.py"]
    assert purity == ["ci_smoke"]
    assert all(marker == _BROAD_MARKER for name, marker in scripts if name != "check_ci_gate_test_purity.py")


def test_governance_tier_split_keeps_every_script_in_order() -> None:
    from run_regression_gate_ci import _gate_governance_tier_job

    names = [name for name, _ in _governance_tier_scripts()]
    assert len(names) == 23
    assert names[10:13] == [
        "check_harness_no_getattr.py",
        "check_ci_gate_test_purity.py",
        "check_application_production_gates.py",
    ]
    assert names[0] == "check_agents_vendor_imports.py"
    assert names[-1] == "check_legacy_tool_plan_booleans.py"
    assert len(set(names)) == 23
    assert [s.name for s in _gate_governance_tier_job().steps][1:] == [
        "Tier boundary and registry audits",
        "CI gate purity audit (ci_smoke scope)",
        "Registry and docs audits",
    ]


def test_workflow_purity_invocation_carries_the_ci_smoke_marker() -> None:
    workflow = (_REPO / ".github" / "workflows" / "unit-tests.yml").read_text(encoding="utf-8")
    lines = [line for line in workflow.splitlines() if "check_ci_gate_test_purity.py" in line]
    assert len(lines) == 1
    assert "INTERGRAX_CI_TEST_MARKER=ci_smoke " in lines[0]
    # the job-level marker for the other scripts is unchanged
    assert f'INTERGRAX_CI_TEST_MARKER: "{_BROAD_MARKER}"' in workflow


_LEFT_SMOKE_MODULES = (
    "tests/unit/contracts/capability_catalog/test_capability_catalog_architecture_gates.py",
    "tests/unit/contracts/test_contracts_import_boundary.py",
    "tests/unit/contracts/test_runtime_event_contract_boundary.py",
    "tests/unit/runtime/architecture/test_diag_foundation_5_destructive_proof.py",
)


def _collect(marker: str) -> tuple[int, str]:
    import subprocess

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", *_LEFT_SMOKE_MODULES, "-m", marker, "--collect-only", "-q"],
        cwd=_REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode, completed.stdout.replace("\\", "/")


def test_modules_left_out_of_smoke_are_not_ci_smoke_but_stay_in_the_full_gate() -> None:
    # Real marker logic of tests/unit/conftest.py (collection hook), not a copy of it.
    code, out = _collect("ci_smoke")
    assert code == 5, out  # nothing selected
    assert not any(module in out for module in _LEFT_SMOKE_MODULES)

    code, out = _collect(_BROAD_MARKER)
    assert code == 0, out
    for module in _LEFT_SMOKE_MODULES:
        assert f"{module}::" in out, module
