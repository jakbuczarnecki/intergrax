# © Artur Czarnecki. All rights reserved.

"""PT-T01 tracked negative probes: run ACTIVE matrix nodes (NT-01..NT-16)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
from tests.unit.campaign_b._pt_t01_matrix import ACTIVE_TRACKED_PYTEST_ARGS

_REPO_ROOT = Path(__file__).resolve().parents[3]

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_COUNT = re.compile(r"(\d+) (passed|skipped|deselected|failed|error|errors|xfailed|xpassed)")


def tracked_run_problem(returncode: int, output: str) -> str:
    """Return why a tracked run does not count as a PASS ('' when it does).

    Exit code 0 is not enough: an all-skipped run (for example a missing optional
    extra behind ``importorskip``) or a run that collected nothing exits 0 as well.
    """
    if returncode != 0:
        return f"pytest exited {returncode}"
    counts: dict[str, int] = {}
    for number, word in _COUNT.findall(output.splitlines()[-1] if output.strip() else ""):
        counts[word] = counts.get(word, 0) + int(number)
    if counts.get("skipped", 0):
        return (
            f"{counts['skipped']} mapped test(s) were skipped; a skipped node is not a PASS "
            "(install the optional extra the node needs, for example --extra llm-langchain-ollama)"
        )
    if counts.get("deselected", 0):
        return f"{counts['deselected']} mapped test(s) were deselected; a partly deselected node is not a PASS"
    for outcome in ("xfailed", "xpassed"):
        if counts.get(outcome, 0):
            return f"{counts[outcome]} mapped test(s) ended {outcome}; an expected-failure outcome is not a PASS"
    if not counts.get("passed", 0):
        return "no mapped test was collected and passed (summary: " + (output.strip().splitlines() or [""])[-1] + ")"
    return ""


@pytest.mark.parametrize("pytest_node", ACTIVE_TRACKED_PYTEST_ARGS)
def test_pt_t01_tracked_negative_probe_passes(pytest_node: str) -> None:
    rel = pytest_node.split("::", 1)[0]
    assert (_REPO_ROOT / rel).is_file(), rel
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        pytest_node,
        "-q",
        "--tb=short",
        "-o",
        "console_output_style=classic",
    ]
    completed = subprocess.run(
        cmd,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    problem = tracked_run_problem(completed.returncode, completed.stdout)
    assert not problem, (
        f"{pytest_node}: {problem}\nstdout:\n{completed.stdout[-4000:]}\nstderr:\n{completed.stderr[-2000:]}"
    )


def test_all_skipped_run_with_exit_zero_is_rejected() -> None:
    assert "skipped" in tracked_run_problem(0, "1 skipped in 0.10s")
    assert "skipped" in tracked_run_problem(0, "8 passed, 1 skipped in 0.50s")


def test_run_that_collected_nothing_is_rejected() -> None:
    assert tracked_run_problem(0, "no tests ran in 0.01s")
    assert tracked_run_problem(0, "1 deselected in 0.01s")
    assert tracked_run_problem(0, "")


def test_partial_deselection_is_rejected() -> None:
    problem = tracked_run_problem(0, "3 passed, 1 deselected in 0.40s")
    assert "deselected" in problem


def test_xfailed_run_is_rejected() -> None:
    assert "xfailed" in tracked_run_problem(0, "2 passed, 1 xfailed in 0.40s")
    assert "xfailed" in tracked_run_problem(0, "1 xfailed in 0.10s")


def test_xpassed_run_is_rejected() -> None:
    assert "xpassed" in tracked_run_problem(0, "2 passed, 1 xpassed in 0.40s")


def test_failing_run_is_rejected_and_clean_pass_is_accepted() -> None:
    assert tracked_run_problem(1, "1 failed in 0.1s")
    assert tracked_run_problem(5, "no tests ran in 0.01s")
    assert tracked_run_problem(0, "9 passed in 1.20s") == ""
    assert tracked_run_problem(0, "9 passed, 1 warning in 1.20s") == ""


def test_skipped_mapped_node_fails_the_gate_end_to_end(tmp_path: Path) -> None:
    probe = _REPO_ROOT / ".tmp" / "session" / "afs-w2-09-remap" / "skip_probe_nt.py"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(
        "import pytest\n\npytest.importorskip('module_that_does_not_exist_nt11')\n\n\ndef test_x():\n    pass\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", str(probe), "-q", "-o", "console_output_style=classic", "-p", "no:randomly"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert "1 skipped" in completed.stdout
    # Exit code 0 or 5 depending on the pytest configuration: the gate must reject both.
    assert tracked_run_problem(0, completed.stdout) and tracked_run_problem(completed.returncode, completed.stdout)
    assert "skipped" in tracked_run_problem(0, completed.stdout)
