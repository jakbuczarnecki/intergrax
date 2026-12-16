# © Artur Czarnecki. All rights reserved.

"""Regression tests for the test environment preflight (``testing_support.pytest_environment_preflight``).

Source case: ``--basetemp=.tmp/session/r1/<dir>`` with a missing parent ``.tmp/session/r1`` made every ``tmp_path``
test error. The end-to-end tests start a child pytest on a scratch test file inside the repository, so the root
``conftest.py`` (the shared admission point) runs exactly as for any executor.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from testing_support import pytest_admission as adm
from testing_support import pytest_environment_preflight as pre

_REPO_ROOT = Path(__file__).resolve().parents[3]

_CHILD_TESTS = """
def test_a(tmp_path):
    (tmp_path / "a").write_text("a")

def test_b(tmp_path):
    (tmp_path / "b").write_text("b")

def test_c(tmp_path):
    (tmp_path / "c").write_text("c")
"""


@pytest.fixture
def scratch() -> Iterator[Path]:
    """A scratch directory inside the repository (the worktree scope), removed afterwards."""
    root = _REPO_ROOT / "build" / "pytest" / f"preflight-{uuid.uuid4().hex[:12]}"
    root.mkdir(parents=True)
    (root / "test_preflight_child.py").write_text(_CHILD_TESTS, encoding="utf-8")
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _run_child(scratch: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in {"CI", "IGX_PYTEST_ADMISSION_SLOT"}}
    env["IGX_PYTEST_ADMISSION"] = "off"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(scratch / "test_preflight_child.py"), *extra],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


# --- end to end: the source case --------------------------------------------------------------------------------


def test_without_preflight_missing_parent_cascades_into_errors(scratch: Path) -> None:
    """Baseline: pytest alone (``--noconftest`` skips the preflight) errors on every ``tmp_path`` test."""
    basetemp = scratch / ".tmp" / "session" / "r1" / "bt"
    proc = _run_child(scratch, f"--basetemp={basetemp}", "--noconftest")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "3 errors" in proc.stdout, proc.stdout


def test_missing_parent_session_r1_is_created_before_first_test(scratch: Path) -> None:
    basetemp = scratch / ".tmp" / "session" / "r1" / "bt"
    assert not basetemp.parent.exists()
    proc = _run_child(scratch, f"--basetemp={basetemp}")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "3 passed" in proc.stdout
    assert basetemp.is_dir()
    assert not pre._owner_path(basetemp).exists()  # claim released at unconfigure


def test_unrepairable_environment_stops_with_one_error_before_any_test(scratch: Path) -> None:
    blocker = scratch / ".tmp" / "session"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("not a directory", encoding="utf-8")  # parent ``.tmp/session`` cannot be a directory
    proc = _run_child(scratch, f"--basetemp={blocker / 'r1' / 'bt'}")
    assert proc.returncode == 4, proc.stdout + proc.stderr
    assert proc.stderr.count(pre.ERROR_PREFIX) == 1, proc.stderr
    assert "passed" not in proc.stdout and "error" not in proc.stdout.lower(), proc.stdout


# --- end to end: parallel executors -----------------------------------------------------------------------------


def test_parallel_executors_with_missing_shared_parent_all_pass(scratch: Path) -> None:
    shared = scratch / ".tmp" / "session" / "r1"
    with ThreadPoolExecutor(max_workers=3) as pool:
        procs = list(pool.map(lambda i: _run_child(scratch, f"--basetemp={shared / f'exec-{i}'}"), range(3)))
    for proc in procs:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "3 passed" in proc.stdout
    assert sorted(p.name for p in shared.iterdir()) == ["exec-0", "exec-1", "exec-2"]


def test_second_live_executor_on_same_basetemp_is_refused(scratch: Path) -> None:
    basetemp = scratch / ".tmp" / "session" / "r1" / "bt"
    basetemp.mkdir(parents=True)
    (basetemp / "first-run-evidence.txt").write_text("keep", encoding="utf-8")
    pid = os.getpid()  # a live owner: this test process
    pre._owner_path(basetemp).write_text(
        json.dumps({"pid": pid, "create_time": adm.process_create_time(pid), "token": "other"}), encoding="utf-8"
    )
    proc = _run_child(scratch, f"--basetemp={basetemp}")
    assert proc.returncode == 4, proc.stdout + proc.stderr
    assert proc.stderr.count(pre.ERROR_PREFIX) == 1 and "is in use by a running pytest" in proc.stderr
    assert (basetemp / "first-run-evidence.txt").is_file()  # the first executor's directory was not deleted


# --- unit -------------------------------------------------------------------------------------------------------


def _layout(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    temp_root = tmp_path / "tmproot"
    repo.mkdir()
    temp_root.mkdir()
    (repo / "pyproject.toml").write_text("", encoding="utf-8")
    return repo, temp_root


def test_missing_parent_inside_worktree_is_created(tmp_path: Path) -> None:
    repo, temp_root = _layout(tmp_path)
    problems, basetemp = pre.collect_environment_problems(
        repo_root=repo, invocation_dir=repo, explicit_basetemp=".tmp/session/r1/bt", temp_root=temp_root
    )
    assert problems == []
    assert basetemp == repo / ".tmp" / "session" / "r1" / "bt"
    assert (repo / ".tmp" / "session" / "r1").is_dir()


def test_missing_parent_outside_scope_is_not_created(tmp_path: Path) -> None:
    repo, temp_root = _layout(tmp_path)
    outside = tmp_path / "elsewhere" / "r1" / "bt"
    problems, basetemp = pre.collect_environment_problems(
        repo_root=repo, invocation_dir=repo, explicit_basetemp=str(outside), temp_root=temp_root
    )
    assert basetemp is None and len(problems) == 1 and "not created automatically" in problems[0]
    assert not outside.parent.exists()


@pytest.mark.parametrize("value", [".", ".."])
def test_basetemp_on_repository_or_ancestor_is_refused(tmp_path: Path, value: str) -> None:
    repo, temp_root = _layout(tmp_path)
    problems, basetemp = pre.collect_environment_problems(
        repo_root=repo, invocation_dir=repo, explicit_basetemp=value, temp_root=temp_root
    )
    assert basetemp is None and len(problems) == 1 and "pytest deletes an existing basetemp" in problems[0]


def test_wrong_interpreter_and_missing_temp_root_are_reported_together(tmp_path: Path) -> None:
    repo, _ = _layout(tmp_path)
    problems, _ = pre.collect_environment_problems(
        repo_root=repo,
        invocation_dir=repo,
        explicit_basetemp=None,
        temp_root=tmp_path / "no-such-temp",
        python_version=(3, 11),
    )
    assert len(problems) == 2
    assert "Python 3.11" in problems[0] and "temp root" in problems[1]


def test_stale_claim_is_reclaimed_and_release_removes_only_own_claim(tmp_path: Path) -> None:
    basetemp = tmp_path / "bt"
    # Dead owner, deterministically: this pid with a creation time that does not match (pid reuse = stale).
    stale = {"pid": os.getpid(), "create_time": -1, "token": "dead"}
    pre._owner_path(basetemp).write_text(json.dumps(stale), encoding="utf-8")
    release, problem = pre.claim_basetemp(basetemp)
    assert problem is None and release is not None
    second, refused = pre.claim_basetemp(basetemp)
    assert second is None and refused is not None and "in use" in refused
    release()
    assert not pre._owner_path(basetemp).exists()
    assert list(tmp_path.glob("*.stale")) == []


def test_claim_being_written_counts_as_live(tmp_path: Path) -> None:
    basetemp = tmp_path / "bt"
    pre._owner_path(basetemp).write_text("", encoding="utf-8")  # created by O_EXCL, record not yet written
    release, problem = pre.claim_basetemp(basetemp)
    assert release is None and problem is not None and "in use" in problem
    assert pre._owner_path(basetemp).exists()
