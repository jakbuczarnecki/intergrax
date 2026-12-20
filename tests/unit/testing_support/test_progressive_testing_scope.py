# © Artur Czarnecki. All rights reserved.

"""Progressive testing: broad runs are refused for agents, narrow runs and the agreed checkpoint are not.

Covers the pytest-level check every launcher passes (bare pytest, ``python -m pytest``, gate scripts, IDE), the
regression gate profiles started directly, the checkpoint set by ``prepush`` and the candidate-test mapper.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from testing_support import pytest_admission as adm

_REPO_ROOT = Path(__file__).resolve().parents[3]
_AGENT_ENV: dict[str, str] = {}


@pytest.fixture
def layout(tmp_path: Path) -> Path:
    for rel in (
        "tests/unit/governance",
        "tests/unit/runtime/core",
        "tests/integration/providers",
        "intergrax/runtime",
        "agents/local_search/tests",
    ):
        (tmp_path / rel).mkdir(parents=True)
    for rel in ("tests/unit/governance/test_a.py", "tests/unit/runtime/core/test_b.py"):
        (tmp_path / rel).write_text("", encoding="utf-8")
    return tmp_path


def _reason(
    layout: Path, args: list[str], env: dict[str, str] | None = None, *, collect_only: bool = False
) -> str | None:
    return adm.heavy_run_reason(args, "", layout, layout, _AGENT_ENV if env is None else env, collect_only=collect_only)


@pytest.mark.parametrize(
    "args",
    [
        [],  # bare pytest: the whole tree
        ["-q", "-x"],  # options only
        ["-k", "something"],  # a filter is no target
        ["-m", "ci_smoke"],  # marker-only whole-tree selection
        ["."],
        ["tests"],
        ["tests/unit"],
        ["tests/integration"],
        ["tests/unit/runtime", "tests/integration/providers"],  # more than one area in one run
        ["tests/unit/governance", "tests/integration/providers"],
        ["intergrax"],
        ["agents"],
    ],
)
def test_broad_selection_is_refused_for_an_agent(layout: Path, args: list[str]) -> None:
    reason = _reason(layout, args)
    assert reason and ("whole-layer" in reason or "without a test path" in reason or "multi-area" in reason), args


@pytest.mark.parametrize(
    "args",
    [
        ["tests/unit/governance/test_a.py"],
        ["tests/unit/governance/test_a.py::test_x", "tests/unit/runtime/core/test_b.py"],
        ["tests/unit/runtime/core"],  # a leaf directory of one component
        ["tests/unit/governance"],  # one area directory per run
        ["tests/unit/governance/", "tests/unit/governance/test_a.py"],
        ["tests/unit/governance/test_a.py", "tests/unit/runtime/core/test_b.py"],  # files of two areas
        ["intergrax/runtime"],
        ["agents/local_search/tests"],
        ["-q", "-k", "x", "tests/unit/governance/test_a.py", "-x"],
    ],
)
def test_narrow_selection_is_allowed(layout: Path, args: list[str]) -> None:
    assert _reason(layout, args) is None, args


def test_many_named_files_are_allowed_without_a_count_limit(layout: Path) -> None:
    files = []
    for index in range(60):
        path = layout / "tests/unit/governance" / f"test_n{index}.py"
        path.write_text("", encoding="utf-8")
        files.append(f"tests/unit/governance/test_n{index}.py")
    assert _reason(layout, files) is None


def test_operator_mode_ci_checkpoint_nested_and_collect_only_pass(layout: Path) -> None:
    for env in (
        {adm.HEAVY_ENV: "1"},
        {"CI": "true"},
        {adm.CHECKPOINT_ENV: "prepush"},
    ):
        assert _reason(layout, [], env) is None, env
        assert _reason(layout, ["tests/unit"], env) is None, env
    assert _reason(layout, [], {adm.HEAVY_ENV: "0"})  # only 1 is Operator mode
    # the nested-run slot variable is no exemption: an agent could set it
    assert _reason(layout, ["tests/unit"], {adm.SLOT_ENV: "slot-0"})
    assert _reason(layout, [], {adm.SLOT_ENV: "x"})
    # collect-only executes no test: any target
    assert _reason(layout, [], collect_only=True) is None
    assert _reason(layout, ["tests/unit"], collect_only=True) is None
    assert _reason(layout, ["tests"], collect_only=True) is None


def test_a_mistyped_path_is_reported_as_missing(layout: Path) -> None:
    reason = _reason(layout, ["tests/unit/governence/test_x.py"])
    assert reason and "does not exist" in reason and "governence" in reason


def test_checkpoint_variable_name_is_the_same_in_every_module() -> None:
    from scripts.governance.igx_gov import ticket

    assert ticket.CHECKPOINT_ENV == adm.CHECKPOINT_ENV == "IGX_TEST_CHECKPOINT"


def _clean_env() -> dict[str, str]:
    drop = {"CI", adm.HEAVY_ENV, adm.SLOT_ENV, adm.CHECKPOINT_ENV, adm.SWITCH_ENV}
    return {k: v for k, v in os.environ.items() if k not in drop}


def test_real_pytest_hook_refuses_a_bare_run_before_collecting() -> None:
    # A real child process of the repository's own root hook: the refusal comes at configure time (exit 4, usage
    # error), so nothing is collected. The timeout fails the test instead of letting a broken refusal run the suite.
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-k", "no_such_test_zz"],
        cwd=_REPO_ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert done.returncode == 4, done.stdout[-400:] + done.stderr[-400:]
    assert "pytest refused" in done.stderr and "targeted test files" in done.stderr


def test_direct_gate_profiles_are_refused_for_an_agent() -> None:
    from scripts.governance.igx_gov import ticket

    for profile in ("smoke", "enterprise", "full", "all"):
        assert ticket.gate_profile_refusal(profile, {}), profile
    assert ticket.gate_profile_refusal("fast", {}) is None  # runs no tests
    for profile in ("smoke", "enterprise", "full", "all"):
        assert ticket.gate_profile_refusal(profile, {"CI": "true"}) is None
        assert ticket.gate_profile_refusal(profile, {ticket.OPERATOR_HEAVY_ENV: "1"}) is None
    assert ticket.gate_profile_refusal("smoke", {ticket.CHECKPOINT_ENV: "prepush"}) is None  # the checkpoint
    assert ticket.gate_profile_refusal("full", {ticket.CHECKPOINT_ENV: "prepush"})  # never through a checkpoint


def test_regression_runner_stops_before_any_job_for_a_refused_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(_REPO_ROOT / "scripts" / "ci"))
    try:
        import run_regression_gate_ci as runner
    finally:
        sys.path.remove(str(_REPO_ROOT / "scripts" / "ci"))
    for name in ("CI", adm.HEAVY_ENV, adm.CHECKPOINT_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(runner, "_run_job", lambda job: pytest.fail("no job may start"))
    for profile in ("smoke", "enterprise", "full", "all"):
        assert runner.main(["--profile", profile]) == 2, profile
    assert runner.main([]) == 2  # the default profile is all
    monkeypatch.setenv("CI", "true")
    monkeypatch.setattr(runner, "_jobs_for_profile", lambda profile, include_uv_sync=True: [])
    assert runner.main(["--profile", "full"]) == 0  # CI runs every profile


def test_prepush_sets_the_checkpoint_only_for_its_own_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.governance.igx_gov import sdd, ticket

    monkeypatch.setattr(sdd, "verify_publication_alignment", lambda *a, **k: (True, {"enrolled": False}))
    monkeypatch.delenv(ticket.CHECKPOINT_ENV, raising=False)
    seen: list[str | None] = []

    def run(command: list[str], *, cwd: Path, check: bool) -> subprocess.CompletedProcess[str]:
        seen.append(os.environ.get(ticket.CHECKPOINT_ENV))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(ticket.subprocess, "run", run)
    assert ticket.run_ticket(profile="smoke", skip_smoke=True) == 0
    assert seen and set(seen) == {"prepush"}
    assert ticket.CHECKPOINT_ENV not in os.environ  # restored


def test_candidate_tests_map_changed_modules_and_tests() -> None:
    from scripts.governance.igx_gov import tests_scope

    mapped, unmapped = tests_scope.suggest(
        frozenset(
            {
                "testing_support/pytest_admission.py",
                "tests/unit/testing_support/test_pytest_admission.py",
                "docs/project/x.md",
            }
        )
    )
    assert "tests/unit/testing_support/test_pytest_admission.py" in mapped["testing_support/pytest_admission.py"]
    assert mapped["tests/unit/testing_support/test_pytest_admission.py"] == {
        "tests/unit/testing_support/test_pytest_admission.py"
    }
    assert unmapped == ["docs/project/x.md"]  # a document maps to no test: the executor names its own
    assert tests_scope.main(["--bogus"]) == 2


def test_scope_helper_reports_a_failing_git_command_and_rejects_option_bases(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts.governance.igx_gov import tests_scope

    assert tests_scope.main(["--base", "no-such-ref-zz9"]) == 1  # not an empty scope
    assert "failed" in capsys.readouterr().err
    assert tests_scope.main(["--base", "--output=x"]) == 1
    assert "not an option" in capsys.readouterr().err


def test_pyargs_modules_are_classified_like_paths(layout: Path) -> None:
    assert _reason(layout, ["--pyargs", "tests.unit"])  # a dotted package is a whole tier
    assert _reason(layout, ["--pyargs", "tests.unit", "tests/unit/governance/test_a.py"])  # also next to a file
    assert _reason(layout, ["--pyargs", "tests.unit.nonexistent_zz"])  # missing: reported, not a filter word
    assert _reason(layout, ["--pyargs", "tests.unit.governance.test_a"]) is None  # one module file
