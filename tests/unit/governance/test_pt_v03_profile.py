"""PT-V03 profile of the regression gate: the workflow wiring and the non-vacuous verdict (no run is started)."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.ci import check_junit_nonvacuous as junit

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = (ROOT / ".github/workflows/unit-tests.yml").read_text(encoding="utf-8")


def _job() -> str:
    start = WORKFLOW.index("  pt-v03-qualification:\n")
    return WORKFLOW[start : WORKFLOW.index("\n  # AHE W1-B04", start)]


def test_the_workflow_offers_the_profile_and_binds_it_to_the_input_sha() -> None:
    assert "          - pt_v03\n" in WORKFLOW
    job = _job()
    assert "github.event.inputs.profile == 'pt_v03'" in job
    assert "ref: ${{ github.event.inputs.qualification_sha }}" in job
    assert 'ACTUAL_SHA="$(git rev-parse HEAD)"' in job and '"${ACTUAL_SHA}" != "${QUALIFICATION_SHA}"' in job
    assert "pt-v03-qualification-{0}" in WORKFLOW  # one run per SHA at a time


def test_the_job_runs_exactly_the_two_named_sets_as_whole_directories() -> None:
    job = _job()
    runs = [ln.strip() for ln in job.splitlines() if "pytest tests/qualification/" in ln]
    assert [r.split()[4] for r in runs] == ["tests/qualification/harness_01", "tests/qualification/ebh_5"]
    assert all("::" not in r and "-k " not in r and "--deselect" not in r for r in runs)
    assert "--extra mcp" in job  # the harness gates module needs it


def test_heavy_tests_are_enabled_in_ci_only_and_the_verdict_is_not_vacuous() -> None:
    job = _job()
    assert "IGX_OPERATOR_HEAVY_TESTS" not in job  # CI admits the broad run; the Operator variable is never set
    assert "scripts/ci/check_junit_nonvacuous.py" in job
    assert "HARNESS_OUTCOME" in job and "EBH5_OUTCOME" in job and "if: always()" in job


def _xml(tmp_path: Path, tests: int, skipped: int = 0, failures: int = 0, errors: int = 0) -> Path:
    path = tmp_path / "r.xml"
    path.write_text(
        f'<testsuites><testsuite tests="{tests}" skipped="{skipped}" failures="{failures}" errors="{errors}"/>'
        "</testsuites>",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("kwargs", "ok"),
    [
        ({"tests": 127}, True),
        ({"tests": 0}, False),  # zero collected
        ({"tests": 5, "skipped": 5}, False),  # all skipped
        ({"tests": 5, "skipped": 1}, False),  # any skip
        ({"tests": 5, "failures": 1}, False),
        ({"tests": 5, "errors": 1}, False),
    ],
)
def test_a_run_that_proves_nothing_fails(tmp_path: Path, kwargs: dict, ok: bool) -> None:
    assert (junit.verdict(_xml(tmp_path, **kwargs)) == []) is ok


def test_a_missing_or_unreadable_file_and_no_argument_fail(tmp_path: Path) -> None:
    assert junit.verdict(tmp_path / "none.xml")
    bad = tmp_path / "bad.xml"
    bad.write_text("<not xml", encoding="utf-8")
    assert junit.verdict(bad)
    assert junit.main([]) == 2
    assert junit.main([str(tmp_path / "none.xml")]) == 1
    assert junit.main([str(_xml(tmp_path, 3))]) == 0
