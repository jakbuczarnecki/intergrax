"""PT-B01 / PT-B02 profiles of the regression gate: the workflow wiring (no run is started)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = (ROOT / ".github/workflows/unit-tests.yml").read_text(encoding="utf-8")

SETS = {
    "pt_b01": ["tenant_x", "dup_x", "trace_x"],  # R08, R15, R16
    "pt_b02": ["harness_01"],  # S03, run with --maxfail=3
}
# R15 of the qualification contract (AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md section 3a) is dup_x plus this node (K13)
R15_NODE = (
    "tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py"
    "::test_replay_x_closure_counters_computed"
)


def _job(profile: str) -> str:
    start = WORKFLOW.index(f"  {profile.replace('_', '-')}-qualification:\n")
    return re.split(r"\n  (?=[a-z#])", WORKFLOW[start + 1 :], maxsplit=1)[0]


@pytest.mark.parametrize("profile", SETS)
def test_the_workflow_offers_the_profile_and_binds_it_to_the_input_sha(profile: str) -> None:
    assert f"          - {profile}\n" in WORKFLOW
    assert f"github.event.inputs.profile != '{profile}'" in WORKFLOW  # never cancelled as a pull request run
    slug = profile.replace("_", "-")
    assert f"{slug}-qualification-{{0}}" in WORKFLOW  # one run per SHA at a time
    job = _job(profile)
    assert f"github.event.inputs.profile == '{profile}'" in job
    assert "github.event_name == 'workflow_dispatch'" in job
    assert "ref: ${{ github.event.inputs.qualification_sha }}" in job
    assert 'ACTUAL_SHA="$(git rev-parse HEAD)"' in job and '"${ACTUAL_SHA}" != "${QUALIFICATION_SHA}"' in job
    assert "--extra mcp" in job


@pytest.mark.parametrize("profile", SETS)
def test_the_job_runs_exactly_the_named_sets_as_whole_directories(profile: str) -> None:
    job = _job(profile)
    runs = [ln.strip() for ln in job.splitlines() if "pytest tests/qualification/" in ln and "collect-only" not in ln]
    assert [r.split()[4] for r in runs] == [f"tests/qualification/{s}" for s in SETS[profile]]
    assert all("::" not in r and "-k " not in r and "--deselect" not in r for r in runs)
    assert all(("--maxfail=3" in r) is (profile == "pt_b02") for r in runs)
    assert f"for set in {' '.join(SETS[profile])}; do" in job
    for s in SETS[profile]:  # one JUnit artifact per set
        assert f"--junitxml=build/qualification/{profile.replace('_', '-')}/{s}.xml" in job


@pytest.mark.parametrize("profile", SETS)
def test_heavy_tests_are_enabled_in_ci_only_and_the_verdict_is_not_vacuous(profile: str) -> None:
    job = _job(profile)
    assert "IGX_OPERATOR_HEAVY_TESTS" not in job and "IGX_OPERATOR_HEAVY_TESTS" not in WORKFLOW
    assert "if: always()" in job
    assert "python3 .trusted-ci/scripts/ci/check_junit_nonvacuous.py" in job
    assert "python3 scripts/ci/check_junit_nonvacuous.py" not in job
    assert "ref: ${{ github.sha }}" in job and "path: .trusted-ci" in job
    assert job.index("Verify HEAD equals qualification SHA") < job.index("Checkout trusted checker")
    assert '-o addopts="--import-mode=importlib"' in job and "--collect-only -q" in job
    for s in SETS[profile]:
        assert f"{s}.xml:$(cat ${{D}}/{s}.count)" in job
        assert f"id: {s}\n        continue-on-error: true" in job
        assert re.search(rf'test "\$\{{{s.upper().replace("_", "")}_OUTCOME\}}" = "success"', job)


def test_pt_b01_runs_the_r15_node_with_its_own_count_junit_log_and_verdict() -> None:
    job = _job("pt_b01")
    assert f"      R15_NODE: {R15_NODE}\n" in job  # exactly the contract node, nothing broader or narrower
    assert 'uv run --frozen pytest "${R15_NODE}" --collect-only -q' in job and 'test "${n}" = "1"' in job
    step = job[job.index("- name: PT-B01 roadmap_replay_x (the R15 node)") :]
    step = step[: step.index("- name: PT-B01 trace_x")]
    assert "id: roadmap_replay_x\n        continue-on-error: true" in step
    assert 'pytest "${R15_NODE}" -q --tb=line' in step and "--maxfail" not in step and "-k " not in step
    assert "--junitxml=build/qualification/pt-b01/roadmap_replay_x.xml" in step
    assert "tee build/qualification/pt-b01/roadmap_replay_x.log" in step and 'exit "${PIPESTATUS[0]}"' in step
    verdict = job[job.index("- name: PT-B01 verdict") :]
    assert "ROADMAPREPLAYX_OUTCOME: ${{ steps.roadmap_replay_x.outcome }}" in verdict
    assert 'test "${ROADMAPREPLAYX_OUTCOME}" = "success"' in verdict
    assert "roadmap_replay_x.xml:$(cat ${D}/roadmap_replay_x.count)" in verdict
    assert job.index("Verify HEAD equals qualification SHA") < job.index("PT-B01 roadmap_replay_x")
    assert job.index("PT-B01 roadmap_replay_x") < job.index("Upload qualification artifacts")  # in the SHA artifact
    path, name = R15_NODE.split("::")
    assert f"def {name}(" in (ROOT / path).read_text(encoding="utf-8")


def test_the_test_directories_exist_with_tests() -> None:
    for sets in SETS.values():
        for s in sets:
            assert list((ROOT / "tests/qualification" / s).glob("test_*.py")), s
