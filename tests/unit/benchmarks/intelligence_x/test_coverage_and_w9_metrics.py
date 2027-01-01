# © Artur Czarnecki. All rights reserved.

"""IIS-W9-03 coverage matrix and IIS-W9-04 cost and latency refusals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from benchmarks.intelligence_x.__main__ import main
from benchmarks.intelligence_x.coverage import (
    SPECIFICATION_PATH,
    CoverageError,
    Matrix,
    Row,
    Status,
    coverage_matrix,
    read_requirements,
)
from benchmarks.intelligence_x.grading import TrialContext, TrialRecord, Usage, record_trial
from benchmarks.intelligence_x.harness.summary import Cell
from benchmarks.intelligence_x.load_profiles import LoadProfileName
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.metrics import (
    W9_04_REQUIRED_METRICS,
    LoadFigure,
    check_w9_04_claim,
    claim_values,
    p99,
    summarize,
)
from benchmarks.intelligence_x.observation import Observation
from benchmarks.intelligence_x.schema import Submission
from benchmarks.intelligence_x.vocabulary import ClaimedStatus, FailureClass, Family, OutcomeClass, Population

pytestmark = pytest.mark.unit

_SHA = "a" * 40
_ARTIFACT = b"raw evidence"
_DIGEST = hashlib.sha256(_ARTIFACT).hexdigest()
_REQUIREMENTS = read_requirements(SPECIFICATION_PATH)


def _entry(subject: str, **changes: object) -> dict[str, object]:
    return {
        "subject": subject,
        "case_id": f"case-{subject}",
        "candidate_sha": _SHA,
        "result": "passed",
        "artifact_path": "proof.txt",
        "artifact_sha256": _DIGEST,
        "producer": "implementer",
        "reviewer": "reviewer",
        **changes,
    }


def _complete() -> list[dict[str, object]]:
    subjects = [f.value for f in Family] + [f.value for f in FailureClass]
    entries = [_entry(s) for s in subjects + list(_REQUIREMENTS.obligations) if s not in _REQUIREMENTS.producers]
    for obligation, tasks in _REQUIREMENTS.producers.items():
        entries.extend(_entry(obligation, producing_task=task) for task in tasks)
    return entries


def _write(tmp_path: Path, entries: list[dict[str, object]]) -> Path:
    (tmp_path / "proof.txt").write_bytes(_ARTIFACT)
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    return path


def _matrix(tmp_path: Path, entries: list[dict[str, object]]) -> Matrix:
    return coverage_matrix(evidence=_write(tmp_path, entries), candidate_sha=_SHA)


def _row(matrix: Matrix, subject: str) -> Row:
    return next(r for r in matrix.rows if r.subject == subject)


def test_complete_evidence_covers_every_required_subject(tmp_path: Path) -> None:
    matrix = _matrix(tmp_path, _complete())

    assert matrix.complete
    assert len(matrix.rows) == 6 + 17 + 56


@pytest.mark.parametrize(
    "changes",
    [
        {"candidate_sha": "b" * 40},
        {"candidate_sha": None},
        {"case_id": None},
        {"result": "not_executed"},
        {"result": None},
        {"artifact_sha256": None},
        {"artifact_sha256": "0" * 64},
        {"artifact_path": "absent.txt"},
        {"reviewer": None},
        {"reviewer": " Implementer "},
    ],
)
def test_defective_evidence_never_counts(tmp_path: Path, changes: dict[str, object]) -> None:
    entries = [e for e in _complete() if e["subject"] != "REF-II-02"] + [_entry("REF-II-02", **changes)]

    matrix = _matrix(tmp_path, entries)

    assert matrix.rows[0].subject == "REF-II-02"
    assert matrix.rows[0].status is Status.INVALID


def test_a_failure_is_listed_first_and_not_hidden_by_a_pass(tmp_path: Path) -> None:
    entries = _complete() + [_entry("REF-II-03", case_id="other", result="failed")]
    evidence = _write(tmp_path, entries)

    matrix = coverage_matrix(evidence=evidence, candidate_sha=_SHA)

    assert (matrix.rows[0].subject, matrix.rows[0].status) == ("REF-II-03", Status.FAILED)
    assert main(["coverage", "--evidence", str(evidence), "--candidate", _SHA]) == 1


def test_missing_and_unknown_subjects_keep_the_matrix_open(tmp_path: Path) -> None:
    entries = [e for e in _complete() if e["subject"] != "lost_worker"] + [_entry("II-OPR-99.99")]

    matrix = _matrix(tmp_path, entries)

    assert _row(matrix, "lost_worker").status is Status.MISSING
    assert _row(matrix, "II-OPR-99.99").status is Status.INVALID
    assert not matrix.complete


@pytest.mark.parametrize("task", ["IIS-W4-01", "IIS-W5-01"])
def test_selection_evidence_needs_agent_and_tool_producers(tmp_path: Path, task: str) -> None:
    entries = [e for e in _complete() if e["subject"] != "II-OPR-05.04"]
    entries.append(_entry("II-OPR-05.04", producing_task=task))

    assert _row(_matrix(tmp_path, entries), "II-OPR-05.04").status is Status.MISSING


def test_cli_writes_json_and_exits_zero_when_complete(tmp_path: Path) -> None:
    evidence = _write(tmp_path, _complete())
    output = tmp_path / "matrix.json"

    code = main(["coverage", "--evidence", str(evidence), "--candidate", _SHA, "--output", str(output)])

    assert code == 0
    assert Matrix.model_validate_json(output.read_bytes()).complete


def test_a_changed_specification_is_detected(tmp_path: Path) -> None:
    text = SPECIFICATION_PATH.read_text(encoding="utf-8")
    row = "| II-OPR-07.04 | Consumer compatibility | IIS-W8-07 | IIS-W9-03 |"
    assert row in text
    changed = tmp_path / "spec.md"
    changed.write_text(text.replace(row, row.replace("IIS-W9-03", "IIS-W9-06")), encoding="utf-8")

    with pytest.raises(CoverageError, match="disagree"):
        read_requirements(changed)


def _records(count: int, *, failed: int = 0, **usage: object) -> list[TrialRecord]:
    task = next(
        t for t in load_open_population(Population.DEVELOPMENT) if t.expected_outcome is OutcomeClass.VERIFIED_SUCCESS
    )
    context = TrialContext(
        trial_id="t", trial_index=0, population=Population.DEVELOPMENT, manifest_hash="m", code_sha=_SHA
    )
    measured = Usage.model_validate(
        {"wall_seconds": 10.0, "model_tokens": 5, "cost_units": 2.0, "attempts": 2, "human_interventions": 0} | usage
    )
    template = record_trial(
        task, context, Submission(status=ClaimedStatus.ERRORED, reason_code="x"), Observation((), (), 0), measured
    )
    passed = template.model_copy(
        update={"grade": template.grade.model_copy(update={"outcome": OutcomeClass.VERIFIED_SUCCESS})}
    )
    return [passed] * (count - failed) + [template] * failed


def test_p99_needs_a_hundred_samples() -> None:
    assert p99([1.0] * 99)[0] is None
    assert "99 samples" in str(p99([1.0] * 99)[1])
    assert p99([float(n) for n in range(1, 101)]) == (99.0, None)
    assert p99([1.0] * 100 + [None])[0] is None


def test_failed_trials_and_retries_are_charged_to_verified_goals() -> None:
    summary = summarize(_records(4, failed=2))

    assert summary.cost_per_verified_goal == 4.0
    assert summary.seconds_per_verified_goal == 20.0
    assert (summary.attempts, summary.retries, summary.model_tokens) == (8, 4, 20)


def test_unmeasured_metrics_are_unavailable_with_a_reason() -> None:
    summary = summarize(_records(3))

    assert summary.p99_seconds_to_verified is None
    assert {"p99_seconds_to_verified", "queue_seconds", "telemetry_overhead", "throughput"} <= set(summary.unavailable)


def _complete_values() -> dict[str, float | None]:
    return dict.fromkeys(W9_04_REQUIRED_METRICS, 1.0)


@pytest.mark.parametrize("metric", ["queue_seconds", "retries", "human_interventions", "p99_seconds_to_verified"])
def test_a_claim_without_a_required_metric_is_refused(metric: str) -> None:
    refusals = check_w9_04_claim(_complete_values() | {metric: None}, {}, (), ())

    assert len(refusals) == 1 and refusals[0].startswith(metric)


def test_a_summary_of_today_cannot_carry_a_claim() -> None:
    summary = summarize(_records(100, attempts=None))

    refusals = check_w9_04_claim(claim_values(summary), summary.unavailable, (), ())

    assert any(r.startswith("retries uncounted") for r in refusals)
    assert any(r.startswith("queue_seconds unavailable") for r in refusals)


def test_a_scale_claim_cannot_exceed_the_measured_load() -> None:
    measured = (LoadFigure(LoadProfileName.LOAD, 4, 1800, 1),)

    assert check_w9_04_claim(_complete_values(), {}, measured, measured) == ()
    for claim in (LoadFigure(LoadProfileName.LOAD, 8, 1800, 1), LoadFigure(LoadProfileName.STRESS, 4, 1800, 1)):
        assert check_w9_04_claim(_complete_values(), {}, (claim,), measured)


def test_a_report_cell_written_before_w9_still_reads() -> None:
    added = {"p99_seconds", "p99_seconds_to_verified", "seconds_per_verified_goal", "attempts", "retries"}
    assert all(not Cell.model_fields[name].is_required() for name in added | {"unavailable"})
