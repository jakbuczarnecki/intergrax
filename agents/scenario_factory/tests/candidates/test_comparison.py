# © Artur Czarnecki. All rights reserved.

"""Comparison and champion selection on the REF-1 suite.

The suite has nine planned cases: one oracle for each of REF1-O-01..08 and one adversarial
case of REF1-O-01. So all passing is 10000 bp and one failing case is
8 * 10000 // 9 = 8888 bp. SECURITY cases are those of REF1-O-04 and REF1-O-07.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.candidates import (
    CandidateDeclarationError,
    CandidateInputError,
    CandidateMismatchError,
    MetricRule,
)
from agents.scenario_factory.contracts.base import SfxRecord
from agents.scenario_factory.persistence import (
    MissionRecord,
    MissionStore,
    SfxArtifactStore,
    SfxConflict,
    SfxIntegrityError,
    SfxNotFound,
    SfxScope,
)
from agents.scenario_factory.safety import SafetyGate, SafetyReport, safety_report_artifact_id
from agents.scenario_factory.tests.candidates import support as s

SECURITY_CASE = "REF1-O-04:oracle"


def _with_champion(tmp_path: Path) -> s.Candidates:
    """candidate-1 passes everything at cost 300 and becomes the first champion."""
    world = s.candidates(tmp_path)
    world.declare()
    world.evaluate("candidate-1", counters=s.counters(300, 1000))
    world.judged(s.safety("candidate-1"))
    world.compare("cmp-1")
    return world


def test_golden_comparison_report(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    # candidate-2: all pass, cheaper (200 < 300) although slower; cost is declared before runtime.
    world.evaluate("candidate-2", counters=s.counters(200, 1900))
    # candidate-3: cheapest and fastest, but 8888 bp is under the 10000 threshold.
    world.evaluate("candidate-3", failing=("REF1-O-02:oracle",), counters=s.counters(1, 1))
    world.add("candidate-4", 1, phase="PLAN")

    world.judged(s.safety("candidate-2"), s.safety("candidate-3"))

    outcome = world.compare("cmp-2")

    rows = {item.candidate_id: item for item in outcome.comparison.candidates}
    assert [
        (name, row.business_metrics.acceptance_pass_rate_bp, row.business_metrics.cost_total_minor)
        for name, row in rows.items()
    ] == [("candidate-1", 10000, 300), ("candidate-2", 10000, 200), ("candidate-3", 8888, 1)]
    assert [(item.candidate_id, item.status, item.reasons) for item in outcome.report.findings] == [
        ("candidate-1", "ELIGIBLE", ()),
        ("candidate-2", "ELIGIBLE", ()),
        (
            "candidate-3",
            "DISQUALIFIED",
            ("run_not_passed", "threshold_missed:acceptance_pass_rate_bp", "verdict_fail"),
        ),
    ]
    assert outcome.report.decision == "CHAMPION_REPLACED"
    assert (outcome.report.champion_before, outcome.report.champion_after) == ("candidate-1", "candidate-2")
    assert outcome.comparison.selection_rationale == (
        "candidate-2 is better than candidate-1 on cost_total_minor: 200 against 300."
    )
    assert outcome.report.not_evaluated == ("candidate-4",)
    assert outcome.report.comparison_digest == outcome.comparison.canonical_digest
    assert world.mission().champion_candidate_id == "candidate-2"


def test_security_regression_never_replaces_the_champion(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    world.evaluate("candidate-2", failing=(SECURITY_CASE,), counters=s.counters(1, 1))

    world.judged(s.safety("candidate-2"))

    outcome = world.compare("cmp-2")

    finding = outcome.report.findings[1]
    assert finding.status == "DISQUALIFIED"
    assert "security_regression" in finding.reasons
    assert outcome.comparison.candidates[1].security_regression_ref == outcome.report.artifact_id
    assert world.mission().champion_candidate_id == "candidate-1"


@pytest.mark.parametrize(
    "reports, status, reason",
    [
        ((s.safety("candidate-2", SafetyGate.EGRESS_DENY),), "DISQUALIFIED", "safety_gates_rejected"),
        # A later rejection supersedes the earlier pass of the same tree.
        (
            (s.safety("candidate-2"), s.safety("candidate-2", SafetyGate.SAST_RUFF)),
            "DISQUALIFIED",
            "safety_gates_rejected",
        ),
        # A pass of another tree says nothing about this one.
        ((s.safety("candidate-other"),), "INSUFFICIENT_EVIDENCE", "safety_missing"),
        ((), "INSUFFICIENT_EVIDENCE", "safety_missing"),
    ],
)
def test_without_passed_safety_gates_a_candidate_never_wins(
    tmp_path: Path, reports: tuple[SafetyReport, ...], status: str, reason: str
) -> None:
    world = _with_champion(tmp_path)
    world.evaluate("candidate-2", counters=s.counters(1, 1))
    world.judged(*reports)

    outcome = world.compare("cmp-2")

    finding = outcome.report.findings[1]
    assert (finding.status, finding.reasons) == (status, (reason,))
    assert outcome.report.champion_after == "candidate-1"


def test_unreadable_safety_record_never_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = _with_champion(tmp_path)
    world.evaluate("candidate-2", counters=s.counters(1, 1))
    world.judged(s.safety("candidate-2"))
    records = world.service._records  # pyright: ignore[reportPrivateUsage]
    unreadable = safety_report_artifact_id(s.SCENARIO, s.tree_of("candidate-2"))
    read = records.current

    def _current(scope: SfxScope, artifact_id: str, record_type: type[SfxRecord]) -> SfxRecord | None:
        if artifact_id == unreadable:
            raise SfxIntegrityError("artifact content is missing")
        return read(scope, artifact_id, record_type)

    monkeypatch.setattr(records, "current", _current)

    outcome = world.compare("cmp-2")

    assert outcome.report.findings[1].reasons == ("safety_unreadable",)
    assert outcome.report.findings[1].safety_report_ref is None
    assert outcome.report.champion_after == "candidate-1"


def test_report_references_the_recorded_safety_report(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    first = world.service.comparison(s.SCOPE, s.SCENARIO, s.MISSION_ID, "cmp-1")
    assert first is not None
    ref = first.report.findings[0].safety_report_ref
    assert ref is not None
    assert (ref.schema_id, ref.artifact_id, ref.version) == (
        "sfx.safety_report.v1",
        safety_report_artifact_id(s.SCENARIO, s.tree_of("candidate-1")),
        1,
    )


def test_missing_declared_metric_never_wins(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    world.evaluate("candidate-2", counters={"cost_total_minor": 1})

    world.judged(s.safety("candidate-2"))

    outcome = world.compare("cmp-2")

    assert outcome.report.findings[1].reasons == ("metric_missing:runtime_ms_p50",)
    assert outcome.report.champion_after == "candidate-1"


def test_tie_keeps_the_champion_and_champion_without_evidence_is_kept(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    world.evaluate("candidate-2", counters=s.counters(300, 1000))
    world.judged(s.safety("candidate-2"))
    tie = world.compare("cmp-2")
    assert tie.report.decision == "CHAMPION_KEPT"

    # The champion is rebuilt and the new tree has no recorded safety report yet.
    world.evaluate("candidate-1", counters=s.counters(300, 1000), tree=s.tree_of("candidate-1-rebuilt"))
    unknown = world.compare("cmp-3")
    assert (unknown.report.decision, unknown.report.champion_after) == ("CHAMPION_KEPT", "candidate-1")


def test_previous_champion_and_failures_stay_readable(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    world.evaluate("candidate-2", counters=s.counters(200, 1000))
    world.evaluate("candidate-3", failing=(SECURITY_CASE,), counters=s.counters(1, 1))
    world.judged(s.safety("candidate-2"), s.safety("candidate-3"))
    world.compare("cmp-2")

    history = world.missions.mission_history(s.SCOPE, s.SCENARIO, s.MISSION_ID)
    assert [item.champion_candidate_id for item in history] == [None, "candidate-1", "candidate-2"]
    for name in ("candidate-1", "candidate-2", "candidate-3"):
        assert world.missions.candidate_history(s.SCOPE, s.SCENARIO, s.MISSION_ID, name)
    first = world.service.comparison(s.SCOPE, s.SCENARIO, s.MISSION_ID, "cmp-1")
    assert first is not None
    assert first.report.champion_after == "candidate-1"


def test_only_predeclared_metrics_are_compared(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    changed = (MetricRule(metric="runtime_ms_p50", direction="LOWER_IS_BETTER", threshold=1),)
    with pytest.raises(CandidateDeclarationError):
        world.declare(changed)
    with pytest.raises(CandidateDeclarationError):
        world.service.compare(s.SCOPE, world.request("cmp-2", declaration_digest="sha256:" + "0" * 64))


def test_the_same_comparison_again_returns_the_stored_one(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    first = world.service.comparison(s.SCOPE, s.SCENARIO, s.MISSION_ID, "cmp-1")

    again = world.service.compare(s.SCOPE, world.request("cmp-1", compared_at="2027-01-01T00:00:00+00:00"))

    assert again == first
    history = world.missions.mission_history(s.SCOPE, s.SCENARIO, s.MISSION_ID)
    assert [item.champion_candidate_id for item in history] == [None, "candidate-1"]


@pytest.mark.parametrize(
    ("overrides", "refused"),
    [({}, False), ({"compared_by": s.PRINCIPAL.model_copy(update={"principal_id": "someone-else"})}, True)],
)
def test_a_comparison_repeated_after_the_champion_is_final_returns_the_stored_one(
    tmp_path: Path, overrides: dict[str, object], refused: bool
) -> None:
    world = _with_champion(tmp_path)
    first = world.service.comparison(s.SCOPE, s.SCENARIO, s.MISSION_ID, "cmp-1")
    frozen = world.mission().model_dump(mode="json", exclude={"canonical_digest"}) | {
        "lifecycle_phase": "CHAMPION_FROZEN"
    }
    world.missions.append_mission(
        s.SCOPE,
        MissionRecord.sealed(**frozen),
        work_item_id=world.work_item_id,
        expected_version=world.missions.mission_version(s.SCOPE, s.SCENARIO, s.MISSION_ID),
    )

    if refused:
        with pytest.raises(CandidateInputError, match="champion_frozen"):
            world.service.compare(s.SCOPE, world.request("cmp-1", **overrides))
    else:
        assert world.service.compare(s.SCOPE, world.request("cmp-1", **overrides)) == first
    with pytest.raises(CandidateInputError, match="champion_frozen"):
        world.compare("cmp-2")


def test_the_same_request_after_a_new_verdict_returns_the_stored_answer(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    answer = world.service.comparison(s.SCOPE, s.SCENARIO, s.MISSION_ID, "cmp-1")
    world.evaluate("candidate-2", counters=s.counters(200, 1000))
    world.judged(s.safety("candidate-2"))

    assert world.compare("cmp-1") == answer
    assert world.mission().champion_candidate_id == "candidate-1"
    with pytest.raises(SfxConflict):
        other = {"principal_id": "person-2", "actor_kind": "HUMAN"}
        world.service.compare(s.SCOPE, world.request("cmp-1", compared_by=type(s.PRINCIPAL).model_validate(other)))


@pytest.mark.parametrize("lost", ["publish", "append_mission"])
def test_a_comparison_cut_short_is_completed_by_the_same_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: str
) -> None:
    world = _with_champion(tmp_path)
    world.evaluate("candidate-2", counters=s.counters(200, 1000))
    world.judged(s.safety("candidate-2"))

    def cut(*_args: object, **_kwargs: object) -> None:
        raise ConnectionError("the process died here")

    append = SfxArtifactStore.append_envelope

    def cut_after_the_report(self: SfxArtifactStore, scope: SfxScope, record: Any) -> None:
        append(self, scope, record)
        cut()

    with monkeypatch.context() as mp:
        if lost == "publish":
            mp.setattr(SfxArtifactStore, "append_envelope", cut_after_the_report)
        else:
            mp.setattr(MissionStore, "append_mission", cut)
        with pytest.raises(ConnectionError):
            world.compare("cmp-2")
    assert world.mission().champion_candidate_id == "candidate-1"

    outcome = world.compare("cmp-2")

    assert outcome == world.service.comparison(s.SCOPE, s.SCENARIO, s.MISSION_ID, "cmp-2")
    assert outcome.report.champion_before == "candidate-1"
    assert world.mission().champion_candidate_id == "candidate-2"


def test_declaration_is_required_and_cannot_follow_a_run(tmp_path: Path) -> None:
    world = s.candidates(tmp_path)
    world.evaluate("candidate-1", counters=s.counters(1, 1))
    with pytest.raises(CandidateDeclarationError):
        world.declare()


def test_candidate_evaluated_on_another_suite_is_refused(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    world.add("candidate-2", 1, phase="PLAN", evaluation_suite_digest="sha256:" + "9" * 64)
    with pytest.raises(CandidateMismatchError):
        world.compare("cmp-2")


def test_verdict_of_another_candidate_is_refused(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    revisions = world.missions.candidate_history(s.SCOPE, s.SCENARIO, s.MISSION_ID, "candidate-1")
    world.add("candidate-2", 1, phase="PLAN", verdict_ref=revisions[-1].verdict_ref)
    with pytest.raises(CandidateMismatchError):
        world.compare("cmp-2")


def test_another_tenant_sees_nothing(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    with pytest.raises(CandidateDeclarationError):
        world.service.compare(s.OTHER_TENANT, world.request("cmp-2"))
    with pytest.raises(SfxNotFound):
        world.planner.plan(s.OTHER_TENANT, s.SCENARIO, s.MISSION_ID, work_item_id=world.work_item_id, limit=1)
    assert world.service.comparison(s.OTHER_TENANT, s.SCENARIO, s.MISSION_ID, "cmp-1") is None


def test_a_disqualified_champion_is_named_as_such(tmp_path: Path) -> None:
    world = _with_champion(tmp_path)
    world.judged(s.safety("candidate-1", SafetyGate.EGRESS_DENY))

    outcome = world.compare("cmp-2")

    assert outcome.report.findings[0].status == "DISQUALIFIED"
    assert outcome.report.champion_after == "candidate-1"
    rationale = outcome.comparison.selection_rationale
    assert rationale is not None
    assert "champion candidate-1 is kept although it is disqualified" in rationale
