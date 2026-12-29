# © Artur Czarnecki. All rights reserved.

"""Harness logic on invented records; no value here is a measurement."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.mission.operations import MissionStatusView
from agents.scenario_factory.persistence.contracts import CandidateIteration
from agents.scenario_factory.specification.validation_record import SpecificationValidationRecord

from . import autonomy
from .records import Observations, ScenarioRecords, SideEffect, parse_records
from .report import aggregate, measure_scenario
from .tree_diff import diff_trees
from .usability import UsabilityRound, measure_usability, sus_score
from .values import INSUFFICIENT_EVIDENCE, MeasurementRefused, RunContext, distribution

_STEPS = ("DRAFT", "DISCOVERED", "SPECIFIED", "BLUEPRINTED")


def context(scenario: str = "toy-a", sha: str = "a" * 40) -> RunContext:
    return RunContext(
        run_id="unit-run",
        measurement_sha=sha,
        clean_tree=True,
        environment={"os": "Windows", "profile": "LAB"},
        engineering_mode="DETERMINISTIC_SCAFFOLD",
        set_id="REF",
        scenario_id=scenario,
    )


def lifecycle(scenario: str = "toy-a") -> tuple[Any, ...]:
    events: list[Any] = []
    previous = None
    for index, state in enumerate(_STEPS, start=1):
        record = c.ScenarioLifecycleRecord.sealed(
            tenant_id="t",
            workspace_id="w",
            work_item_id="i",
            scenario_id=scenario,
            artifact_id="lifecycle",
            version=index,
            created_at=f"2026-01-01T00:00:{index:02d}.000000Z",
            created_by={"principal_id": "p", "actor_kind": "HUMAN"},
            event_kind="TRANSITION",
            sequence=index,
            previous_record_digest=previous,
            **{"from": None if index == 1 else _STEPS[index - 2]},
            to=state,
            actor={"principal_id": "p", "actor_kind": "HUMAN"},
            intervention_class="MANUAL_EDIT" if state == "SPECIFIED" else "AUTOMATED",
            subject_artifact_ref=None,
            evidence_refs=[],
            decision_binding_ref=None,
            engineering_job_ref=None,
            legacy_lifecycle_projection=None,
            reason=None,
        )
        previous = record.canonical_digest
        events.append(record)
    return tuple(events)


def test_percentiles_need_twenty_samples() -> None:
    assert distribution([3, 1])["median"] == "insufficient_samples"
    result = distribution(list(range(1, 21)))
    assert (result["median"], result["p10"], result["p90"]) == (10, 2, 18)


def test_dirty_tree_and_short_sha_are_refused() -> None:
    with pytest.raises(MeasurementRefused):
        context(sha="abc")
    with pytest.raises(MeasurementRefused):
        RunContext("r", "a" * 40, False, {"os": "o", "profile": "LAB"}, "DETERMINISTIC_SCAFFOLD", "REF", "s")


def test_lifecycle_metrics_and_missing_inputs() -> None:
    result = measure_scenario(ScenarioRecords(lifecycle()), context())
    assert result.metric("G-2").value == 1
    assert result.metric("G-4a").value == 0
    assert result.metric("G-5.elapsed.DRAFT-DISCOVERED").value == 1.0
    for metric_id in ("G-1", "M-7.cost_per_run", "M-8.idempotency_violations", "AUTO-12"):
        assert result.metric(metric_id).status == INSUFFICIENT_EVIDENCE


def test_records_survive_json_and_tampering_is_refused() -> None:
    documents = [record.model_dump_json(by_alias=True).encode() for record in lifecycle()]
    assert len(parse_records(documents).records) == len(_STEPS)
    broken = documents[0].replace(b'"toy-a"', b'"toy-z"')
    with pytest.raises(ValueError):
        parse_records([broken])


def verdict(version: int, result: str) -> Any:
    return SpecificationValidationRecord.sealed(
        tenant_id="t",
        workspace_id="w",
        work_item_id="i",
        scenario_id="toy-a",
        artifact_id="validation",
        version=version,
        created_at="2026-01-01T00:00:00.000000Z",
        created_by={"principal_id": "p", "actor_kind": "HUMAN"},
        specification_version=version,
        result=result,
        findings=[] if result == "VALID" else [{"pointer": "", "code": "c"}],
        specification_digest="sha256:" + "0" * 64 if result == "VALID" else None,
    )


def test_first_pass_validity_is_the_first_recorded_verdict() -> None:
    records = parse_records(
        [r.model_dump_json(by_alias=True).encode() for r in (verdict(2, "VALID"), verdict(1, "INVALID"))]
    )
    assert measure_scenario(records, context()).metric("G-3a").value == 0
    later_only = ScenarioRecords(tuple(records.of(SpecificationValidationRecord)[:1]))
    assert measure_scenario(later_only, context()).metric("G-3a").status == INSUFFICIENT_EVIDENCE


def test_latency_percentiles_need_twenty_case_runs() -> None:
    def report(cases: int) -> Any:
        return c.ScenarioRunReport.model_construct(
            test_results=tuple(SimpleNamespace(status="PASS") for _ in range(cases)),
            measurements=SimpleNamespace(
                latency_p50_ms=7, latency_p95_ms=9, throughput_per_minute=30, tokens_total=None,
                cost_minor_units=None, currency=None,
            ),
            canonical_digest="sha256:" + "1" * 64,
        )  # fmt: skip

    few = measure_scenario(ScenarioRecords((report(19),)), context()).metric("M-6.p95")
    assert few.status == INSUFFICIENT_EVIDENCE
    assert measure_scenario(ScenarioRecords((report(20),)), context()).metric("M-6.p95").value == 9


def test_one_key_with_two_effects_is_a_violation() -> None:
    effects = tuple(SideEffect(idempotency_key="k", effect_digest=d) for d in ("one", "two"))
    result = measure_scenario(ScenarioRecords((), Observations(side_effects=effects)), context())
    assert result.metric("M-8.idempotency_violations").value == 1


def test_aggregate_refuses_mixed_shas() -> None:
    first = measure_scenario(ScenarioRecords(lifecycle()), context())
    second = measure_scenario(ScenarioRecords(lifecycle("toy-b")), context("toy-b", "b" * 40))
    with pytest.raises(MeasurementRefused):
        aggregate([first, second])
    assert aggregate([first])["metrics"]["G-2"]["distribution"]["n"] == 1


def test_usability_needs_five_recorded_participants() -> None:
    assert sus_score([5, 1] * 5) == 100.0
    assert all(m.status == INSUFFICIENT_EVIDENCE for m in measure_usability([]))
    one = {
        "participant_code": "P01",
        "profile": "RP-BU",
        "consent_record_ref": "unit-fixture",
        "sus_answers": [3] * 10,
        "tasks": [{"task_id": "T1-01", "completed": True, "facilitator_help": False}],
    }
    body = {
        "schema_version": "sfx.usability_round.v1",
        "round": 1,
        "measurement_sha": "a" * 40,
        "facilitator_ref": "unit-fixture",
        "participant_kind": "REAL_PEOPLE",
        "participants": [one],
    }
    values = measure_usability([UsabilityRound.model_validate(body)])
    assert all(m.status == INSUFFICIENT_EVIDENCE for m in values)
    with pytest.raises(ValueError):
        UsabilityRound.model_validate({k: v for k, v in body.items() if k != "participant_kind"})
    unsigned = {k: v for k, v in one.items() if k != "consent_record_ref"}
    five = [{**unsigned, "participant_code": f"P0{n}"} for n in range(1, 6)]
    with pytest.raises(ValueError):
        UsabilityRound.model_validate({**body, "participants": five})
    simulated = {**body, "participants": five, "participant_kind": "SIMULATED"}
    values = measure_usability([UsabilityRound.model_validate(simulated)])
    assert values and all("participants:SIMULATED" in m.sources for m in values)


def test_tree_diff_counts_lines_and_binaries(tmp_path: Any) -> None:
    for name, text, blob in (("before", "a\nb\n", b"\0x"), ("after", "a\nc\nd\n", b"\0y")):
        root = tmp_path / name
        root.mkdir()
        (root / "code.py").write_text(text, encoding="utf-8")
        (root / "data.bin").write_bytes(blob)
    diff = diff_trees(tmp_path / "before", tmp_path / "after")
    assert (diff.added_lines, diff.deleted_lines, diff.generated_total_lines) == (2, 1, 2)
    assert diff.binary_files_changed == 1


def status_document(*states: str) -> bytes:
    """A sealed ``mission_status`` view as the bundle holds it, with one intervention per state."""
    view = MissionStatusView.sealed(
        tenant_id="t",
        scenario_id="toy-a",
        mission_id="m",
        state="ACTIVE",
        stop_code=None,
        reason=None,
        interventions=[
            {
                "mission_version": number,
                "state": state,
                "requested_by": "p",
                "reason_code": state,
                "raised_at": f"2026-01-01T00:00:{number:02d}.000000Z",
                "resolved_by": None,
                "resolved_at": None,
            }
            for number, state in enumerate(states, start=1)
        ],
    )
    return view.model_dump_json(by_alias=True).encode()


class _Partial(ScenarioRecords):
    """Holds job and iteration stubs that carry only what AUTO-04 reads, so no digest to verify."""

    def __post_init__(self) -> None:
        return None


def test_escalations_are_the_recorded_interventions_of_the_mission() -> None:
    work = (
        CandidateIteration.model_construct(candidate_id="c1"),
        c.EngineeringJobRecord.model_construct(artifact_id="job", version=1, attempt=1, created_at="1"),
        c.EngineeringJobRecord.model_construct(artifact_id="job", version=2, attempt=3, created_at="1"),
    )

    def auto04(*documents: bytes) -> Any:
        records = _Partial((*work, *parse_records(documents).records))
        return autonomy._auto04(records)

    # Two reads of one mission: the later one holds the earlier escalation too; a pause is none.
    reads = (status_document("ESCALATED"), status_document("ESCALATED", "PAUSED", "ESCALATED"))
    assert auto04(*reads).value["escalations"] == 2
    assert auto04(*reads).value["repair_attempts"] == 2
    assert auto04(status_document()).value["escalations"] == 0
    assert auto04().status == INSUFFICIENT_EVIDENCE
