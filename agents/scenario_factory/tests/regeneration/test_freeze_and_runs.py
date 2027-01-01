# © Artur Czarnecki. All rights reserved.

"""SFP-S15-03: criteria bound by digest before the first run, by an independent author."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.scenario_factory import regeneration as r
from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.evaluation.contracts import CriterionVerdict
from agents.scenario_factory.persistence import SfxScopeViolation

from .support import AUTHOR, GENERATOR, HIDDEN, JUDGE, SCENARIO, World, freeze_request, listed

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def _refused(code: r.RegenerationRefusalCode):
    return pytest.raises(r.RegenerationRefused, match=code.value)


def _passing(*ids: str) -> tuple[CriterionVerdict, ...]:
    return tuple(CriterionVerdict(criterion_id=i, result="PASS", evidence_refs=(f"proof:{i}",)) for i in ids)


def test_the_criteria_are_bound_by_digest_before_the_first_run(world: World) -> None:
    with _refused(r.RegenerationRefusalCode.NOT_FROZEN):
        world.comparisons.start_run(
            world.scope, SCENARIO, run_id="run-1", criteria_digest="x", generator=GENERATOR, at=world.clock()
        )
    frozen = world.freeze()

    assert frozen.criteria_digest == canonical_digest(frozen.frozen)
    assert frozen.frozen.hidden_paths == (HIDDEN, "tests/legal_application")
    with _refused(r.RegenerationRefusalCode.CRITERIA_CHANGED):
        world.comparisons.start_run(
            world.scope,
            SCENARIO,
            run_id="run-1",
            criteria_digest="sha256:" + "1" * 64,
            generator=GENERATOR,
            at=world.clock(),
        )
    run = world.start().runs[0]
    assert run.criteria_digest == frozen.criteria_digest


def test_criteria_may_change_before_the_first_run_and_never_after_it(world: World) -> None:
    first = world.freeze()
    changed = (r.FrozenCriterion(criterion_id="AC-9", statement="other"),)
    second = world.freeze(criteria=changed)
    assert second.version == 2 and second.criteria_digest != first.criteria_digest
    world.start()

    with _refused(r.RegenerationRefusalCode.ALREADY_FROZEN):
        world.freeze()


def test_a_record_with_altered_criteria_is_not_accepted(world: World) -> None:
    record = world.freeze()
    frozen = record.frozen.model_copy(update={"criteria": record.frozen.criteria[:1]})

    with pytest.raises(ValidationError, match="criteria_digest"):
        r.RegenerationComparisonRecord.sealed(**{**dict(record), "frozen": frozen})


def test_the_generic_append_cannot_rewrite_the_record(world: World) -> None:
    record = world.freeze()

    with pytest.raises(SfxScopeViolation, match="reserved"):
        world.records.append(world.scope, record)


def test_the_builder_of_the_hand_built_version_does_not_write_the_criteria(world: World) -> None:
    with _refused(r.RegenerationRefusalCode.AUTHOR_NOT_INDEPENDENT):
        world.freeze(hand_built_by=("developer", AUTHOR.principal_id))


def test_the_author_does_not_generate_the_scenario(world: World) -> None:
    record = world.freeze()

    with _refused(r.RegenerationRefusalCode.AUTHOR_NOT_INDEPENDENT):
        world.comparisons.start_run(
            world.scope,
            SCENARIO,
            run_id="run-1",
            criteria_digest=record.criteria_digest,
            generator=PrincipalRef(principal_id=AUTHOR.principal_id, actor_kind="AGENT"),
            at=world.clock(),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"hand_built_by": ()},
        {"criteria": ()},
        {"data": {}},
        {"hand_built": (r.Measurement.not_recorded("time"),)},
        {"measures": (r.FrozenMeasure(measure_id="cost", unit="x", description="again"),)},
        {"further_hidden_paths": ("../outside",)},
        {"further_hidden_paths": ("a\\b",)},
    ],
)
def test_incomplete_or_malformed_expectations_are_refused(world: World, changes: dict[str, object]) -> None:
    with _refused(r.RegenerationRefusalCode.INVALID_CRITERIA):
        world.freeze(**changes)


@pytest.mark.parametrize("path", ["applications/unknown", HIDDEN])
def test_only_an_included_scenario_of_the_list_is_frozen(world: World, path: str) -> None:
    disposition = "LEFT_OUT" if path == HIDDEN else "GENERATE"
    rows = listed(disposition)
    if disposition == "LEFT_OUT":
        rows = rows.model_copy(update={"rows": (rows.rows[0].model_copy(update={"order": None}),)})

    with _refused(r.RegenerationRefusalCode.NOT_ON_LIST):
        world.comparisons.freeze(
            world.scope, freeze_request(scenario_path=path), listed=rows, author=AUTHOR, at=world.clock()
        )


def test_time_cost_and_interventions_are_always_stated_and_never_invented(world: World) -> None:
    world.freeze()
    world.start()
    assert r.unrecorded_measures(world.comparisons.record(world.scope, SCENARIO), "run-1") == (
        "cost",
        "interventions",
        "open_claims",
        "time",
    )

    record = world.finish(cost=r.Measurement.not_recorded("cost"))

    rows = {row.measure_id: row for row in r.compare(record, "run-1")}
    assert rows["time"].generated.status == "RECORDED" and rows["time"].generated.value == 60
    assert rows["time"].difference == 60 - 7200
    assert rows["cost"].generated.value is None and rows["cost"].difference is None
    assert rows["interventions"].difference == 2 - 5
    assert rows["open_claims"].hand_built.status == "NOT_RECORDED"
    assert r.unrecorded_measures(record, "run-1") == ("cost", "open_claims")


def test_a_generation_cost_is_not_compared_with_an_unrecorded_hand_built_cost(world: World) -> None:
    world.freeze()
    world.start()

    record = world.finish()

    assert {row.measure_id: row.difference for row in r.compare(record, "run-1")}["cost"] is None


@pytest.mark.parametrize("value", [(0, None, None), (None, "s", "ref")])
def test_a_value_without_record_is_impossible(value: tuple[int | None, str | None, str | None]) -> None:
    number, unit, ref = value
    with pytest.raises(ValidationError, match="recorded"):
        r.Measurement(measure_id="time", status="NOT_RECORDED", value=number, unit=unit, evidence_ref=ref)


@pytest.mark.parametrize(
    "changes",
    [
        {"measures": ()},
        {"measures": (r.Measurement.not_recorded("open_claims"), r.Measurement.not_recorded("extra"))},
        {"measures": (r.Measurement.recorded("open_claims", 1, "kg", "ref"),)},
        {"cost": r.Measurement.not_recorded("interventions")},
    ],
)
def test_a_run_states_every_measure(world: World, changes: dict[str, object]) -> None:
    world.freeze()
    world.start()

    with _refused(r.RegenerationRefusalCode.MEASURES_INCOMPLETE):
        world.finish(**changes)


@pytest.mark.parametrize("data", [{}, {"claims.csv": b"id,amount\n1,11\n"}])
def test_a_run_on_other_data_is_refused(world: World, data: dict[str, bytes]) -> None:
    world.freeze()
    world.start()

    with _refused(r.RegenerationRefusalCode.DATA_CHANGED):
        world.finish(data=data)


def test_a_missing_result_is_not_a_pass(world: World) -> None:
    world.freeze()
    world.start()
    assert r.outcome(world.comparisons.record(world.scope, SCENARIO), "run-1") == "NOT_FINISHED"
    assert r.outcome(world.finish(), "run-1") == "NOT_JUDGED"

    record = world.comparisons.judge_run(
        world.scope, SCENARIO, run_id="run-1", results=_passing("AC-1"), judge=JUDGE, at=world.clock()
    )

    assert record.runs[0].results[1].result == "INSUFFICIENT_EVIDENCE"
    assert r.outcome(record, "run-1") == "DOES_NOT_MEET_CRITERIA"


def test_all_frozen_criteria_passing_with_evidence_meet_them(world: World) -> None:
    world.freeze()
    world.start()
    world.finish()

    record = world.comparisons.judge_run(
        world.scope, SCENARIO, run_id="run-1", results=_passing("AC-1", "AC-2"), judge=JUDGE, at=world.clock()
    )

    assert r.outcome(record, "run-1") == "MEETS_CRITERIA"


@pytest.mark.parametrize(
    ("results", "judge", "code"),
    [
        (_passing("AC-1"), GENERATOR, r.RegenerationRefusalCode.JUDGE_NOT_INDEPENDENT),
        (_passing("AC-7"), JUDGE, r.RegenerationRefusalCode.INVALID_CRITERIA),
        ((CriterionVerdict(criterion_id="AC-1", result="PASS"),), JUDGE, r.RegenerationRefusalCode.NO_EVIDENCE),
    ],
)
def test_a_judgement_without_independence_or_evidence_is_refused(
    world: World,
    results: tuple[CriterionVerdict, ...],
    judge: PrincipalRef,
    code: r.RegenerationRefusalCode,
) -> None:
    world.freeze()
    world.start()
    world.finish()

    with _refused(code):
        world.comparisons.judge_run(
            world.scope, SCENARIO, run_id="run-1", results=results, judge=judge, at=world.clock()
        )
