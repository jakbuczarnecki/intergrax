# © Artur Czarnecki. All rights reserved.

"""SFP-S8-05: effort goes where it pays, or nowhere."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts.base import ArtifactVersionRef, PrincipalRef
from agents.scenario_factory.discovery.root_cause import FindingRef
from agents.scenario_factory.persistence import SfxScopeViolation
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.tests.persistence.support import (
    PRINCIPAL,
    SCENARIO,
    SCOPE,
    WORK_ITEM,
    Backend,
    Platform,
    at,
    open_scenario,
)
from agents.scenario_factory.value.opportunity import (
    NO_COMMITMENT,
    Criterion,
    DeclaredPoints,
    Opportunity,
    OpportunityAssessment,
    OpportunityCriteria,
    OpportunityService,
    render_opportunity_assessment,
)

NAMES = ("value", "cost", "effort", "risk")


def criteria(**weights: int) -> tuple[Criterion, ...]:
    chosen = {"value": 4000, "cost": 2000, "effort": 2000, "risk": 2000, **weights}
    return tuple(
        Criterion.model_validate(
            {"name": name, "weight_bp": weight, "zero_points_means": "none", "hundred_points_means": "the most"}
        )
        for name, weight in chosen.items()
    )


def points(value: int) -> DeclaredPoints:
    return DeclaredPoints(low=value, high=value, source="ESTIMATED", reference="workshop:1")


def option(option_id: str, kind: str = "CHANGE", /, **stated: Any) -> Opportunity:
    fields: dict[str, Any] = {name: None for name in NAMES}
    fields.update({name: None if value is None else points(value) for name, value in stated.items()})
    return Opportunity.model_validate(
        {
            "option_id": option_id,
            "kind": kind,
            "title": f"option {option_id}",
            "finding_refs": (FindingRef(finding_id="f1", finding_digest=canonical_digest({"f": 1})),),
            "root_cause_refs": (),
            **fields,
        }
    )


def nothing(**stated: Any) -> Opportunity:
    return option("stay", "NO_BUILD", **{"value": 0, "cost": 0, "effort": 0, "risk": 0, **stated})


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[Backend]:
    platform = Platform("in_memory", tmp_path)
    opened = platform.open()
    open_scenario(opened.records)
    yield opened
    platform.close()


def declare(backend: Backend, minute: int = 1, **weights: int) -> OpportunityCriteria:
    return OpportunityService(records=backend.records).declare_criteria(
        SCOPE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        criteria=criteria(**weights),
        created_by=PrincipalRef.model_validate(PRINCIPAL),
        created_at=at(minute),
    )


def assess(
    backend: Backend, *options: Opportunity, ref: ArtifactVersionRef | None = None, minute: int = 5
) -> OpportunityAssessment:
    return OpportunityService(records=backend.records).assess(
        SCOPE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        criteria_ref=ref or declare(backend).artifact_ref(),
        options=options,
        created_by=PrincipalRef.model_validate(PRINCIPAL),
        created_at=at(minute),
    )


def test_criteria_and_weights_are_recorded_before_the_ranking(backend: Backend) -> None:
    unrecorded = ArtifactVersionRef(
        schema_id=OpportunityCriteria.SCHEMA_ID,
        artifact_id=f"sfx:{SCENARIO}:opportunity-criteria",
        version=1,
        canonical_digest=canonical_digest({"not": "stored"}),
    )
    with pytest.raises(SfxError) as refused:
        assess(backend, option("a"), nothing(), ref=unrecorded)
    assert refused.value.code == "sfx.opportunity.criteria_missing"
    stored = declare(backend, minute=3)
    for minute in (2, 3):
        with pytest.raises(SfxError) as late:
            assess(backend, option("a"), nothing(), ref=stored.artifact_ref(), minute=minute)
        assert late.value.code == "sfx.opportunity.criteria_late"
    assert assess(backend, option("a"), nothing(), ref=stored.artifact_ref()).criteria_ref == stored.artifact_ref()


def test_a_ref_with_another_digest_or_scenario_is_refused(backend: Backend) -> None:
    ref = declare(backend).artifact_ref()
    for changed in (
        {"canonical_digest": canonical_digest({"x": 1})},
        {"artifact_id": "sfx:other:opportunity-criteria"},
        {"version": 2},
    ):
        with pytest.raises(SfxError, match="criteria"):
            assess(backend, option("a"), nothing(), ref=ref.model_copy(update=changed))


@pytest.mark.parametrize("weights", [{"value": 4001}, {"risk": 1}])
def test_weights_must_add_up(backend: Backend, weights: dict[str, int]) -> None:
    with pytest.raises(SfxError, match="basis points"):
        declare(backend, **weights)


def test_every_criterion_is_declared(backend: Backend) -> None:
    with pytest.raises(SfxError, match="each of the criteria"):
        OpportunityService(records=backend.records).declare_criteria(
            SCOPE,
            scenario_id=SCENARIO,
            work_item_id=WORK_ITEM,
            criteria=criteria()[:3],
            created_by=PrincipalRef.model_validate(PRINCIPAL),
            created_at=at(1),
        )


@pytest.mark.parametrize("name", NAMES)
def test_a_missing_input_widens_the_interval_and_never_becomes_zero(backend: Backend, name: str) -> None:
    full = {"value": 60, "cost": 40, "effort": 40, "risk": 40}
    known = assess(backend, option("a", **full), nothing())
    unknown = assess(backend, option("a", **{**full, name: None}), nothing(), minute=6)
    as_zero = assess(backend, option("a", **{**full, name: 0}), nothing(), minute=7)
    one = {
        record.version: next(r for r in record.ranking if r.option_id == "a") for record in (known, unknown, as_zero)
    }
    before, gap, zero = one[known.version], one[unknown.version], one[as_zero.version]
    assert gap.score_low < before.score_low <= before.score_high < gap.score_high
    assert gap.score_low < gap.score_high and (gap.score_low, gap.score_high) != (zero.score_low, zero.score_high)
    assert gap.missing_inputs == (name,)
    assert f"not measured: {name}" in render_opportunity_assessment(unknown)


def test_no_build_is_reported_as_the_result(backend: Backend) -> None:
    poor = option("a", value=5, cost=90, effort=90, risk=90)
    record = assess(backend, poor, nothing())
    assert (record.result, record.result_option_id) == ("NO_BUILD", "stay")
    assert record.ranking[0].option_id == "stay"
    assert render_opportunity_assessment(record).startswith("Result: NO_BUILD (option stay)")


def test_a_clear_winner_is_build_and_unsettled_inputs_are_undecided(backend: Backend) -> None:
    clear = assess(backend, option("a", value=100, cost=10, effort=10, risk=10), nothing())
    assert (clear.result, clear.result_option_id) == ("BUILD", "a")
    unsettled = assess(backend, option("a"), nothing(), minute=6)
    assert (unsettled.result, unsettled.result_option_id) == ("UNDECIDED", None)
    assert NO_COMMITMENT in render_opportunity_assessment(unsettled)


def test_equal_middles_share_a_priority(backend: Backend) -> None:
    record = assess(backend, option("a", value=50), option("b", value=50), nothing())
    assert [item.priority for item in record.ranking if item.option_id != "stay"] in ([1, 1], [2, 2])


@pytest.mark.parametrize("options", [(option("a"),), (nothing(),), (option("a"), nothing(), option("s", "NO_BUILD"))])
def test_no_build_is_always_one_of_the_compared_options(backend: Backend, options: tuple[Opportunity, ...]) -> None:
    with pytest.raises(SfxError):
        assess(backend, *options)


@pytest.mark.parametrize("bad", [{"low": 50, "high": 40}, {"low": -1, "high": 1}, {"low": 0, "high": 101}])
def test_malformed_points_are_refused(bad: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        DeclaredPoints.model_validate({**bad, "source": "ESTIMATED", "reference": "w:1"})


def test_the_records_are_reserved_and_versioned(backend: Backend) -> None:
    first = assess(backend, option("a"), nothing())
    assert assess(backend, option("a"), nothing(), minute=8) == first
    assert declare(backend, minute=9) == declare(backend, minute=10)
    for stored in (first, declare(backend)):
        with pytest.raises(SfxScopeViolation, match="reserved"):
            backend.records.append(SCOPE, stored)
