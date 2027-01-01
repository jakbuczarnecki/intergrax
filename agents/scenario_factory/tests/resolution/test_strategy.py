# © Artur Czarnecki. All rights reserved.

"""SFP-S8-06: solution classes are compared on criteria declared beforehand."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts.base import ArtifactVersionRef, PrincipalRef
from agents.scenario_factory.persistence import SfxScopeViolation
from agents.scenario_factory.resolution.strategy import (
    Judgement,
    SolutionStrategyComparison,
    StrategyCriteria,
    StrategyCriterion,
    StrategyOption,
    StrategyService,
    render_strategy_comparison,
)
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

AUTHOR = PrincipalRef.model_validate(PRINCIPAL)
CRITERIA = (StrategyCriterion(criterion_id="fit", statement="Solves the stated cause"),)


def option(solution_class: str, criterion: str = "fit", verdict: str = "MEETS") -> StrategyOption:
    return StrategyOption.model_validate(
        {
            "solution_class": solution_class,
            "summary": f"{solution_class} approach",
            "judgements": (Judgement.model_validate({"criterion_id": criterion, "verdict": verdict, "basis": "w:1"}),),
        }
    )


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[Backend]:
    platform = Platform("in_memory", tmp_path)
    opened = platform.open()
    open_scenario(opened.records)
    yield opened
    platform.close()


def declare(backend: Backend, minute: int = 1) -> StrategyCriteria:
    return StrategyService(records=backend.records).declare_criteria(
        SCOPE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        criteria=CRITERIA,
        created_by=AUTHOR,
        created_at=at(minute),
    )


def compare(
    backend: Backend, *options: StrategyOption, minute: int = 5, **overrides: Any
) -> SolutionStrategyComparison:
    fields: dict[str, Any] = {
        "criteria_ref": overrides.pop("criteria_ref", None) or declare(backend).artifact_ref(),
        "opportunity_refs": (),
        "options": options or (option("RULES"), option("NO_BUILD", verdict="FAILS")),
    }
    return StrategyService(records=backend.records).compare(
        SCOPE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        created_by=AUTHOR,
        created_at=at(minute),
        **{**fields, **overrides},
    )


@pytest.mark.parametrize(
    "options",
    [(option("RULES"),), (option("NO_BUILD"),), (option("RULES"), option("AGENT")), (option("RULES"),) * 2],
)
def test_at_least_two_classes_are_compared_and_no_build_is_one(
    backend: Backend, options: tuple[StrategyOption, ...]
) -> None:
    with pytest.raises(SfxError) as refused:
        compare(backend, *options)
    assert refused.value.code == "sfx.strategy.invalid"


def test_every_class_is_judged_on_exactly_the_declared_criteria(backend: Backend) -> None:
    with pytest.raises(SfxError) as refused:
        compare(backend, option("RULES", criterion="cheap"), option("NO_BUILD"))
    assert refused.value.code == "sfx.strategy.criteria_mismatch"
    with pytest.raises(ValueError, match="no criterion"):
        option("AGENT", verdict="NOT_ASSESSED")


def test_the_criteria_are_recorded_before_the_comparison(backend: Backend) -> None:
    unknown = ArtifactVersionRef(
        schema_id=StrategyCriteria.SCHEMA_ID,
        artifact_id=f"sfx:{SCENARIO}:strategy-criteria",
        version=1,
        canonical_digest=canonical_digest({"not": "stored"}),
    )
    with pytest.raises(SfxError) as missing:
        compare(backend, criteria_ref=unknown)
    assert missing.value.code == "sfx.strategy.criteria_missing"
    stored = declare(backend, minute=7)
    with pytest.raises(SfxError) as late:
        compare(backend, criteria_ref=stored.artifact_ref(), minute=7)
    assert late.value.code == "sfx.strategy.criteria_late"


def test_the_comparison_is_stored_reserved_and_recommends_nothing(backend: Backend) -> None:
    record = compare(backend)
    assert compare(backend, minute=9) == record
    text = render_strategy_comparison(record)
    assert "NO_BUILD: NO_BUILD approach" in text and "fit: FAILS - w:1" in text
    for stored in (record, declare(backend)):
        with pytest.raises(SfxScopeViolation, match="reserved"):
            backend.records.append(SCOPE, stored)
