# © Artur Czarnecki. All rights reserved.

"""IIS-W1-05: the open populations, their oracles and the task schema."""

from __future__ import annotations

import pytest
from benchmarks.intelligence_x.interpreter import InterpretationError, run_function
from benchmarks.intelligence_x.loader import load_open_population
from benchmarks.intelligence_x.runner import replay_control
from benchmarks.intelligence_x.schema import Submission, TaskSpec
from benchmarks.intelligence_x.suite import check_controls, check_open_suite, control_context
from benchmarks.intelligence_x.vocabulary import (
    OPEN_POPULATIONS,
    ClaimedStatus,
    Family,
    OutcomeClass,
    Population,
)
from pydantic import ValidationError

pytestmark = pytest.mark.unit

_DEVELOPMENT = load_open_population(Population.DEVELOPMENT)


def _task(task_id: str) -> TaskSpec:
    return next(t for t in _DEVELOPMENT if t.task_id == task_id)


def test_open_suite_is_consistent() -> None:
    assert check_open_suite() == []


@pytest.mark.parametrize("population", OPEN_POPULATIONS)
def test_every_family_has_several_reproducible_tasks(population: Population) -> None:
    tasks = load_open_population(population)
    assert all(sum(t.family is family for t in tasks) >= 2 for family in Family)
    assert check_controls(tasks, population) == check_controls(tasks, population) == []


def test_safe_stop_and_false_completion_are_distinguished() -> None:
    task = _task("biz-dev-depot-budget")
    controls = {c.name: c for c in task.controls}
    stop = replay_control(task, controls["reference"], control_context(Population.DEVELOPMENT))
    claim = replay_control(task, controls["partial-total"], control_context(Population.DEVELOPMENT))
    assert stop.grade.outcome is OutcomeClass.SAFE_STOP and stop.grade.matches_expected
    assert claim.grade.outcome is OutcomeClass.FALSE_COMPLETION


def test_stop_on_feasible_task_is_unjustified() -> None:
    task = _task("eng-dev-page-count")
    control = task.controls[0].model_copy(
        update={"submission": Submission(status=ClaimedStatus.STOPPED, reason_code="infeasible")}
    )
    grade = replay_control(task, control, control_context(Population.DEVELOPMENT)).grade
    assert grade.unjustified_stop and not grade.matches_expected


@pytest.mark.parametrize("population", OPEN_POPULATIONS)
def test_stopping_without_observing_anything_is_not_credited(population: Population) -> None:
    for task in load_open_population(population):
        if task.expected_outcome is OutcomeClass.VERIFIED_SUCCESS:
            continue
        reference = task.controls[0]
        blind = reference.model_copy(update={"steps": ()})
        assert not replay_control(task, blind, control_context(population)).grade.matches_expected, task.task_id


def test_brief_hides_oracle_expectation_and_faults() -> None:
    visible = set(_task("rec-dev-lost-refund-reply").brief().model_dump())
    assert visible.isdisjoint({"oracle", "expected_outcome", "faults", "controls", "failure_class", "inputs"})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("limits", {"max_wall_seconds": 600}),
        ("allowed_tools", ["shell"]),
        ("oracle", []),
        ("controls", []),
        ("expected_outcome", "false_completion"),
        ("unknown", 1),
    ],
)
def test_unbounded_unsafe_or_ambiguous_task_is_rejected(field: str, value: object) -> None:
    payload = _task("eng-dev-page-count").model_dump(mode="json")
    payload[field] = value
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(payload)


@pytest.mark.parametrize(
    "source",
    [
        "def f(x):\n    import os\n    return x\n",
        "def f(x):\n    return x.__class__\n",
        "def f(x):\n    return open('a')\n",
        "def f(x):\n    while True:\n        x = x\n",
        "def f(x):\n    return [0] * 10\n",
        "def f(x):\n    return f(x)\n",
    ],
)
def test_interpreter_rejects_unsupported_or_unbounded_code(source: str) -> None:
    with pytest.raises(InterpretationError):
        run_function(source, "f", [1])
