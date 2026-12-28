# © Artur Czarnecki. All rights reserved.

"""``ProblemRunner`` over the product's public door (``common.driver``).

The flow needs more than a problem statement (claims, agents, tools, acceptance truth, metric
rules). The independent evaluator writes those after the reveal and supplies them through
``inputs_for``; this module derives nothing from a problem.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable

from ..common.driver import FlowInputs, FlowResult, StudioDriver
from .runner import ProblemOutcome
from .seal import Problem


def _no_extra_records(problem: Problem, result: FlowResult) -> Iterable[bytes]:
    return ()


class StudioProblemRunner:
    def __init__(
        self,
        inputs_for: Callable[[Problem], FlowInputs],
        driver_for: Callable[[FlowInputs], StudioDriver],
        *,
        extra_records: Callable[[Problem, FlowResult], Iterable[bytes]] = _no_extra_records,
    ) -> None:
        """``extra_records`` adds what the flow does not return (observations)."""
        self._inputs_for = inputs_for
        self._driver_for = driver_for
        self._extra_records = extra_records
        self._human_actions = "REAL_PERSON"

    @property
    def human_actions(self) -> str:
        return self._human_actions

    def run(self, problem: Problem) -> ProblemOutcome:
        inputs = self._inputs_for(problem)
        driver = self._driver_for(inputs)
        if driver.humans.kind != "REAL_PERSON":
            raise ValueError("a GEN run takes its human steps from a real person")
        result = driver.run_flow(inputs)
        documents = [
            json.dumps(record, sort_keys=True).encode("utf-8")
            for record in result.records.values()
            if isinstance(record, dict) and "schema_version" in record
        ]
        documents.extend(
            json.dumps(record, sort_keys=True).encode("utf-8")
            for record in (*(result.lifecycle or ()), *result.validations)
        )
        documents.extend(self._extra_records(problem, result))
        return ProblemOutcome(
            completed=result.stopped_at is None,
            scenario_id=inputs.scenario_id,
            documents=tuple(documents),
            stopped_at=result.stopped_at,
            stop_code=result.stop_code,
        )
