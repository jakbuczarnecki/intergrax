# © Artur Czarnecki. All rights reserved.

"""The verdict of a human-led candidate reaches its iteration history (SFS-W4-03).

The composition and its named test doubles are in ``lifecycle_support``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.persistence import CandidateIteration, MissionStore

from scenario_studio_application.tests.serving.lifecycle_support import (
    MISSION_ID,
    SCENARIO,
    SCOPE,
    Studio,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def studio(tmp_path: Path) -> Studio:
    """A sandbox tested build whose candidate waits for its evaluation."""
    studio = Studio(tmp_path)
    studio.walk_to("BUILT")
    studio.sandbox()
    studio.seed_candidate()
    return studio


def _history(studio: Studio, candidate_id: str = "candidate-1") -> tuple[CandidateIteration, ...]:
    return MissionStore(studio.records).candidate_history(SCOPE, SCENARIO, MISSION_ID, candidate_id)


def _phases(studio: Studio) -> list[str]:
    return [record.phase for record in _history(studio)]


def test_the_verdict_is_recorded_on_the_candidate(studio: Studio) -> None:
    built = _history(studio)[-1]

    studio.evaluate()

    evaluated = _history(studio)[-1]
    assert _phases(studio) == ["BUILD_BOUND", "EVALUATED"]
    assert evaluated.engineering_job_id == built.engineering_job_id == studio.job_id()
    assert evaluated.handoff_request_ref == built.handoff_request_ref
    assert evaluated.blueprint_digest == built.blueprint_digest
    assert evaluated.evaluation_suite_digest is not None
    assert evaluated.verdict_ref is not None
    assert evaluated.cost_counters is not None
    assert set(evaluated.cost_counters) == {"runtime_ms_p50"}


def test_repeating_either_operation_adds_no_revision(studio: Studio) -> None:
    studio.evaluate()
    history = _history(studio)

    studio.evaluate()
    repeated = studio.seed_candidate()

    assert _history(studio) == history
    assert repeated["phase"] == "EVALUATED"


def test_a_hypothesis_is_not_accepted_after_the_verdict(studio: Studio) -> None:
    studio.evaluate()
    history = _history(studio)

    studio.refused(
        "sfx.record_iteration",
        scenario_id=SCENARIO,
        improvement_hypothesis="stated too late",
        **studio.iteration_body(),
    )

    assert _history(studio) == history


class _Interrupted(RuntimeError):
    """Test double of a process that dies before the candidate revision is written."""


def test_repeating_the_evaluation_repairs_a_lost_revision(studio: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    append = MissionStore.append_iteration

    def interrupted(self: MissionStore, scope: Any, record: CandidateIteration, **members: Any) -> None:
        raise _Interrupted(record.phase)

    monkeypatch.setattr(MissionStore, "append_iteration", interrupted)
    with pytest.raises(_Interrupted):
        studio.evaluate()
    monkeypatch.setattr(MissionStore, "append_iteration", append)
    assert _phases(studio) == ["BUILD_BOUND"]

    studio.evaluate()

    assert _phases(studio) == ["BUILD_BOUND", "EVALUATED"]


def test_a_run_of_an_unknown_job_is_not_bound(studio: Studio) -> None:
    body = {**studio.evaluation_body(), "job_id": "another-job"}

    studio.refused("sfx.evaluate_run", scenario_id=SCENARIO, acceptance_truth=studio.truth(), **body)

    assert _phases(studio) == ["BUILD_BOUND"]


def test_an_unknown_candidate_gets_no_revision(studio: Studio) -> None:
    body = {**studio.evaluation_body(), "candidate_id": "candidate-2"}

    studio.refused("sfx.evaluate_run", scenario_id=SCENARIO, acceptance_truth=studio.truth(), **body)

    assert _history(studio, "candidate-2") == ()
    assert _phases(studio) == ["BUILD_BOUND"]


def test_a_package_changed_after_delivery_neither_passes_nor_runs(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    studio.walk_to("BUILT")
    agent = next(studio.generated.rglob("*_agent.py"))
    agent.write_bytes(agent.read_bytes() + b"\n# changed after delivery\n")

    record = studio.on("sfx.check_safety", job_id=studio.job_id())
    code = studio.refused("sfx.run_sandbox", scenario_id=SCENARIO, **studio.sandbox_body("run-1"))

    failed = [result for result in record["report"]["results"] if result["status"] != "PASSED"]
    assert [(result["gate"], [finding["code"] for finding in result["findings"]]) for result in failed] == [
        ("write_confinement", ["sfx.safety.confinement.digest_mismatch"])
    ]
    assert code == "sfx.execution.tree_digest"
