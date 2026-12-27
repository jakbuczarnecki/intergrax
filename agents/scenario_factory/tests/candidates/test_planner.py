# © Artur Czarnecki. All rights reserved.

"""The planner is a projection of recorded evaluations without any effect."""

from __future__ import annotations

from pathlib import Path

from agents.scenario_factory.candidates import CandidatePlan
from agents.scenario_factory.tests.candidates import support as s


def _plan(world: s.Candidates, limit: int = 5) -> CandidatePlan:
    return world.planner.plan(s.SCOPE, s.SCENARIO, s.MISSION_ID, work_item_id=world.work_item_id, limit=limit)


def _snapshot(world: s.Candidates) -> tuple[object, ...]:
    records = world.service._records  # pyright: ignore[reportPrivateUsage]
    ids = records.artifact_ids(s.SCOPE, world.work_item_id)
    return tuple(sorted((name, records.current_version_number(s.SCOPE, name)) for name in ids))


def test_one_proposal_per_failed_criterion_of_the_base(tmp_path: Path) -> None:
    world = s.candidates(tmp_path)
    world.evaluate("candidate-1", failing=("REF1-O-02:oracle", "REF1-O-06:oracle"))

    plan = _plan(world)

    assert plan.base_candidate_id == "candidate-1"
    assert [(item.criterion_id, item.target_test_ids) for item in plan.proposals] == [
        ("REF1-O-02", ("REF1-O-02:oracle",)),
        ("REF1-O-06", ("REF1-O-06:oracle",)),
    ]
    assert len(_plan(world, limit=1).proposals) == 1


def test_planner_has_no_side_effects_and_is_reproducible(tmp_path: Path) -> None:
    world = s.candidates(tmp_path)
    world.evaluate("candidate-1", failing=("REF1-O-02:oracle",))
    before = _snapshot(world)

    assert _plan(world) == _plan(world)
    assert _snapshot(world) == before


def test_recorded_hypothesis_is_not_proposed_again(tmp_path: Path) -> None:
    world = s.candidates(tmp_path)
    world.evaluate("candidate-1", failing=("REF1-O-02:oracle",))
    proposal = _plan(world).proposals[0]
    world.add(
        proposal.candidate_id,
        1,
        phase="PLAN",
        improvement_hypothesis=proposal.improvement_hypothesis,
    )

    assert _plan(world).proposals == ()


def test_nothing_recorded_means_nothing_proposed(tmp_path: Path) -> None:
    plan = _plan(s.candidates(tmp_path))
    assert (plan.base_candidate_id, plan.proposals) == (None, ())
