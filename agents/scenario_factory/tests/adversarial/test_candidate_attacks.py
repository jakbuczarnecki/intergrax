# © Artur Czarnecki. All rights reserved.

"""Attacks on the champion through foreign records, replay and late metrics (SFS-W2-10)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agents.scenario_factory.candidates import CandidateDeclarationError, MetricDeclaration
from agents.scenario_factory.persistence import SfxArtifactStore, SfxConflict, SfxScope, SfxScopeViolation
from agents.scenario_factory.tests.candidates import support as k

pytestmark = pytest.mark.integration

_A = "candidate-a"
_B = "candidate-b"


def _records(world: k.Candidates) -> SfxArtifactStore:
    return world.world.service._records  # pyright: ignore[reportPrivateUsage]


def _evaluated_before_the_iteration_says_so(world: k.Candidates) -> str:
    """Record the evaluation report while no iteration revision names its verdict yet."""
    world.add(_A, 1, phase="PLAN")
    tree = k.tree_of(_A)
    result = world.world.service.evaluate(
        k.SCOPE,
        world.world.request(
            candidate_id=_A, evaluated_at=k.EVALUATED_AT, engineering_output=k.evaluation.engineering_output(tree)
        ),
        world.world.run(run_id="run-early", package_tree_digest=tree),
    )
    world.judged(k.safety(_A))
    return result.verdict_ref


def _name_the_verdict(world: k.Candidates, verdict_ref: str) -> None:
    world.add(
        _A,
        2,
        phase="EVALUATED",
        engineering_job_id="job-a",
        handoff_request_ref="handoff-a",
        verdict_ref=verdict_ref,
        cost_counters=k.counters(100, 1000),
    )


@pytest.mark.parametrize(
    "scope",
    [SfxScope("tenant-other", k.SCOPE.workspace_id), SfxScope(k.SCOPE.tenant_id, "ws-other")],
    ids=["tenant", "workspace"],
)
def test_a_passing_safety_report_of_another_scope_wins_nothing(tmp_path: Path, scope: SfxScope) -> None:
    world = k.candidates(tmp_path)
    world.declare()
    world.evaluate(_A, counters=k.counters(100, 1000))
    _records(world).open_scenario(
        scope, work_item_id=world.work_item_id, principal_id="user-attacker", at=datetime.now(UTC)
    )
    world.gates.record(
        scope,
        k.safety(_A),
        package_tree_digest=k.tree_of(_A),
        scenario_id=k.SCENARIO,
        work_item_id=world.work_item_id,
        created_by=k.PRINCIPAL,
        created_at=k.COMPARED_AT,
    )
    outcome = world.compare("cmp-1")
    assert outcome.report.champion_after is None
    assert world.mission().champion_candidate_id is None


def test_replaying_an_old_comparison_does_not_restore_the_old_champion(tmp_path: Path) -> None:
    world = k.candidates(tmp_path)
    world.declare()
    world.evaluate(_A, counters=k.counters(100, 1500))
    world.judged(k.safety(_A))
    old = world.request("cmp-1")
    world.service.compare(k.SCOPE, old)
    world.evaluate(_B, counters=k.counters(100, 500))
    world.judged(k.safety(_B))
    world.compare("cmp-2")
    assert world.mission().champion_candidate_id == _B
    with pytest.raises(SfxConflict):
        world.service.compare(k.SCOPE, old)
    assert world.mission().champion_candidate_id == _B


def test_metrics_are_not_declared_once_an_evaluation_report_exists(tmp_path: Path) -> None:
    """``declared_at`` is the caller's; a backdated one must not open the window again."""
    world = k.candidates(tmp_path)
    verdict_ref = _evaluated_before_the_iteration_says_so(world)
    with pytest.raises(CandidateDeclarationError):
        world.declare()
        _name_the_verdict(world, verdict_ref)
        world.compare("cmp-1")
    assert world.mission().champion_candidate_id is None


def test_an_evaluation_recorded_while_metrics_are_declared_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The evaluation lands between the first check and the confirmation."""
    world = k.candidates(tmp_path)
    store = _records(world)
    write = store.append_envelope
    raced: list[str] = []

    def write_then_evaluate(scope: SfxScope, record: Any) -> None:
        write(scope, record)
        if isinstance(record, MetricDeclaration) and not raced:
            raced.append(_evaluated_before_the_iteration_says_so(world))

    monkeypatch.setattr(store, "append_envelope", write_then_evaluate)
    for _ in ("first call", "retry"):
        with pytest.raises(CandidateDeclarationError):
            world.declare()
    assert raced


def test_a_backdated_declaration_appended_past_the_service_is_not_compared(tmp_path: Path) -> None:
    """The declaration rules hold for the record, not only for ``declare_metrics``."""
    honest = k.candidates(tmp_path / "template")
    template = honest.declare()

    world = k.candidates(tmp_path / "attacked")
    world.evaluate(_A, counters=k.counters(100, 1000))
    world.judged(k.safety(_A))
    with pytest.raises((CandidateDeclarationError, SfxScopeViolation)):
        _records(world).append(k.SCOPE, template)
        world.declaration = template
        world.compare("cmp-1")
    assert world.mission().champion_candidate_id is None
