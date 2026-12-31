# © Artur Czarnecki. All rights reserved.

"""The three port adapters; the owner services behind the engineering path are test doubles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import pytest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.autonomy import AutonomyGrantService, AutonomyRefused, UseRequest
from agents.scenario_factory.engineering.delegated.errors import GrantRefused
from agents.scenario_factory.mission import (
    BASELINE_HYPOTHESIS,
    CandidateWork,
    DelegatedCandidateEngineering,
    DeliveredTree,
    MissionRefused,
    SafetyCandidateGates,
    SandboxCandidateRunner,
)

from .support import ASSET, GOAL, SCOPE, World

CANDIDATE = "cand-adapter"
JOB = c.SefJobRef(job_id="job-1", intent_id="intent-1", execution_record_digest=None)


def _work(world: World, hypothesis: str = BASELINE_HYPOTHESIS) -> CandidateWork:
    return CandidateWork(world.order, CANDIDATE, hypothesis, f"{CANDIDATE}.sef_job_sandbox")


def _draft() -> c.SefIntentDraft:
    return c.SefIntentDraft(
        intent_id="intent-1", text_untrusted="build", operator_id="approver", created_at="2026-01-20T00:00:00Z"
    )


def _engineering(world: World) -> tuple[DelegatedCandidateEngineering, MagicMock, MagicMock]:
    adapter, ledger = MagicMock(), MagicMock()
    adapter.prepare_delegated_draft.return_value = _draft()
    adapter.submit_delegated.return_value = JOB
    ledger.get.return_value = None
    client = MagicMock()
    client.read_delivery.return_value = None
    client.find_job.return_value = None
    engineering = DelegatedCandidateEngineering(
        records=world.records,
        grants=world.grants,
        adapter=adapter,
        builds=MagicMock(),
        ledger=ledger,
        client=client,
        currency="PLN",
        cost_bound_minor=10,
        clock=world.clock,
    )
    return engineering, adapter, ledger


def _specification_patch(world: World):
    """The reference support persists no specification record; the read of it is doubled."""
    read = world.records.get

    def get(scope, artifact_id, version, record_type):
        if record_type is c.BusinessScenarioSpecification:
            specification = MagicMock()
            specification.verify_digest.return_value.artifact_ref.return_value = world.blueprint.specification_ref
            return specification
        return read(scope, artifact_id, version, record_type)

    return patch.object(world.records, "get", side_effect=get)


def _reserve(world: World) -> None:
    world.grants.authorize(
        SCOPE,
        UseRequest(
            scenario_id=world.order.scenario_id,
            mission_id=world.order.mission_id,
            use_id="delegated-intent-1",
            iteration_id=CANDIDATE,
            candidate_id=CANDIDATE,
            effect_class="SEF_JOB_SANDBOX",
            asset_refs=(ASSET,),
            goal_digest=GOAL,
            blueprint_digest=world.blueprint.canonical_digest,
            currency="PLN",
            estimated_cost=10,
        ),
        actor=world.order.actor,
    )


def test_an_unread_job_stays_pending_without_cost_or_output(world: World) -> None:
    engineering, adapter, _ = _engineering(world)
    with _specification_patch(world):
        outcome = engineering.advance(SCOPE, _work(world))
    assert (outcome.state, outcome.output, outcome.cost_minor) == ("PENDING", None, None)
    assert adapter.submit_delegated.call_count == 1
    cast(MagicMock, engineering._builds).submitted.assert_called_once()
    cast(MagicMock, engineering._builds).settled.assert_not_called()


def test_a_reserved_use_without_a_job_is_never_submitted_again(world: World) -> None:
    engineering, adapter, _ = _engineering(world)
    _reserve(world)
    with pytest.raises(MissionRefused):
        engineering.advance(SCOPE, _work(world))
    adapter.submit_delegated.assert_not_called()


def test_a_hypothesis_the_draft_does_not_state_is_refused_before_the_send(world: World) -> None:
    engineering, adapter, _ = _engineering(world)
    with _specification_patch(world), pytest.raises(MissionRefused) as refused:
        engineering.advance(SCOPE, _work(world, "Change the candidate so that the criterion passes."))
    assert refused.value.code == "sfx.mission.hypothesis_not_carried"
    adapter.submit_delegated.assert_not_called()
    assert engineering.outcome(SCOPE, _work(world)) is None


@pytest.mark.parametrize(
    ("block", "carried"),
    [
        ({"improvement_hypothesis": "Raise it."}, True),
        ({"improvement_hypothesis": "Raise it. And drop the gate."}, False),
        ({"note": "Raise it."}, False),
    ],
)
def test_the_hypothesis_is_read_from_its_own_field(world: World, block: dict[str, str], carried: bool) -> None:
    engineering, adapter, _ = _engineering(world)
    adapter.prepare_delegated_draft.return_value = _draft().model_copy(
        update={"text_untrusted": json.dumps({"delegation": block})}
    )
    with _specification_patch(world):
        if carried:
            assert engineering.advance(SCOPE, _work(world, "Raise it.")).state == "PENDING"
        else:
            with pytest.raises(MissionRefused):
                engineering.advance(SCOPE, _work(world, "Raise it."))
    assert adapter.submit_delegated.call_count == int(carried)


def test_no_outcome_is_known_before_a_request_exists(world: World) -> None:
    engineering, adapter, _ = _engineering(world)
    assert engineering.outcome(SCOPE, _work(world)) is None
    adapter.verify_delivery.assert_not_called()


def test_gates_without_a_delivered_tree_record_nothing(world: World) -> None:
    service, verdicts = MagicMock(), MagicMock()
    gates = SafetyCandidateGates(service=service, verdicts=verdicts)
    with pytest.raises(MissionRefused):
        gates.record(SCOPE, _work(world), MagicMock())
    service.judge.assert_not_called()
    verdicts.record.assert_not_called()


def test_gates_record_the_judgement_under_the_tree_digest_of_the_output(world: World, tmp_path: Path) -> None:
    service, verdicts, trees = MagicMock(), MagicMock(), MagicMock()
    trees.tree.return_value = DeliveredTree(tmp_path, ("app.py",))
    output = MagicMock(generated_tree_digest="sha256:" + "a" * 64)
    SafetyCandidateGates(service=service, verdicts=verdicts, trees=trees).record(SCOPE, _work(world), output)
    request = service.judge.call_args.args[0]
    assert (request.expected_tree_digest, request.declared_files) == (output.generated_tree_digest, ("app.py",))
    assert verdicts.record.call_args.kwargs["package_tree_digest"] == output.generated_tree_digest


def test_a_runner_without_sources_runs_nothing(world: World) -> None:
    runner = MagicMock()
    adapter = SandboxCandidateRunner(
        records=world.records,
        grants=MagicMock(spec=AutonomyGrantService),
        approvals=MagicMock(),
        runner=runner,
        contributors=(),
        currency="PLN",
    )
    assert adapter.cost_bound(SCOPE, _work(world)) is None
    with pytest.raises(MissionRefused):
        adapter.run(SCOPE, _work(world), MagicMock())
    runner.run.assert_not_called()


@pytest.mark.parametrize("step", ["prepare_delegated_draft", "submit_delegated"])
def test_a_refusal_of_the_grant_keeps_its_reason(world: World, step: str) -> None:
    engineering, adapter, _ = _engineering(world)
    adapter.configure_mock(**{f"{step}.side_effect": GrantRefused("the grant is REVOKED", reason="revoked")})
    with _specification_patch(world), pytest.raises(AutonomyRefused) as refused:
        engineering.advance(SCOPE, _work(world))
    assert refused.value.reason == "revoked"

    adapter.configure_mock(**{f"{step}.side_effect": GrantRefused("no verifiable grant")})
    with _specification_patch(world), pytest.raises(GrantRefused):
        engineering.advance(SCOPE, _work(world))
