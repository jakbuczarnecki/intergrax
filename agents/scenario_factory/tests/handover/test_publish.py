# © Artur Czarnecki. All rights reserved.

"""SFP-S16-04: what a source may publish; proof level and simulated travel unchanged (HP-2, HP-6, HP-9)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agents.scenario_factory import contracts as c
from agents.scenario_factory.handover import HandoverRefused, ResultReceipt, ScenarioResult
from agents.scenario_factory.persistence import SfxPersistenceError, sfx_artifact_id
from agents.scenario_factory.proof_level import ProofLevelRefused
from agents.scenario_factory.tests.handover.support import Handover, linked
from agents.scenario_factory.tests.ref1_fixtures import build
from agents.scenario_factory.tests.register.support import SCOPE, World

pytestmark = pytest.mark.unit


def _refused(handover: Handover, code: str, **changes: Any) -> None:
    with pytest.raises(HandoverRefused) as refused:
        handover.publish(**changes)
    assert refused.value.code == code


def _evidence(handover: Handover, scenario_id: str) -> c.ArtifactVersionRef:
    artifact_id = sfx_artifact_id(scenario_id, "run-report", "evidence")
    record = build(c.ScenarioRunReport, **handover.world._envelope(SCOPE, scenario_id, artifact_id))
    assert isinstance(record, c.SfxArtifactRecord)
    return handover.world.put(SCOPE, record).artifact_ref()


def test_a_repeated_publication_adds_no_version_and_a_change_names_what_it_replaces(world: World) -> None:
    handover = linked(world)
    first = handover.publish()

    assert handover.publish() == first
    _refused(handover, "sfx.handover.result_conflict", body=b"other")
    assert handover.publish(body=b"other", replaces_version=1).version == 2


def test_only_a_declared_result_is_published(world: World) -> None:
    handover = linked(world)
    with pytest.raises(HandoverRefused) as refused:
        handover.publisher.publish(
            SCOPE,
            "scn-a",
            "unknown",
            "order-1",
            body=b"x",
            media_type="text/plain",
            data_origin="SYNTHETIC",
            simulated=True,
            published_by=c.PrincipalRef(principal_id="r", actor_kind="SYSTEM"),
        )
    assert refused.value.code == "sfx.handover.not_offered"


def test_a_proof_level_needs_its_evidence(world: World) -> None:
    handover = linked(world)

    with pytest.raises(ProofLevelRefused):
        handover.publish(proof_level="TECHNICAL")


def test_a_derived_result_cannot_be_higher_than_what_it_was_made_from(world: World) -> None:
    handover = linked(world, "scn-a", "scn-b", "scn-c")
    handover.publish()
    handover.take()

    _refused(handover, "sfx.handover.run_missing", source="scn-b")
    evidence = (_evidence(handover, "scn-b"),)
    _refused(
        handover,
        "sfx.handover.above_upstream",
        source="scn-b",
        run_id="run-1",
        proof_level="TECHNICAL",
        evidence=evidence,
    )


def test_a_proof_level_travels_unchanged_and_stays_simulated(world: World) -> None:
    handover = linked(world, "scn-a", "scn-b", "scn-c")
    handover.publish(proof_level="TECHNICAL", evidence=(_evidence(handover, "scn-a"),))

    result, _ = handover.take()

    assert (result.proof_level, result.simulated) == ("TECHNICAL", True)
    derived = handover.publish(
        "scn-b", run_id="run-1", proof_level="TECHNICAL", evidence=(_evidence(handover, "scn-b"),)
    )
    assert derived.proof_level == "TECHNICAL"


def test_an_approval_of_one_scenario_never_counts_in_another(world: World) -> None:
    handover = linked(world)
    evidence = _evidence(handover, "scn-a")
    handover.publish()
    before = world.records.workspace_artifact_ids(SCOPE)

    result, _ = handover.take()

    added = set(world.records.workspace_artifact_ids(SCOPE)) - set(before)
    assert [key.split(":")[2] for key in added] == ["result-receipt"]
    for ref in (evidence, result.artifact_ref()):
        with pytest.raises(SfxPersistenceError):
            world.records.require_reference(SCOPE, "scn-b", ref)


def test_simulated_stays_simulated_through_the_chain(world: World) -> None:
    handover = linked(world, "scn-a", "scn-b", "scn-c")
    handover.publish(data_origin="SYNTHETIC", simulated=False)
    handover.take()

    derived = handover.publish("scn-b", run_id="run-1", simulated=False, data_origin="SYNTHETIC")

    assert derived.simulated
    assert [ref.version for ref in derived.upstream] == [1]


def test_the_records_have_no_place_for_an_approval_a_right_or_a_credential(world: World) -> None:
    handover = linked(world)
    published = dict(handover.publish())
    published.pop("canonical_digest")

    for model in (ScenarioResult, ResultReceipt):
        fields = set(model.model_fields)
        assert not [name for name in fields if any(word in name for word in ("approv", "grant", "secret", "right"))]
    with pytest.raises(ValidationError):
        ScenarioResult.sealed(**published, decision_binding_ref="binding-approval")
