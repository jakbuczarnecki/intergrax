# © Artur Czarnecki. All rights reserved.

"""What the composed Studio records for the metrics, read through the API door."""

from __future__ import annotations

from pathlib import Path

from agents.scenario_factory.services.lifecycle_read import LifecycleQuery

from scenario_studio_application.tests.serving.lifecycle_support import (
    MISSION_ID,
    TENANT,
    WORKSPACE,
    Studio,
)

_UNKNOWN_STEP = "mission-step:no-such-mission"


def test_every_validation_attempt_is_read_with_the_lifecycle(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    studio.open()
    studio.discover()
    code = studio.refused(
        "sfx.store_specification",
        scenario_id="ref1",
        scenario_slug="invoice_validation",
        edits={"authority_level_requested": "L9"},
    )
    stored = studio.specify()

    query = LifecycleQuery.sealed(tenant_id=TENANT, workspace_id=WORKSPACE, scenario_id="ref1")
    stream = studio.ok("sfx.lifecycle_read", **query.model_dump(mode="json"))

    assert code == "sfx.specification.invalid"
    first, second = stream["specification_validations"]
    assert (first["result"], first["specification_digest"]) == ("INVALID", None)
    assert first["findings"]
    assert (second["result"], second["specification_digest"]) == ("VALID", stored["canonical_digest"])
    # The refused draft is not a specification version.
    assert first["specification_version"] == second["specification_version"] == stored["version"]
    assert [event["to"] for event in stream["events"]] == studio.states()


def test_the_same_mission_and_test_plan_again_return_the_stored_ones(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    studio.open()
    studio.discover()
    studio.specify()
    body = {"mission_id": MISSION_ID, "execution_mode": "MANUAL", "acceptance_truth": studio.truth()}
    first = studio.on("sfx.store_mission", **body)
    assert studio.on("sfx.store_mission", **body) == first
    assert studio.refused("sfx.store_mission", scenario_id="ref1", **{**body, "execution_mode": "ASSISTED"})
    studio.intake_fixture()
    studio.design()
    studio.approve()
    plan = studio.plan()
    assert studio.plan() == plan


def test_a_mission_step_is_refused_because_autonomy_is_not_activated(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    studio.open()
    studio.discover()
    studio.specify()
    studio.mission()

    assert studio.refused("sfx.run_job", scenario_id="ref1", job_id=f"mission-step:{MISSION_ID}") == (
        "sfx.mission.not_activated"
    )
    assert studio.refused("sfx.run_job", scenario_id="ref1", job_id=_UNKNOWN_STEP) == "sfx.mission.unknown"
