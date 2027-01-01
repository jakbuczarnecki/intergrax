# © Artur Czarnecki. All rights reserved.

"""The scenario lifecycle moves with the product operations (SFX-CON-14, OD-SFX-17, OD-SFX-18).

The composition and its named test doubles are in ``lifecycle_support``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.persistence import LifecycleStore
from agents.scenario_factory.services.certification import UNSTATED_CHECKS
from agents.scenario_factory.tests.blueprint.support import proposal
from intergrax.contracts.decision_record import DecisionProposalRef
from pydantic import TypeAdapter

from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.serving.lifecycle_support import (
    APPROVER,
    OPERATOR,
    SCENARIO,
    SCOPE,
    TENANT,
    WORKSPACE,
    Studio,
)
from scenario_studio_application.tests.support import API_KEY

pytestmark = pytest.mark.unit

WALK = [
    "DRAFT",
    "DISCOVERED",
    "SPECIFIED",
    "BLUEPRINTED",
    "APPROVED",
    "BUILDING",
    "BUILT",
    "SANDBOX_TESTED",
    "SANDBOX_CERTIFIED",
    "ADMISSION_DOSSIER_READY",
]


class _Interrupted(RuntimeError):
    """Test double of a process that dies before the lifecycle record is written."""


def _interrupt_next_append(monkeypatch: pytest.MonkeyPatch, to: str) -> None:
    append = LifecycleStore.append
    pending = [to]

    def interrupted(self: LifecycleStore, scope: Any, record: Any) -> None:
        if pending and record.to == pending[0]:
            pending.clear()
            raise _Interrupted(to)
        append(self, scope, record)

    monkeypatch.setattr(LifecycleStore, "append", interrupted)


@pytest.fixture
def studio(tmp_path: Path) -> Studio:
    return Studio(tmp_path)


def test_the_operations_move_the_scenario_to_the_admission_dossier(studio: Studio) -> None:
    studio.walk_to("ADMISSION_DOSSIER_READY")

    assert studio.states() == WALK


def test_a_certified_scenario_is_listed_cloned_and_retired_over_the_door(studio: Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")
    tested = studio.record_qualification()
    listing = {"title": "Invoice check", "summary": "Sandbox only", "tags": ["finance"]}
    scope = {"schema_version": "sfx.catalog_list_package_request.v1", "scenario_id": SCENARIO}

    def reference(record: dict[str, Any]) -> dict[str, Any]:
        members = {name: record[name] for name in ("artifact_id", "version", "canonical_digest")}
        return {**members, "schema_id": record["schema_version"]}

    code = studio.refused("sfx.catalog_list_package", **scope, **listing, qualification_record_ref=reference(tested))
    assert code == "sfx.catalog.not_certified"

    certified = studio.certify()
    entry = studio.ok("sfx.catalog_list_package", **scope, **listing, qualification_record_ref=reference(certified))
    package = {"package_id": entry["package_id"], "package_version": entry["package_version"]}
    clone = studio.ok(
        "sfx.scenario_clone",
        **{"schema_version": "sfx.scenario_clone_request.v1", "scenario_id": "invoice_copy"},
        **{"work_item_id": "work-item-copy", "door": "STUDIO"},
        **package,
    )
    change = {"state": "retired", "reason": "Replaced", "replacement_package_id": None}
    retired = studio.ok("sfx.catalog_set_state", schema_version="sfx.catalog_set_state_request.v1", **package, **change)
    listing = {"schema_version": "sfx.catalog_list_request.v1", "tag": None}
    listed = studio.ok("sfx.catalog_list", include_retired=False, **listing)
    everything = studio.ok("sfx.catalog_list", include_retired=True, **listing)

    assert entry["certification_scope"] == "SANDBOX_ONLY"
    assert entry["qualification_record_ref"] == reference(certified)
    assert clone["scenario_id"] == "invoice_copy"
    assert (retired["version"], retired["listing_state"]) == (2, "retired")
    assert listed["entries"] == []
    assert [item["listing_state"] for item in everything["entries"]] == ["retired"]
    assert studio.state() == "SANDBOX_CERTIFIED"


def test_a_skipped_state_is_refused_and_nothing_moves(studio: Studio) -> None:
    studio.walk_to("BUILT")
    studio.sandbox()

    code = studio.refused(
        "sfx.record_qualification",
        scenario_id=SCENARIO,
        checks=[{"check_id": "HO-1", "status": "PASS", "evidence_ref": None}],
        verdict="PASS",
        limitations=[],
        **studio.evaluation_body(),
    )

    assert code == "sfx.lifecycle.transition_rejected"
    assert studio.states() == WALK[:7]


def test_a_specification_waits_for_a_finished_discovery(studio: Studio) -> None:
    studio.walk_to("DRAFT")
    studio.on("sfx.discovery_turn", action="START")

    code = studio.refused("sfx.store_specification", scenario_id=SCENARIO, scenario_slug="invoice_validation")

    assert code == "sfx.lifecycle.transition_rejected"


def test_the_author_of_the_blueprint_does_not_approve_it(studio: Studio) -> None:
    studio.walk_to("BLUEPRINTED")

    code = studio.refused("sfx.approve_blueprint", OPERATOR, scenario_id=SCENARIO, **studio.approval_body())

    assert code == "sfx.approval.self_approval"
    assert studio.state() == "BLUEPRINTED"


def test_the_decision_of_another_blueprint_approves_nothing(studio: Studio) -> None:
    studio.walk_to("BLUEPRINTED")
    foreign = TypeAdapter(DecisionProposalRef).dump_python(proposal(TENANT), mode="json")
    body = studio.approval_body() | {"decision_proposal": foreign}

    code = studio.refused("sfx.approve_blueprint", APPROVER, scenario_id=SCENARIO, **body)

    assert code == "sfx.approval.decision_mismatch"
    assert studio.state() == "BLUEPRINTED"
    assert studio.human_records.summarize_queue(TENANT) == {}


def test_the_implementer_does_not_certify_the_build(studio: Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")
    studio.record_qualification()

    code = studio.refused("sfx.certify_sandbox", OPERATOR, scenario_id=SCENARIO, **studio.certification_body())

    assert code == "sfx.policy.self_certification"
    assert studio.state() == "SANDBOX_TESTED"


def test_a_check_nobody_stated_is_a_named_limitation_up_to_the_dossier(studio: Studio) -> None:
    """One stated check is no proof of the others: the certifier and the dossier reader see which ones."""
    studio.walk_to("ADMISSION_DOSSIER_READY")

    [unstated] = [text for text in studio.qualification["limitations"] if text.startswith(UNSTATED_CHECKS)]

    assert "HO-1," not in unstated
    assert "HO-2, " in unstated and "NO_SELF_ESCALATION." in unstated
    assert unstated in studio.certified["limitations"]
    assert unstated in studio.assembly["dossier"]["known_limitations"]


def test_a_failed_evaluation_is_never_recorded_as_a_pass(studio: Studio) -> None:
    studio.walk_to("BUILT")
    studio.answer = "REJECTED"
    studio.sandbox()
    studio.seed_candidate()
    studio.evaluate()

    code = studio.refused(
        "sfx.record_qualification",
        scenario_id=SCENARIO,
        checks=[{"check_id": "HO-1", "status": "PASS", "evidence_ref": None}],
        verdict="PASS",
        limitations=[],
        **studio.evaluation_body(),
    )

    assert code == "sfx.policy.verdict_contradicts_evidence"
    assert studio.state() == "SANDBOX_TESTED"


@pytest.mark.parametrize("operation_id", ["sfx.approve_blueprint", "sfx.record_qualification", "sfx.certify_sandbox"])
def test_an_api_key_decides_nothing(studio: Studio, operation_id: str) -> None:
    response = studio.client.post(
        route_path(operation_id), content="{}", params={"level": "L2"}, headers={"X-Api-Key": API_KEY}
    )

    assert response.json()["sfx.error"]["code"] == "sfx.policy.authority_exceeded"


def test_a_foreign_workspace_and_an_observer_move_nothing(studio: Studio) -> None:
    studio.walk_to("BLUEPRINTED")
    body = {"scenario_id": SCENARIO, **studio.approval_body()}

    foreign = studio.refused("sfx.approve_blueprint", APPROVER, **body, workspace_id=f"{WORKSPACE}-b")
    observer = studio.refused("sfx.approve_blueprint", "user-observer", **body)

    assert foreign == "sfx.policy.not_a_workspace_member"
    assert observer == "sfx.policy.read_only_member"
    assert studio.state() == "BLUEPRINTED"


def test_a_repeated_opening_finishes_the_interrupted_one(studio: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    _interrupt_next_append(monkeypatch, "DRAFT")
    with pytest.raises(_Interrupted):
        studio.open()
    assert LifecycleStore(studio.records).current(SCOPE, SCENARIO) is None

    studio.open()

    assert studio.states() == ["DRAFT"]


@pytest.mark.parametrize("repeat", ["submit", "run_job"])
def test_an_interrupted_submission_is_recorded_once(
    studio: Studio, monkeypatch: pytest.MonkeyPatch, repeat: str
) -> None:
    studio.walk_to("APPROVED")
    studio.plan()
    _interrupt_next_append(monkeypatch, "BUILDING")
    with pytest.raises(_Interrupted):
        studio.submit()
    assert studio.state() == "APPROVED"

    studio.submit()
    if repeat == "run_job":
        studio.run_job()
        studio.run_job()
    else:
        studio.submit()

    assert studio.states() == WALK[: 7 if repeat == "run_job" else 6]


def test_a_repeated_certification_adds_no_second_transition(studio: Studio) -> None:
    studio.walk_to("SANDBOX_CERTIFIED")

    studio.certify()

    assert studio.states() == WALK[:9]


def test_a_failed_job_returns_to_the_approval_and_is_submitted_again(studio: Studio) -> None:
    studio.walk_to("APPROVED")
    studio.plan()
    studio.sef.failures.append(RuntimeError("delivery failed"))
    studio.submit()
    studio.run_job()
    assert studio.state() == "APPROVED"

    studio.submit("handoff-2")
    studio.run_job()

    assert studio.states() == [*WALK[:6], "APPROVED", "BUILDING", "BUILT"]


def test_an_improvement_returns_a_tested_scenario_to_a_new_blueprint(studio: Studio) -> None:
    studio.walk_to("SANDBOX_TESTED")

    studio.design(role="matches and explains")
    studio.approve()

    assert studio.states() == [*WALK[:8], "BLUEPRINTED", "APPROVED"]
    assert studio.blueprint["version"] == 2


def test_the_same_specification_and_design_again_add_nothing(studio: Studio) -> None:
    studio.walk_to("APPROVED")
    specification, blueprint = studio.specification, studio.blueprint
    before = studio.stored()

    assert studio.specify() == specification
    assert studio.design() == blueprint

    assert studio.stored() == before
    assert studio.states()[-1] == "APPROVED"


def test_the_same_design_by_another_person_is_a_new_version(studio: Studio) -> None:
    studio.walk_to("BLUEPRINTED")

    status, result = studio.post("sfx.store_blueprint", APPROVER, scenario_id=SCENARIO, **studio.design_body())

    assert status == 200, result
    assert result["record"]["version"] == 2


@pytest.mark.parametrize("operation_id", ["sfx.store_specification", "sfx.store_blueprint"])
def test_a_design_step_cut_short_before_the_lifecycle_is_completed_by_the_same_request(
    studio: Studio, monkeypatch: pytest.MonkeyPatch, operation_id: str
) -> None:
    from agents.scenario_factory.persistence import LifecycleStore, SfxConflict

    repeat = {"sfx.store_specification": studio.specify, "sfx.store_blueprint": studio.design}[operation_id]
    studio.walk_to("DISCOVERED" if operation_id == "sfx.store_specification" else "SPECIFIED")
    states = studio.states()

    def interrupted(*_: object) -> None:
        raise SfxConflict("the lifecycle write fails")

    with monkeypatch.context() as broken:
        broken.setattr(LifecycleStore, "append", interrupted)
        with pytest.raises(AssertionError):
            repeat()
    assert studio.states() == states

    assert repeat()["version"] == 1
    assert len(studio.states()) == len(states) + 1


def test_the_same_intake_again_adds_no_version(studio: Studio) -> None:
    studio.walk_to("SPECIFIED")
    studio.mission()
    before = studio.stored()

    studio.intake_fixture()

    assert studio.stored() == before


def test_a_candidate_iteration_is_recorded_from_the_stored_records_once(studio: Studio) -> None:
    studio.walk_to("BUILT")

    first = studio.seed_candidate()
    second = studio.seed_candidate()

    assert first == second
    assert first["candidate_revision"] == 1
    assert first["goal_digest"] == studio.blueprint["specification_ref"]["canonical_digest"]


@pytest.mark.parametrize(
    ("user", "extra", "code"),
    [
        (OPERATOR, {"workspace_id": f"{WORKSPACE}-b"}, "sfx.policy.not_a_workspace_member"),
        ("user-observer", {}, "sfx.policy.read_only_member"),
        (OPERATOR, {"scenario_id": "scn-other"}, "sfx.persistence.not_found"),
    ],
)
def test_a_foreign_caller_and_another_scenario_record_no_iteration(
    studio: Studio, user: str, extra: dict[str, str], code: str
) -> None:
    studio.walk_to("BUILT")

    refused = studio.refused(
        "sfx.record_iteration", user, **{"scenario_id": SCENARIO, **studio.iteration_body(), **extra}
    )

    assert refused == code


def test_a_superseded_blueprint_takes_no_integration_plan(studio: Studio) -> None:
    studio.walk_to("BLUEPRINTED")
    stale = studio.integration_body()
    studio.design(role="matches and explains")

    code = studio.refused("sfx.store_integration_plan", scenario_id=SCENARIO, **stale)

    assert code == "sfx.persistence.conflict"


def test_a_repeated_integration_plan_adds_no_version(studio: Studio) -> None:
    studio.walk_to("BLUEPRINTED")

    assert studio.seed_integration_plan() == studio.seed_integration_plan()


def test_a_specification_made_from_an_older_version_replaces_nothing(studio: Studio) -> None:
    studio.walk_to("SPECIFIED")
    first = studio.specification["version"]
    edits = {"authority_level_requested": "L2", "title": "The title another person gave"}
    body = {"scenario_slug": "invoice_validation", "edits": edits, "expected_version": first}
    studio.on("sfx.store_specification", **body)
    before = studio.stored()

    late = {**body, "edits": {**edits, "title": "The title of the late one"}}
    unfinished = {**body, "edits": {**edits, "title": ""}}

    assert studio.refused("sfx.store_specification", scenario_id=SCENARIO, **late) == "sfx.persistence.conflict"
    assert studio.refused("sfx.store_specification", scenario_id=SCENARIO, **unfinished) != ""
    assert studio.stored() == before
    # The same change again, after a lost answer, is answered and not refused.
    assert studio.on("sfx.store_specification", **body)["version"] == first + 1


def test_a_specification_takes_in_no_interview_the_caller_has_not_seen(studio: Studio) -> None:
    studio.walk_to("SPECIFIED")
    seen = studio.specification["discovery_record_ref"]["version"]
    newer = studio.on("sfx.edit_discovery", set_facts={"group:actors": "Another person adds this"})["discovery"][
        "version"
    ]
    before = studio.stored()
    edits = {"authority_level_requested": "L2", "title": "The title of the late one"}
    body = {"scenario_slug": "invoice_validation", "edits": edits}

    code = studio.refused("sfx.store_specification", scenario_id=SCENARIO, **body, discovery_version=seen)

    assert newer > seen
    assert code == "sfx.persistence.conflict"
    assert studio.stored() == before
    stored = studio.on("sfx.store_specification", **body, discovery_version=newer)
    assert stored["discovery_record_ref"]["version"] == newer


def test_a_design_made_from_an_older_version_replaces_nothing(studio: Studio) -> None:
    studio.walk_to("SPECIFIED")
    body = studio.design_body()
    specified = studio.specification["version"]
    first = studio.on("sfx.store_blueprint", **body, expected_version=0, specification_version=specified)
    before = studio.stored()
    body["agents"][0]["role"] = "matches and explains"

    late = studio.refused("sfx.store_blueprint", scenario_id=SCENARIO, **body, expected_version=0)
    other = studio.refused("sfx.store_blueprint", scenario_id=SCENARIO, **body, specification_version=specified + 1)

    assert (late, other) == ("sfx.persistence.conflict", "sfx.persistence.conflict")
    assert studio.stored() == before
    assert studio.on("sfx.store_blueprint", **body, expected_version=1)["version"] == first["version"] + 1


def test_connection_settings_made_from_an_older_version_replace_nothing(studio: Studio) -> None:
    studio.walk_to("BLUEPRINTED")
    body = studio.integration_body()
    studio.on("sfx.store_integration_plan", **body, expected_version=0)
    before = studio.stored()
    changed = copy.deepcopy(body)
    changed["integrations"][0]["adapter_ref"] = "another-fixture"

    code = studio.refused("sfx.store_integration_plan", scenario_id=SCENARIO, **changed, expected_version=0)

    assert code == "sfx.persistence.conflict"
    assert studio.stored() == before
    # A repeated request is answered with what it stored; the newest version can be replaced.
    assert studio.on("sfx.store_integration_plan", **body, expected_version=0)["version"] == 1
    assert studio.on("sfx.store_integration_plan", **changed, expected_version=1)["version"] == 2


def test_a_refused_integration_plan_never_echoes_the_value(studio: Studio) -> None:
    studio.walk_to("BLUEPRINTED")
    body = studio.integration_body()
    body["integrations"][0]["settings"] = {"password": "hunter2-value"}

    status, result = studio.post("sfx.store_integration_plan", scenario_id=SCENARIO, **body)

    assert status >= 400
    assert "hunter2-value" not in str(result)
