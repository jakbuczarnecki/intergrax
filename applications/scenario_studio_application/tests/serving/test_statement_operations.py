# © Artur Czarnecki. All rights reserved.

"""Confirming a statement as it stands, statements nothing carries out and derived dossier members."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from scenario_studio_application.tests.serving import lifecycle_support as support

pytestmark = pytest.mark.unit


@pytest.fixture
def studio(tmp_path: Any) -> Iterator[support.Studio]:
    yield support.Studio(tmp_path)


def _sources(studio: support.Studio) -> list[dict[str, Any]]:
    return studio.on("sfx.read_statement_sources")["statements"]


def _confirm(studio: support.Studio, statement: dict[str, Any], version: int = 1) -> dict[str, Any]:
    return studio.on(
        "sfx.confirm_statement", version=version, list_name=statement["list_name"], entry_id=statement["entry_id"]
    )


def test_a_person_confirms_a_statement_without_changing_a_word(studio: support.Studio) -> None:
    studio.walk_to("SPECIFIED")
    before = _sources(studio)

    turn = _confirm(studio, before[0])["discovery"]["turns"][-1]

    after = _sources(studio)
    assert [item["text"] for item in after] == [item["text"] for item in before]
    assert after[0]["source"] == "ANSWERED"
    assert after[0]["turn_index"] == turn["turn_index"]
    assert turn["answered_by"]["actor_kind"] == "HUMAN"


def test_an_unknown_statement_or_version_is_not_confirmed(studio: support.Studio) -> None:
    studio.walk_to("SPECIFIED")
    statement = _sources(studio)[0]

    for body in ({"version": 9, "entry_id": statement["entry_id"]}, {"version": 1, "entry_id": "BR-999"}):
        assert (
            studio.refused(
                "sfx.confirm_statement", scenario_id=support.SCENARIO, list_name=statement["list_name"], **body
            )
            == "sfx.persistence.not_found"
        )


def test_every_kind_of_statement_is_listed_before_the_decision(studio: support.Studio) -> None:
    studio.walk_to("BLUEPRINTED")

    checks = studio.on("sfx.read_approval_package", version=1)["rule_checks"]

    by_kind = {check["kind"]: check for check in checks}
    assert {"BUSINESS_RULE", "OUTPUT", "ACTOR"} <= set(by_kind)
    for check in checks:
        if check["kind"] == "ACTOR":
            assert check["binding_status"] == "NOT_RECORDED_BY_DESIGN"
            assert check["binding_id"] is None and not check["test_ids"]
        else:
            assert check["binding_status"] != "NOT_RECORDED_BY_DESIGN"


def test_a_dossier_request_needs_no_tenant_or_digest_and_refuses_a_wrong_one(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")
    body: dict[str, Any] = {
        "schema_version": "sfx.dossier_request.v1",
        "workspace_id": support.WORKSPACE,
        "scenario_id": support.SCENARIO,
        "engineering_job_ref": None,
        "integration_plan_ref": None,
        "qualification_record_refs": [],
        "mission_id": None,
        "candidate_id": None,
        "run_id": None,
        "report_refs": [],
        "adversarial_result_refs": [],
    }

    studio.ok("sfx.dossier_assemble", **body)

    assert studio.refused("sfx.dossier_assemble", **body, canonical_digest="sha256:" + "1" * 64)
    assert studio.refused("sfx.dossier_assemble", **body, tenant_id="other-tenant")


def test_a_stranger_confirms_nothing_and_an_answered_statement_names_its_turn(studio: support.Studio) -> None:
    studio.walk_to("SPECIFIED")
    statement = next(item for item in _sources(studio) if item["list_name"] == "business_rules")

    assert statement["source"] == "ANSWERED"
    assert statement["turn_index"] is not None
    code = studio.refused(
        "sfx.confirm_statement",
        "stranger",
        scenario_id=support.SCENARIO,
        version=1,
        list_name=statement["list_name"],
        entry_id=statement["entry_id"],
    )
    assert code == "sfx.policy.not_a_workspace_member"
