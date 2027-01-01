# © Artur Czarnecki. All rights reserved.

"""Confirming and editing understanding, the preview and the source of each statement."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from agents.scenario_factory.catalog.reuse import PROBLEM_KIND
from agents.scenario_factory.contracts import BusinessProblemStatement, BusinessScenarioSpecification, DiscoveryRecord
from agents.scenario_factory.persistence import sfx_artifact_id
from agents.scenario_factory.services.product import DISCOVERY_KIND
from agents.scenario_factory.specification.statement_sources import statement_sources
from agents.scenario_factory.tests.adversarial.synthetic import credential

from scenario_studio_application.tests.serving import lifecycle_support as support

pytestmark = pytest.mark.unit

_SLUG = "invoice_validation"


@pytest.fixture
def studio(tmp_path: Any) -> Iterator[support.Studio]:
    yield support.Studio(tmp_path)


def _sources(studio: support.Studio) -> dict[tuple[str, str], str]:
    view = studio.on("sfx.read_statement_sources")
    return {(item["list_name"], item["text"]): item["source"] for item in view["statements"]}


def test_a_person_confirms_an_assumption_and_an_unknown_one_is_refused(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")
    fact_id = studio.assume()

    assert [item["fact_id"] for item in studio.on("sfx.read_interview")["open_assumptions"]] == [fact_id]
    assert studio.refused("sfx.confirm_assumption", scenario_id=support.SCENARIO, fact_id="assume:9-9") == (
        "sfx.discovery.not_an_assumption"
    )
    studio.on("sfx.confirm_assumption", fact_id=fact_id)

    assert studio.on("sfx.read_interview")["open_assumptions"] == []


def test_an_edit_of_an_unknown_fact_is_refused_and_an_answer_closes_its_question(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")
    studio.on("sfx.discovery_turn", action="START")
    assert (
        studio.refused("sfx.edit_discovery", scenario_id=support.SCENARIO, remove_facts=["group:actors"])
        == "sfx.discovery.unknown_fact"
    )

    view = studio.on("sfx.edit_discovery", set_facts={"group:actors": "Accountant"})

    assert not any("[gap:actors]" in item for item in view["discovery"]["open_questions"])
    assert view["next_question_id"] != "q.actors"


def test_an_answer_for_a_closed_question_is_stale(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")
    view = studio.on("sfx.discovery_turn", action="START")
    answer = {"scenario_id": support.SCENARIO, "action": "ANSWER", "question_id": view["next_question_id"]}
    studio.ok("sfx.discovery_turn", **answer, answer="Match every invoice.")

    assert studio.refused("sfx.discovery_turn", **answer, answer="Again.") == "sfx.discovery.stale_question"


def test_an_answer_is_refused_when_its_question_was_reworded_meanwhile(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")
    shown = studio.on("sfx.discovery_turn", action="START")
    assert shown["next_question_id"] == "q.truth/G1"
    answer = {
        "scenario_id": support.SCENARIO,
        "action": "ANSWER",
        "question_id": shown["next_question_id"],
        "question_text": shown["next_question_text"],
        "answer": "All 20 sample invoices are matched.",
    }
    studio.on("sfx.edit_discovery", set_facts={"goal:G1": "Reject duplicates."})

    assert studio.refused("sfx.discovery_turn", **answer) == "sfx.discovery.stale_question"
    assert "Reject duplicates." in studio.on("sfx.read_interview")["next_question_text"]


def test_an_answer_that_an_edited_part_leaves_out_is_noticed(studio: support.Studio) -> None:
    studio.walk_to("DISCOVERED")
    studio.on("sfx.edit_discovery", set_facts={"group:business_rules": "Rule one."})
    stored = studio.on("sfx.store_specification", scenario_slug=_SLUG)
    studio.on("sfx.edit_discovery", set_facts={"group:business_rules": "Rule one.\nRule two."})

    def left_out(**edits: Any) -> list[tuple[str, str]]:
        preview = studio.on("sfx.preview_specification", scenario_slug=_SLUG, edits=edits)
        return [
            (item["pointer"], item["message"])
            for item in preview["notices"]
            if item["code"] == "sfx.spec.answer_left_out"
        ]

    assert left_out() == []
    assert left_out(business_rules=stored["business_rules"]) == [
        ("/business_rules", "no entry has the words of this answer: Rule two.")
    ]


def test_the_preview_is_what_storing_then_keeps_and_stores_nothing(studio: support.Studio) -> None:
    studio.walk_to("DISCOVERED")
    preview = studio.on("sfx.preview_specification", scenario_slug=_SLUG)
    assert preview["issues"] == []
    notices = [(item["pointer"], item["code"]) for item in preview["notices"]]
    assert notices == [("/non_functional", "sfx.spec.targets_not_set")]
    assert studio.refused("sfx.read_statement_sources", scenario_id=support.SCENARIO) == "sfx.persistence.not_found"

    stored = studio.on("sfx.store_specification", scenario_slug=_SLUG)

    ignored = ("created_at", "canonical_digest")
    assert {k: v for k, v in preview["document"].items() if k not in ignored} == {
        k: v for k, v in stored.items() if k not in ignored
    }


def test_correcting_one_rule_leaves_the_others_as_they_were(studio: support.Studio) -> None:
    studio.walk_to("DISCOVERED")
    studio.on("sfx.edit_discovery", set_facts={"group:business_rules": "Rule one.\nRule two."})
    stored = studio.on("sfx.store_specification", scenario_slug=_SLUG)
    rules = [dict(item) for item in stored["business_rules"]]
    rules[0]["statement"] = "Rule one, corrected."
    rules.append({"rule_id": "BR-003", "statement": "Rule three.", "deterministic": True})

    studio.on("sfx.store_specification", scenario_slug=_SLUG, edits={"business_rules": rules})

    found = _sources(studio)
    assert {text: source for (name, text), source in found.items() if name == "business_rules"} == {
        "Rule one, corrected.": "ANSWERED",
        "Rule two.": "ANSWERED",
        "Rule three.": "ANSWERED",
    }


def test_a_statement_no_person_wrote_stays_inferred(studio: support.Studio) -> None:
    studio.walk_to("SPECIFIED")
    record = studio.records.current(
        support.SCOPE, sfx_artifact_id(support.SCENARIO, "specification"), BusinessScenarioSpecification
    )
    problem = studio.records.current(
        support.SCOPE, sfx_artifact_id(support.SCENARIO, PROBLEM_KIND), BusinessProblemStatement
    )
    assert record is not None and problem is not None
    by_agent = record.model_copy(update={"created_by": record.created_by.model_copy(update={"actor_kind": "AGENT"})})

    found = statement_sources(problem, [(by_agent, None)])

    assert {item.source for item in found} <= {"NOT_RECORDED"}


def test_the_listing_names_the_title_and_the_package_lists_what_nobody_said(studio: support.Studio) -> None:
    studio.walk_to("APPROVED")

    listed = studio.ok("sfx.list_scenarios")["scenarios"]
    package = studio.on("sfx.read_approval_package", version=1)

    assert [item["code"] for item in package["specification_notices"]] == ["sfx.spec.targets_not_set"]
    assert listed[0]["title"] == studio.specification["title"]
    # The interview answered every question with "one line": no direction and no kind of actor.
    assert {(item["list_name"], item["text"]) for item in package["unconfirmed_statements"]} == {
        ("integrations_required", "one line (the scenario only reads from it)"),
        ("actors", "one line (this is a person)"),
    }


def _with_answers(studio: support.Studio, **groups: str) -> dict[str, Any]:
    studio.walk_to("DISCOVERED")
    studio.on("sfx.edit_discovery", set_facts={f"group:{name}": text for name, text in groups.items()})
    return studio.on("sfx.store_specification", scenario_slug=_SLUG)


def test_a_stated_direction_is_kept_and_an_unstated_one_is_a_visible_assumption(studio: support.Studio) -> None:
    lines = "Purchase orders, read only\nZamówienia (tylko odczyt)\nPayment queue, write\nSupplier list"
    stored = _with_answers(studio, integrations_required=lines, actors="Purchasing system\nAccountant")

    directions = [item["direction"] for item in stored["integrations_required"]]
    assert directions == ["INBOUND", "INBOUND", "OUTBOUND", "INBOUND"]
    assert [item["kind"] for item in stored["actors"]] == ["SYSTEM", "HUMAN"]
    found = _sources(studio)
    assert {text: source for (name, text), source in found.items() if name in ("integrations_required", "actors")} == {
        "Purchase orders, read only (the scenario only reads from it)": "ANSWERED",
        "Zamówienia (tylko odczyt) (the scenario only reads from it)": "ANSWERED",
        "Payment queue, write (the scenario only writes to it)": "ANSWERED",
        "Supplier list (the scenario only reads from it)": "INFERRED",
        "Purchasing system (this is a system)": "ANSWERED",
        "Accountant (this is a person)": "INFERRED",
    }


def test_an_assumed_direction_is_confirmed_or_corrected_by_a_person(studio: support.Studio) -> None:
    stored = _with_answers(studio, integrations_required="Supplier list\nPrice list", actors="Accountant")
    items = stored["integrations_required"]

    studio.on("sfx.confirm_statement", version=1, list_name="integrations_required", entry_id="INT-001")
    items[1]["direction"] = "BIDIRECTIONAL"
    studio.on("sfx.store_specification", scenario_slug=_SLUG, edits={"integrations_required": items})

    found = _sources(studio)
    assert found["integrations_required", "Supplier list (the scenario only reads from it)"] == "ANSWERED"
    assert found["integrations_required", "Price list (the scenario reads from it and writes to it)"] == "ANSWERED"
    assert found["actors", "Accountant (this is a person)"] == "INFERRED"


def test_a_confirmed_direction_does_not_cover_a_wider_one(studio: support.Studio) -> None:
    _with_answers(studio, integrations_required="Supplier list")
    studio.on("sfx.confirm_statement", version=1, list_name="integrations_required", entry_id="INT-001")

    def current(kind: str, model: type[Any]) -> Any:
        return studio.records.current(support.SCOPE, sfx_artifact_id(support.SCENARIO, kind), model)

    stored = current("specification", BusinessScenarioSpecification)
    interview = current(DISCOVERY_KIND, DiscoveryRecord)
    [item] = stored.integrations_required
    wider = stored.model_copy(
        update={"integrations_required": (item.model_copy(update={"direction": "BIDIRECTIONAL"}),)}
    )

    found = statement_sources(current(PROBLEM_KIND, BusinessProblemStatement), [(wider, interview)], interview)

    assert [entry.source for entry in found if entry.list_name == "integrations_required"] == ["INFERRED"]


@pytest.mark.parametrize(
    ("operation_id", "body"),
    [
        ("sfx.read_interview", {}),
        ("sfx.confirm_assumption", {"fact_id": "assume:0-1"}),
        ("sfx.edit_discovery", {"set_facts": {"group:actors": "x"}}),
        ("sfx.preview_specification", {"scenario_slug": _SLUG}),
        ("sfx.read_statement_sources", {}),
        ("sfx.list_sandbox_runs", {}),
        ("sfx.list_candidates", {}),
        ("sfx.list_missions", {}),
        ("sfx.list_metric_declarations", {}),
        ("sfx.list_comparisons", {}),
        ("sfx.list_rejections", {}),
        ("sfx.list_artifacts", {}),
        ("sfx.list_approvals", {}),
        ("sfx.read_steps", {}),
    ],
)
def test_an_unknown_scenario_is_refused_by_every_operation(
    studio: support.Studio, operation_id: str, body: dict[str, Any]
) -> None:
    studio.walk_to("SPECIFIED")

    status, result = studio.post(operation_id, scenario_id="unknown-scenario", **body)

    assert status != 200, result
    assert result["sfx.error"]["code"] == "sfx.persistence.not_found"


def test_a_query_without_tenant_and_digest_is_completed_and_a_wrong_one_refused(studio: support.Studio) -> None:
    studio.walk_to("DRAFT")
    query = {"schema_version": "sfx.lifecycle_query.v1", "scenario_id": support.SCENARIO}

    assert studio.ok("sfx.lifecycle_read", **query)
    assert studio.refused("sfx.lifecycle_read", **query, tenant_id="tenant-other") == "sfx.policy.tenant_mismatch"
    assert studio.refused("sfx.lifecycle_read", **query, canonical_digest="sha256:" + "1" * 64) != ""


@pytest.mark.parametrize(
    ("rule", "refused"),
    [
        ({"name": "password", "value": "hunter2x"}, True),
        ({"field": "our password", "default": ["hunter2x"]}, True),
        ({"parts": ["password", "=", "hunter2x"]}, True),
        ({"parts": ["pass", "word=hun", "ter2x"]}, True),
        ({"db_pwd": "hunter2x"}, True),
        ({"db_pwd": 48151623}, True),
        ({"setting": {"content_base64": "password=hunter2x"}}, True),
        ({"sources": [{"origin": "a password of the clerk"}]}, False),
        ({"name": "password", "type": "text", "description": "The password a clerk types."}, False),
        ({"name": "currency", "value": "PLN"}, False),
        ({"secret_ref": "secretref:production/invoice-mailbox/password"}, False),
        ({"secret_ref": "secretref:lab/" + "sk-" + "a1B2c3D4" * 5}, True),
        ({"password": "secretref:production/invoice-mailbox-password"}, False),
        ({"token": "secretref:lab/Xk39vQ7mZr28LpT4wYb6"}, True),
        ({"name": "password", "value": {"value": {"text": "hunter2x"}}}, True),
        ({"secret_ref": "Xk39vQ7mZr28LpT4wYb6"}, True),
    ],
)
def test_a_credential_beside_its_name_is_refused(studio: support.Studio, rule: dict[str, Any], refused: bool) -> None:
    studio.walk_to("DRAFT")
    before = studio.stored()

    _, result = studio.post(
        "sfx.store_specification",
        support.OPERATOR,
        scenario_id=support.SCENARIO,
        scenario_slug=_SLUG,
        edits={"business_rules": [rule]},
    )

    assert (result.get("sfx.error", {}).get("code") == "sfx.policy.secret_value") is refused
    if refused:
        assert studio.stored() == before


@pytest.mark.parametrize(
    ("operation_id", "body"),
    [
        (
            "sfx.discovery_turn",
            lambda secret: {"action": "ANSWER", "question_id": "q.actors", "answer": f"Use {secret}."},
        ),
        ("sfx.edit_discovery", lambda secret: {"set_facts": {"group:actors": secret}}),
        ("sfx.edit_discovery", lambda secret: {"set_facts": {f"group:{secret}": "Accountant"}}),
        ("sfx.edit_discovery", lambda secret: {"open_questions": [f"Is {secret} valid?"]}),
        (
            "sfx.store_specification",
            lambda secret: {"scenario_slug": _SLUG, "edits": {"business_rules": [{"x": secret}]}},
        ),
        ("sfx.store_blueprint", lambda secret: {"claims": [], "configuration_refs": {"erp": secret}}),
    ],
)
@pytest.mark.parametrize("form", ["key", "bearer", "jwt", "named", "setting", "database_url"])
def test_a_credential_in_any_written_text_is_refused_stored_nowhere_and_not_echoed(
    studio: support.Studio, operation_id: str, body: Any, form: str
) -> None:
    studio.walk_to("DRAFT")
    studio.on("sfx.discovery_turn", action="START")
    part = "a1B2c3D4" * 3
    secret = {
        "key": credential(),
        "bearer": f"Bearer {part}",
        "jwt": f"eyJ{part}.eyJ{part}.{part}",
        "named": "our password" + " = hunter22",
        "setting": "DB_PASS" + "WORD=changeme",
        "database_url": "postgres://admin:" + "S3cret@db/orders",
    }[form]
    before = studio.stored()

    status, result = studio.post(operation_id, support.OPERATOR, scenario_id=support.SCENARIO, **body(secret))

    assert status == 403
    assert result["sfx.error"]["code"] == "sfx.policy.secret_value"
    assert secret not in json.dumps(result)
    assert studio.stored() == before
