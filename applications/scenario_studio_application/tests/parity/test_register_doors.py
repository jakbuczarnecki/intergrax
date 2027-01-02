# © Artur Czarnecki. All rights reserved.

"""The register at the doors of the production composition: tenants, persons and pages (SFP-S13-01)."""

from __future__ import annotations

import base64
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.regeneration.service import RegenerationComparisons
from agents.scenario_factory.services.operations import build_service_layer
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal

from scenario_studio_application.tests.parity import register_worlds
from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.parity.test_pc4_semantics import encode
from scenario_studio_application.tests.serving import lifecycle_support as studio_support
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit


def _caller(user_id: str, **changes: Any) -> HarnessAuthenticatedPrincipal:
    return principal(tenant_id=changes.pop("tenant_id", studio_support.TENANT), user_id=user_id, **changes)


def _send(
    studio: studio_support.Studio,
    operation_id: str,
    command: dict[str, Any],
    caller: HarnessAuthenticatedPrincipal,
    door: str = "STUDIO",
) -> dict[str, Any]:
    layer = build_service_layer(studio.ports)
    content = encode({"workspace_id": studio_support.WORKSPACE, **command})
    return DOORS[door](layer, operation_id, content, caller, workspace=studio_support.WORKSPACE)


def _code(body: dict[str, Any]) -> str:
    return body["sfx.error"]["code"]


def test_another_tenant_learns_nothing_of_the_register_or_of_a_use(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    approval = register_worlds.seed_use_approval(studio)
    stranger = _caller(studio_support.APPROVER, tenant_id="tenant-b")
    use_query = {"scenario_id": "beta", "system_id": "erp", "source_scenario_id": "alpha"}

    for operation_id, command in (
        ("sfx.register_read", {}),
        ("sfx.register_read_use", use_query),
        ("sfx.register_approve_use", approval),
    ):
        for door in DOORS:
            body = _send(studio, operation_id, command, stranger, door)
            assert "sfx.error" in body, operation_id
            assert not any(word in str(body) for word in ("alpha", "beta", "erp"))


def test_only_another_person_with_a_verified_identity_approves_a_use(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    order = register_worlds.seed_declaration(studio)
    author = _caller(studio_support.OPERATOR)
    approver = _caller(studio_support.APPROVER)
    use = _send(studio, "sfx.register_declare_use", order, author)["record"]
    command = {
        "scenario_id": "beta",
        "use_ref": {
            "schema_id": "sfx.integration_use.v1",
            "artifact_id": use["artifact_id"],
            "version": use["version"],
            "canonical_digest": use["canonical_digest"],
        },
        "reviewed_digest": use["canonical_digest"],
        "reason": "the same system, reading only",
    }
    query = {"scenario_id": "beta", "system_id": "erp", "source_scenario_id": "alpha"}

    assert _code(_send(studio, "sfx.register_approve_use", command, author)) == "sfx.approval.self_approval"
    service = _caller(studio_support.APPROVER, auth_mode="api_key")
    assert _code(_send(studio, "sfx.register_approve_use", command, service)).startswith("sfx.policy.")
    agent = _send(studio, "sfx.register_approve_use", command, service, "MCP")
    assert _code(agent).startswith("sfx.policy.")
    assert _send(studio, "sfx.register_read_use", query, author)["record"]["approved"] is False

    assert "sfx.error" not in _send(studio, "sfx.register_approve_use", command, approver)

    read = _send(studio, "sfx.register_read_use", query, author)["record"]
    assert read["approved"] is True
    assert read["approval"]["approver"]["principal_id"] == studio_support.APPROVER


def test_the_register_is_read_one_page_of_scenarios_at_a_time(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    register_worlds.seed_register(studio)
    caller = _caller(studio_support.OPERATOR)
    seen: list[str] = []
    after: str | None = None

    while True:
        page = _send(studio, "sfx.register_read", {"limit": 1, "after_scenario_id": after}, caller)["record"]
        ids = {item["scenario_id"] for item in [*page["scenarios"], *page["gaps"]]}
        assert len(ids) == 1
        seen.extend(ids)
        after = page["next_after_scenario_id"]
        if after is None:
            break

    assert seen == sorted(set(seen))
    assert {"alpha", "beta", "ref1"} <= set(seen)


def _linked(studio: studio_support.Studio) -> register_worlds.StudioCustomer:
    """``beta`` uses what ``alpha`` offers, both declared at the door by the approver."""
    customer, offering = register_worlds.offering(studio)
    approver = _caller(studio_support.APPROVER)
    for command in (offering, register_worlds.use_of(customer, offering)):
        body = _send(studio, "sfx.links_confirm", command, approver)
        assert "sfx.error" not in body, body
    return customer


def test_the_links_read_names_who_a_change_of_an_output_affects(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    _linked(studio)
    query = {"scenario_id": "alpha"}
    seen = _send(studio, "sfx.links_read", query, _caller(studio_support.APPROVER))["record"]
    unused = _send(studio, "sfx.links_read", {"scenario_id": "beta"}, _caller(studio_support.APPROVER))["record"]
    changed = {**query, "specification_ref": seen["specification_ref"], "offers": [], "uses": []}
    changed["states_no_links"] = True
    refused = _send(studio, "sfx.links_confirm", changed, _caller(studio_support.APPROVER))

    [used] = seen["used_outputs"]
    assert used["affected"] == ["beta"] and unused["used_outputs"] == []
    assert _code(refused) == "sfx.links.breaks_dependents"
    accepted = {**changed, "accepted_dependents": used["affected"]}
    assert "sfx.error" not in _send(studio, "sfx.links_confirm", accepted, _caller(studio_support.APPROVER))


def test_the_kill_switch_stops_first_and_answers_with_the_dependents(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    customer = _linked(studio)
    customer.deployed(customer.scope, "alpha")
    command = {"scenario_id": "alpha", "deployment_id": "dep-1", "cause_code": "wrong-results"}

    stranger = _send(studio, "sfx.deployment_suspend", command, _caller(studio_support.APPROVER, tenant_id="tenant-b"))
    body = _send(studio, "sfx.deployment_suspend", command, _caller(studio_support.OPERATOR))

    assert "sfx.error" in stranger and "beta" not in str(stranger)
    assert body["record"]["dependents"] == ["beta"] and "accepted_dependents" not in command


def test_retiring_a_used_scenario_needs_exactly_its_dependents(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    _linked(studio)
    command = {
        "schema_version": "sfx.catalog_set_state_request.v1",
        "tenant_id": studio_support.TENANT,
        "package_id": "pkg.alpha",
        "package_version": "1.0.0",
        "state": "retired",
        "reason": "replaced by a new one",
        "replacement_package_id": None,
    }
    person = _caller(studio_support.APPROVER)

    refused = _send(studio, "sfx.catalog_set_state", command, person)
    wrong = _send(studio, "sfx.catalog_set_state", {**command, "accepted_dependents": ["gamma"]}, person)
    done = _send(studio, "sfx.catalog_set_state", {**command, "accepted_dependents": ["beta"]}, person)

    assert _code(refused) == _code(wrong) == "sfx.catalog.dependents"
    assert "beta" in refused["sfx.error"]["message"]
    assert done["record"]["listing_state"] == "retired"


def test_only_a_person_of_the_tenant_withdraws_a_result(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    withdraw = register_worlds.seed_published(studio)
    agent = _caller("agent-1", auth_mode="api_key")

    by_agent = _send(studio, "sfx.handover_withdraw", withdraw, agent, "MCP")
    by_stranger = _send(
        studio, "sfx.handover_withdraw", withdraw, _caller(studio_support.APPROVER, tenant_id="tenant-b")
    )
    read = _send(studio, "sfx.handover_read_result", register_worlds.seed_query(withdraw), _caller("user-operator"))
    done = _send(studio, "sfx.handover_withdraw", withdraw, _caller(studio_support.APPROVER))

    assert "sfx.error" in by_agent and "sfx.error" in by_stranger and "alpha" not in str(by_stranger)
    assert read["record"]["state"] == "PUBLISHED" and "total" not in str(read)
    assert done["record"]["dependents"] == []


def test_a_person_states_no_links_for_the_version_seen_and_the_design_is_published(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    customer = register_worlds.StudioCustomer(studio)
    customer.state(customer.scope, "beta")
    studio.discover()
    studio.specify()
    studio.mission()
    person = _caller(studio_support.APPROVER)
    query = {"scenario_id": studio_support.SCENARIO}

    blocked = studio.refused("sfx.store_blueprint", scenario_id=studio_support.SCENARIO, **studio.design_body())
    seen = _send(studio, "sfx.links_read", query, person)["record"]
    statement = {**query, "specification_ref": seen["specification_ref"], "offers": [], "uses": []}
    statement["states_no_links"] = True
    old = {**seen["specification_ref"], "version": seen["specification_ref"]["version"] + 1}
    stale = _send(studio, "sfx.links_confirm", {**statement, "specification_ref": old}, person)
    agent = _send(studio, "sfx.links_confirm", statement, _caller("agent-1", auth_mode="api_key"), "MCP")
    done = _send(studio, "sfx.links_confirm", statement, person)
    after = _send(studio, "sfx.links_read", query, person)["record"]
    foreign = _send(studio, "sfx.links_read", query, _caller(studio_support.APPROVER, tenant_id="tenant-b"))

    assert blocked == "sfx.links.undeclared"
    assert [item["scenario_id"] for item in seen["other_scenarios"]] == ["beta"]
    assert seen["declared_for_current"] is False and seen["declaration"] is None
    assert _code(stale) == "sfx.links.stale_specification" and "sfx.error" in agent
    assert done["record"]["states_no_links"] is True and after["declared_for_current"] is True
    assert studio.design()
    assert "beta" not in str(foreign)


def test_a_person_decides_a_term_conflict_through_the_door(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    command = register_worlds.seed_term_decision(studio)

    read = studio.ok("sfx.customer_model_read", open_conflicts_only=True)
    assert [term["term_id"] for term in read["terms"]] == [command["term_id"]]
    assert read["model_ref"] == command["model_ref"]
    offered = {item["definition_digest"]: item for item in read["meanings"]}
    assert len(offered) == 2 and command["definition_digest"] in offered
    for item in offered.values():
        assert item["meaning"] and item["needed_by"] and item["chosen"] is False
    assert {item["meaning"] for item in offered.values()} == {
        definition["meaning"] for term in read["terms"] for definition in term["definitions"]
    }

    stale = {**command, "model_ref": {**command["model_ref"], "version": 1}}
    assert studio.refused("sfx.customer_model_decide", user=studio_support.APPROVER, **stale) == (
        "sfx.customer_model.stale_model"
    )
    decided = studio.ok("sfx.customer_model_decide", user=studio_support.APPROVER, **command)
    assert any(term["decision"] for term in decided["terms"])
    assert studio.ok("sfx.customer_model_read", open_conflicts_only=True)["terms"] == []
    after = studio.ok("sfx.customer_model_read")["meanings"]
    assert [item["definition_digest"] for item in after if item["chosen"]] == [command["definition_digest"]]


def test_a_model_credential_cannot_decide_a_term_and_another_tenant_sees_no_terms(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    command = register_worlds.seed_term_decision(studio)

    service = _caller(studio_support.APPROVER, auth_mode="api_key")
    assert "sfx.error" in _send(studio, "sfx.customer_model_decide", command, service, "MCP")
    foreign = _send(studio, "sfx.customer_model_read", {}, _caller(studio_support.APPROVER, tenant_id="tenant-b"))
    assert "amount" not in str(foreign)
    assert "definition_digest" not in str(foreign)
    assert studio.ok("sfx.customer_model_read", open_conflicts_only=True)["model_ref"] == command["model_ref"]


def test_the_expectations_are_frozen_by_a_person_and_hidden_from_the_generator(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    command = register_worlds.seed_freeze(studio)

    service = _caller(studio_support.APPROVER, auth_mode="api_key")
    assert "sfx.error" in _send(studio, "sfx.regeneration_freeze", command, service, "MCP")
    own = {**command, "hand_built_by": [studio_support.OPERATOR]}
    assert studio.refused("sfx.regeneration_freeze", **own) == "sfx.regeneration.author_not_independent"
    other = {**command, "scenario_path": "platform_proofs/scenarios/unknown"}
    assert studio.refused("sfx.regeneration_freeze", **other) == "sfx.regeneration.not_on_list"
    frozen = studio.ok("sfx.regeneration_freeze", **command)
    assert frozen["frozen"]["authored_by"]["principal_id"] == studio_support.OPERATOR
    foreign = _send(studio, "sfx.regeneration_read", {"scenario_id": "regen-1"}, _caller("other", tenant_id="tenant-b"))
    assert "sum of the lines" not in str(foreign)

    assert studio.ports.records is not None
    RegenerationComparisons(studio.ports.records).start_run(
        studio_support.SCOPE,
        "regen-1",
        run_id="run-1",
        criteria_digest=frozen["criteria_digest"],
        generator=PrincipalRef(principal_id=studio_support.APPROVER, actor_kind="HUMAN"),
        at=datetime.now(UTC),
    )
    hidden = studio.refused("sfx.regeneration_read", user=studio_support.APPROVER, scenario_id="regen-1")
    assert hidden == "sfx.regeneration.author_not_independent"


def test_a_description_is_taken_over_only_after_a_clean_scan_and_without_code(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    command = register_worlds.seed_takeover(studio)
    code = base64.b64encode(b"# Orders\n\n```python\nimport os\n```\n\ndef run():\n    return os\n")
    coded = {**command, "documents": [{**command["documents"][0], "content_base64": code.decode("ascii")}]}
    assert studio.refused("sfx.takeover_take", **coded).startswith("sfx.takeover.")

    unscanned = build_service_layer(replace(studio.ports, malware_scanner=None))
    content = encode({"workspace_id": studio_support.WORKSPACE, **command})
    caller = _caller(studio_support.OPERATOR)
    quarantined = DOORS["STUDIO"](unscanned, "sfx.takeover_take", content, caller, workspace=studio_support.WORKSPACE)
    assert _code(quarantined).startswith("sfx.takeover.")
    query = {"scenario_id": studio_support.SCENARIO}
    taken = studio.ok("sfx.takeover_take", **command)
    assert studio.ok("sfx.takeover_read", **query) == taken
    assert studio.ok("sfx.takeover_take", **command) == taken
    foreign = _send(studio, "sfx.takeover_read", query, _caller("other", tenant_id="tenant-b"))
    assert "by hand" not in str(foreign) and "sfx.error" in foreign


def test_only_a_person_of_the_tenant_erases_a_processing_and_the_proof_then_verifies(tmp_path: Path) -> None:
    studio = studio_support.Studio(tmp_path)
    command = register_worlds.seed_holding(studio)
    person, machine = _caller(studio_support.OPERATOR), _caller(studio_support.OPERATOR, auth_mode="api_key")
    stranger = _caller(studio_support.OPERATOR, tenant_id="tenant-b")
    before = studio.stored()

    held = _send(studio, "sfx.data_holding_read", command, person)["record"]
    assert len(held["content_digests"]) == 1 and "synthetic,10" not in str(held)
    unproven = _send(studio, "sfx.data_deletion_verify", command, person)
    assert _code(unproven).startswith("sfx.intake")
    for door in DOORS:
        assert "sfx.error" in _send(studio, "sfx.data_processing_delete", command, machine, door)
        for operation_id in ("sfx.data_holding_read", "sfx.data_processing_delete", "sfx.data_deletion_verify"):
            assert _code(_send(studio, operation_id, command, stranger, door)) != ""
    assert studio.stored() == before

    proof = _send(studio, "sfx.data_processing_delete", command, person)["record"]
    assert proof["outcome"] == "OWNED_STORES_ERASED"
    assert _send(studio, "sfx.data_deletion_verify", command, person)["record"] == proof
