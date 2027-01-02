# © Artur Czarnecki. All rights reserved.

"""PC-4, web parity: every request the web sends, replayed through the Studio API and MCP.

``web_requests.json`` is written by ``web/src/parity/webRequests.test.tsx`` from the real
screens and fails there when the web sends something else. Each request runs in the world of
its operation: the web's members and shapes are kept, and only the values that name a record
of a world are taken from it. The door is an input of the operation (OD-SFX-28), as in
``test_pc4_semantics.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.contracts import EngineeringHandoffRequest
from agents.scenario_factory.services.operations import COMMAND_TYPES, SERVICE_CATALOG
from pydantic import ValidationError

from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.parity import worlds
from scenario_studio_application.tests.parity.door_rule import (
    assert_only_the_door_differs,
    assert_same,
    with_door,
)
from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.parity.worlds_doors import DOOR_WORLDS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_REQUESTS: list[dict[str, Any]] = json.loads(
    (Path(__file__).with_name("web_requests.json")).read_text(encoding="utf-8")
)

_NO_SCREEN = "no screen of the web offers it"
#: Operations of the service the web never sends, each with its reason.
NOT_SENT: dict[str, str] = {
    **{f"sfx.{name}": _NO_SCREEN for name in ("schedule_diagnosis", "stop_diagnosis", "declare_indicator_plan")},
    **{
        f"sfx.{name}": "customer register and integration reuse: no Studio screen yet; API, MCP and CLI carry it"
        for name in (
            "register_read",
            "register_read_use",
            "register_approve_use",
            "register_declare_use",
            "register_declare_owner",
        )
    },
    **{
        f"sfx.{name}": "customer model: no Studio screen yet; API, MCP and CLI carry it"
        for name in ("customer_model_read", "customer_model_decide")
    },
    **{
        f"sfx.{name}": "regeneration comparison: no Studio screen yet; API, MCP and CLI carry it"
        for name in ("regeneration_freeze", "regeneration_read", "regeneration_judge")
    },
    **{
        f"sfx.{name}": "takeover of described scenarios: no Studio screen yet; API, MCP and CLI carry it"
        for name in ("takeover_take", "takeover_read")
    },
    **{
        f"sfx.{name}": "catalog families: no Studio screen yet; API, MCP and CLI carry it"
        for name in ("family_instantiate", "family_reuse_measure", "family_reuse_read")
    },
    **{
        f"sfx.customer_{name}": "customer opening and closing: no Studio screen yet; API, MCP and CLI carry it"
        for name in ("open", "request_closure", "approve_closure", "close")
    },
    **{
        f"sfx.audit_export_{name}": "customer audit export: no Studio screen yet; API, MCP and CLI carry it"
        for name in ("prepare", "approve", "package")
    },
    **{
        f"sfx.{name}": "data plane holdings: no Studio screen yet; API, MCP and CLI carry it"
        for name in ("data_holding_read", "data_processing_delete", "data_deletion_verify")
    },
    **{
        f"sfx.{name}": "scenario links and the kill switch: no Studio screen yet; API, MCP and CLI carry it"
        for name in ("links_propose", "links_read", "links_confirm", "deployment_suspend")
    },
    **{
        f"sfx.{name}": "results between scenarios: no Studio screen yet; API, MCP and CLI carry it"
        for name in ("handover_publish", "handover_withdraw", "handover_read_result", "handover_receipts")
    },
    **{
        f"sfx.{name}": "a check of one artifact, used by the command line and IDEs on files"
        for name in ("validate", "show")
    },
    **{
        f"sfx.{name}": "a step of the engineering pipeline or of its qualification, run by an IDE, the API or an agent"
        for name in (
            "submit_delegated",
            "value_handoff",
            "verify_delivery",
        )
    },
    "sfx.autonomy_record": "no form records a grant: bounded autonomy is off by an open Operator decision",
    "sfx.autonomy_revoke": "the web withdraws a grant with sfx.mission_revoke_grant",
    "sfx.export_package": _NO_SCREEN,
    "sfx.open_session": "the web saves no session; it only resumes one",
    "sfx.save_session": "the web saves no session; it only resumes one",
    "sfx.catalog_lookup": _NO_SCREEN,
    "sfx.catalog_list_package": _NO_SCREEN,
    "sfx.catalog_set_state": _NO_SCREEN,
    "sfx.scenario_clone": _NO_SCREEN,
    "sfx.read_customer_map": _NO_SCREEN,
    "sfx.request_rediagnosis": _NO_SCREEN,
    "sfx.compare_rediagnosis": _NO_SCREEN,
    "sfx.read_rediagnosis": _NO_SCREEN,
    "sfx.list_next_steps": _NO_SCREEN,
    "sfx.choose_next_step": _NO_SCREEN,
}

#: Replays the service refuses in these worlds, on both doors alike; the set must not grow silently.
#: Resume: it needs an activated grant, and the composed Studio wires no autonomy activation.
REFUSED: frozenset[str] = frozenset({"sfx.mission_resume"})

#: Members whose value names a record, so it belongs to the world and not to the screen.
_IDENTITY = frozenset(
    {
        "artifact_id",
        "entry_id",
        "evidence_ref",
        "list_name",
        "version",
        "expected_version",
        "specification_version",
        "discovery_version",
        "from_version",
        "to_version",
        "workspace_path",
    }
)


def _is_identity(name: str) -> bool:
    return name in _IDENTITY or name.endswith(("_id", "_digest", "_ref"))


def _named(sent: Any, world: Any) -> Any:
    """``sent`` with the values of ``world``: the same members, the same JSON types."""
    if isinstance(sent, dict):
        if not isinstance(world, dict):
            return sent
        return {key: _value(key, item, world.get(key)) for key, item in sent.items()}
    if isinstance(sent, list) and isinstance(world, list):
        return [_named(item, world[i]) if i < len(world) else item for i, item in enumerate(sent)]
    return sent


def _value(name: str, sent: Any, world: Any) -> Any:
    if isinstance(sent, (dict, list)):
        return _named(sent, world)
    if sent is None or world is None or type(sent) is not type(world):
        return sent
    return world if _is_identity(name) else sent


def _members(value: Any) -> Any:
    """Member names at every depth."""
    if isinstance(value, dict):
        return {key: _members(item) for key, item in value.items()}
    return type(value).__name__


def _body(entry: dict[str, Any], command: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    sent = entry["body"]
    if entry["operation"] == "canonicalize":
        # The web seals the handoff request it is about to submit.
        sealed: dict[str, Any] = _named(sent, command["request"])
        if sent["sef_intent_draft"]:
            sealed["sef_intent_draft"] = command["request"]["sef_intent_draft"]
        return sealed
    body: dict[str, Any] = _named(sent, command)
    if "approval" in sent:
        # The web passes on the record the approval answered with, so the whole record is the world's.
        assert _members(sent["approval"]) == _members(command["approval"])
        body["approval"] = command["approval"]
    if "planning" in sent:
        # A plan is made of whole records, so the world's own are planned.
        assert set(sent["planning"]) == set(command["planning"])
        body["planning"] = command["planning"]
    if "acceptance_truth" in sent:
        # The evaluation accepts only the suite the mission of the world locked, so the world's own is sent.
        assert set(sent["acceptance_truth"]) <= set(command["acceptance_truth"])
        body["acceptance_truth"] = command["acceptance_truth"]
    if entry["operation"] == "dossier_assemble":
        # The dossier world holds no run report to name.
        body["report_refs"] = command["report_refs"]
    if sent.get("request", {}).get("sef_intent_draft"):
        body["request"]["sef_intent_draft"] = command["request"]["sef_intent_draft"]
    if sent.get("set_facts"):
        [text] = sent["set_facts"].values()
        body["set_facts"] = {state["fact_id"]: text}
    if sent.get("action") == "ANSWER":
        body["question_id"], body["question_text"] = state["question_id"], state["question_text"]
    return body


def _world(entry: dict[str, Any], operation_id: str) -> tuple[str, str]:
    """The world of the operation and the extra step a variant of its request needs."""
    body = entry["body"]
    if operation_id == "sfx.canonicalize":
        return ("sfx.submit_agentic_handoff" if body["sef_intent_draft"] else "sfx.submit_engineering"), ""
    if operation_id == "sfx.discovery_turn" and body["action"] == "ANSWER":
        return operation_id, "interview"
    if operation_id == "sfx.model_configure" and body["action"] != "SET_CONNECTION":
        return "sfx.model_test", ""  # the world that already holds the connection the screen names
    if operation_id == "sfx.edit_discovery" and body["set_facts"]:
        return "sfx.confirm_assumption", ""
    return operation_id, ""


def _replay(
    transport: str, entry: dict[str, Any], root: Path, *, door: str | None = None
) -> tuple[Any, Any, list[worlds.Transition]]:
    """One request over ``transport``; ``door`` is the door value of its calls, by default its own."""
    root.mkdir()
    operation_id = f"sfx.{entry['operation']}"
    seed, step = _world(entry, operation_id)
    world = (DOOR_WORLDS.get(seed) or worlds.WORLDS[seed])(root, door or transport)
    layer = world.layer if door is None else with_door(world.layer, door)
    caller = principal(tenant_id=world.tenant_id, user_id=world.user_id)

    def call(target: str, command: dict[str, Any]) -> dict[str, Any]:
        content = json.dumps(command).encode("utf-8")
        return DOORS[transport](layer, target, content, caller, workspace=world.workspace_id)

    def invoke(target: str, command: dict[str, Any]) -> dict[str, Any]:
        answer = call(target, command)
        assert "sfx.error" not in answer, answer
        return answer

    try:
        command = world.prepare(invoke, door or transport)
        state: dict[str, Any] = {"fact_id": command.get("fact_id")}
        if step == "interview":
            view = invoke(operation_id, command)["record"]
            state["question_id"], state["question_text"] = view["next_question_id"], view["next_question_text"]
        body = _body(entry, command, state)
        if "request" in body:
            # As the screen does: the service seals the request before it is submitted.
            unsealed = {name: item for name, item in body["request"].items() if name != "canonical_digest"}
            body["request"] = {**unsealed, "canonical_digest": invoke("sfx.canonicalize", unsealed)["canonical_digest"]}
        before = set(world.transitions())
        answer = call(operation_id, body)
        added = [item for item in world.transitions() if item not in before]
        return answer, world.stored(), added
    finally:
        world.close()


def _label(index: int) -> str:
    return f"{_REQUESTS[index]['operation']}-{index}"


def test_every_operation_is_sent_by_the_web_or_listed_with_a_reason() -> None:
    sent = {f"sfx.{entry['operation']}" for entry in _REQUESTS}
    known = {item.operation_id for item in SERVICE_CATALOG.operations}

    assert not sent & set(NOT_SENT)
    assert sent | set(NOT_SENT) == known


#: What a caller may leave out: the service takes the tenant from the caller and computes the digest.
_COMPUTED = {("tenant_id",), ("canonical_digest",)}


@pytest.mark.parametrize("index", range(len(_REQUESTS)), ids=_label)
def test_the_body_the_web_sent_meets_the_contract_of_the_operation(index: int) -> None:
    """Checked before a replay puts records of its world into the body."""
    entry = _REQUESTS[index]
    contract = COMMAND_TYPES.get(f"sfx.{entry['operation']}")
    if contract is None:
        assert entry["operation"] == "canonicalize"
        contract = EngineeringHandoffRequest

    try:
        contract.model_validate_json(json.dumps(entry["body"]))
    except ValidationError as refused:
        found = [(item["loc"], item["type"]) for item in refused.errors()]
        assert [item for item in found if item[0] not in _COMPUTED or item[1] != "missing"] == []


@pytest.mark.parametrize("index", range(len(_REQUESTS)), ids=_label)
def test_a_web_request_has_the_same_effects_through_the_api_and_mcp(index: int, tmp_path: Path) -> None:
    entry = _REQUESTS[index]
    operation_id = f"sfx.{entry['operation']}"
    workspace = entry["body"]["workspace_id"] if "workspace_id" in entry["body"] else "workspace-a"
    assert entry["method"] == "POST"
    assert entry["path"] == f"{route_path(operation_id)}?workspace={workspace}"

    studio = _replay("STUDIO", entry, tmp_path / "studio")
    as_studio = _replay("MCP", entry, tmp_path / "as-studio", door="STUDIO")
    mcp = _replay("MCP", entry, tmp_path / "mcp")

    assert ("sfx.error" in studio[0]) == (operation_id in REFUSED), studio[0]
    assert_same(studio, as_studio)
    assert_only_the_door_differs(studio[:2], "STUDIO", mcp[:2], "MCP")
    assert studio[2] == mcp[2]
