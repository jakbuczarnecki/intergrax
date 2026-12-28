# © Artur Czarnecki. All rights reserved.

"""API door: authentication, tenant isolation, catalog parity, approval doors (SFX-P10-01)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from agents.scenario_factory.persistence import ScenarioSessionStore
from agents.scenario_factory.services import MAX_INPUT_BYTES
from agents.scenario_factory.services.operations import SERVICE_CATALOG
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.persistence.support import Platform, blueprint, open_scenario

from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.support import API_KEY, api_client, bearer, members

pytestmark = pytest.mark.unit


def _open_body(session_id: str = "chat-1") -> dict[str, str]:
    return {
        "workspace_id": "workspace-a",
        "scenario_id": "ref1",
        "session_id": session_id,
        "work_item_id": "work-item-ref1",
    }


def test_every_catalog_operation_has_one_post_route() -> None:
    client = api_client()
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {route_path(item.operation_id) for item in SERVICE_CATALOG.operations}
    assert all(set(methods) == {"post"} for methods in paths.values())


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer unknown"}, {"X-Api-Key": "wrong"}, {"Authorization": "Basic dXNlcjpw"}],
)
def test_an_unverified_caller_is_refused_on_every_route(headers: dict[str, str]) -> None:
    client = api_client()
    for operation in SERVICE_CATALOG.operations:
        response = client.post(route_path(operation.operation_id), content=b"{}", headers=headers)
        assert response.status_code == 401
        assert response.json()["sfx.error"]["code"] == "sfx.policy.principal_required"


@pytest.mark.parametrize("member", ["tenant_id", "principal_id"])
def test_identity_in_a_command_body_is_refused(member: str) -> None:
    response = api_client().post(
        route_path("sfx.open_session"), json={**_open_body(), member: "tenant-b"}, headers=bearer()
    )
    assert response.status_code == 422
    assert response.json()["sfx.error"]["code"] == "sfx.validation.failed"


def test_an_artifact_of_another_tenant_is_refused() -> None:
    content = blueprint(1).model_dump_json()
    client = api_client(host_tenant_id="tenant-b")
    response = client.post(route_path("sfx.validate"), content=content, headers=bearer("tenant-b"))
    assert response.status_code == 403
    assert response.json()["sfx.error"]["code"] == "sfx.policy.tenant_mismatch"


def test_a_session_is_invisible_to_another_tenant(tmp_path: Path) -> None:
    backend = Platform("memory", tmp_path).open()
    open_scenario(backend.records)
    client = api_client(
        SfxPorts(sessions=ScenarioSessionStore(backend.sessions, backend.records), memberships=members())
    )
    assert client.post(route_path("sfx.open_session"), json=_open_body(), headers=bearer()).status_code == 200

    other = api_client(
        SfxPorts(sessions=ScenarioSessionStore(backend.sessions, backend.records), memberships=members()),
        host_tenant_id="tenant-b",
    )
    response = other.post(
        route_path("sfx.resume_session"),
        json={"workspace_id": "workspace-a", "scenario_id": "ref1"},
        headers=bearer("tenant-b"),
    )

    assert response.status_code != 200
    assert response.json()["sfx.error"]["code"].startswith("sfx.persistence.")


@pytest.mark.parametrize("operation_id", ["sfx.approve_blueprint", "sfx.submit_agentic_handoff", "sfx.run_job"])
def test_an_api_key_stays_below_l2(operation_id: str) -> None:
    response = api_client().post(route_path(operation_id), content=b"{}", headers={"X-Api-Key": API_KEY})
    assert response.status_code == 403
    assert response.json()["sfx.error"]["code"] == "sfx.policy.authority_exceeded"


def test_the_requested_level_only_restricts() -> None:
    response = api_client().post(route_path("sfx.run_job"), content=b"{}", headers=bearer(), params={"level": "L1"})
    assert response.json()["sfx.error"]["code"] == "sfx.policy.level_insufficient"


def test_an_unbound_port_refuses() -> None:
    response = api_client().post(
        route_path("sfx.show_job"),
        content=json.dumps({"workspace_id": "workspace-a", "scenario_id": "ref1", "job_id": "job-1"}),
        headers=bearer(),
    )
    assert response.status_code == 503
    assert response.json()["sfx.error"]["code"] == "sfx.port.unbound"


def test_oversized_input_is_refused() -> None:
    response = api_client().post(route_path("sfx.validate"), content=b" " * (MAX_INPUT_BYTES + 10), headers=bearer())
    assert response.status_code == 413
    assert response.json()["sfx.error"]["code"] == "sfx.input.too_large"
