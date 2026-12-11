# © Artur Czarnecki. All rights reserved.
"""AFS-W3-18 / FRZ-TEN-10: the six residual default-tenant sites fail closed instead of inventing a tenant."""

from __future__ import annotations

import inspect

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from intergrax.applications._shared import interaction_wiring
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.request_identity_spine import (
    api_key_service_request_identity,
    identity_user_to_request_identity,
)
from intergrax.http_auth.harness_principal import (
    api_key_service_harness_principal,
    identity_user_to_harness_principal,
)
from intergrax.integrations.contracts.identity_provider import IdentityUser
from intergrax.llm_adapters.contracts.routing_profile import RoutingContext
from intergrax.runtime.interactions.router import create_interaction_intake_router
from intergrax.runtime.interactions.verification.contract import NullInboundRequestVerifier

pytestmark = pytest.mark.unit


def _user(tenant: str | None) -> IdentityUser:
    return IdentityUser(user_id="u-1", tenant_id=tenant or "")


@pytest.mark.parametrize("tenant", [None, "", "   "])
def test_identity_spine_user_without_tenant_is_refused(tenant: str | None) -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        identity_user_to_request_identity(_user(tenant))


@pytest.mark.parametrize("tenant", [None, "", "   "])
def test_identity_spine_api_key_service_without_tenant_is_refused(tenant: str | None) -> None:
    with pytest.raises(ValueError, match="tenant"):
        api_key_service_request_identity(tenant_id=tenant, service_id="svc")


def test_identity_spine_has_no_default_tenant_parameter() -> None:
    for fn in (identity_user_to_request_identity, api_key_service_request_identity):
        assert "default_tenant_id" not in inspect.signature(fn).parameters
        assert "tenant_required" not in inspect.signature(fn).parameters


def test_harness_principal_without_tenant_is_a_403_not_a_default_tenant() -> None:
    with pytest.raises(HTTPException) as user_exc:
        identity_user_to_harness_principal(_user(None))
    assert user_exc.value.status_code == 403
    with pytest.raises(HTTPException) as key_exc:
        api_key_service_harness_principal(tenant_id=None, service_id="svc")
    assert key_exc.value.status_code == 403


def test_identity_spine_with_tenant_keeps_it() -> None:
    assert identity_user_to_request_identity(_user("t-1")).tenant_id == "t-1"
    assert api_key_service_request_identity(tenant_id="t-2", service_id="svc").tenant_id == "t-2"


def test_routing_context_has_no_default_tenant() -> None:
    assert RoutingContext().tenant_id is None
    assert RoutingContext(tenant_id="t-1").tenant_id == "t-1"


def test_routing_tenant_in_rule_does_not_match_a_missing_tenant() -> None:
    from intergrax.llm_adapters.routing.builtin_rules import TenantIdInRule

    rule = TenantIdInRule(tenant_ids=("default",))
    assert rule.matches(RoutingContext()) is False
    assert rule.matches(RoutingContext(tenant_id="default")) is True


def test_routing_context_bridge_without_tenant_stays_unset() -> None:
    from intergrax.llm_adapters.routing.context_bridge import build_routing_context_from_runtime

    assert build_routing_context_from_runtime().tenant_id is None


def test_qualifier_job_without_tenant_has_no_default() -> None:
    from model_routing_qualifier.steps.model_routing_job import job_tenant_id

    assert job_tenant_id({}) is None
    assert job_tenant_id({"tenant_id": "  "}) is None
    assert job_tenant_id({"tenant_id": 7}) is None
    assert job_tenant_id({"tenant_id": " t-1 "}) == "t-1"


def test_video_loader_requires_an_explicit_tenant() -> None:
    from intergrax.multimedia.video_smart_loader import VideoSmartLoader

    assert inspect.signature(VideoSmartLoader.__init__).parameters["tenant_id"].default is inspect.Parameter.empty


def test_admin_local_dev_bypass_uses_an_explicit_named_tenant() -> None:
    from intergrax.applications._shared import agent_platform_admin_routes as routes

    assert routes.LOCAL_DEV_ADMIN_TENANT_ID == "local-dev"
    assert 'tenant_id="default"' not in inspect.getsource(routes)


def _intake_client(env: ApplicationEnvironmentProfile, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(interaction_wiring, "create_inbound_verifier", lambda **_: NullInboundRequestVerifier())
    monkeypatch.delenv("INTERGRAX_HARNESS_TENANT_ID", raising=False)
    app = FastAPI()
    service = interaction_wiring.wire_interaction_intake_service(env=env, interaction_surface="lab_json")
    app.include_router(create_interaction_intake_router(service, execute_default=False))
    return TestClient(app)


def test_unbound_intake_without_any_tenant_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _intake_client(ApplicationEnvironmentProfile.lab_defaults(), monkeypatch)

    response = client.post("/intake", json={"message": "hi"})

    assert response.status_code == 422, response.text
    assert "tenant_id must be non-empty" in response.text


def test_unbound_intake_keeps_the_payload_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _intake_client(ApplicationEnvironmentProfile.lab_defaults(), monkeypatch)

    response = client.post("/intake", json={"message": "hi", "tenant_id": "t-payload"})

    assert response.status_code == 200, response.text
    assert response.json()["tenant_id"] == "t-payload"
