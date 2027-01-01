# © Artur Czarnecki. All rights reserved.

"""Test-only identity double and door helpers; no network and no model."""

from __future__ import annotations

from collections.abc import Sequence

from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal
from intergrax.integrations.contracts.identity_provider import IdentityTenant, IdentityUser

from scenario_studio_application.serving.api_v1 import register_sfx_routes
from scenario_studio_application.tests.parity.door_rule import with_door

API_KEY = "test-only-api-key"


class FakeIdentityProvider:
    """Token ``<tenant>:<user>``; any other token is rejected."""

    def verify_token(self, token: str) -> IdentityUser:
        tenant_id, separator, user_id = token.partition(":")
        if not separator:
            raise ValueError("unknown token")
        return IdentityUser(user_id=user_id, tenant_id=tenant_id)

    def userinfo(self, token: str) -> IdentityUser:
        return self.verify_token(token)

    def list_tenants(self, *, limit: int = 50) -> Sequence[IdentityTenant]:
        return ()


def harness_auth() -> HarnessAuthState:
    return HarnessAuthState(
        identity_provider=FakeIdentityProvider(),
        resolved_api_key=API_KEY,
        tenant_required=True,
        api_key_principal_tenant_id="tenant-a",
    )


def principal(
    *, tenant_id: str = "tenant-a", user_id: str = "user-1", auth_mode: str = "identity_provider"
) -> HarnessAuthenticatedPrincipal:
    api_key = auth_mode == "api_key"
    return HarnessAuthenticatedPrincipal(
        tenant_id=tenant_id,
        user_id=user_id,
        principal_type=PrincipalType.SERVICE if api_key else PrincipalType.USER,
        auth_subject=user_id,
        auth_mode="api_key" if api_key else "identity_provider",
    )


def bearer(tenant_id: str = "tenant-a", user_id: str = "user-1") -> dict[str, str]:
    return {"Authorization": f"Bearer {tenant_id}:{user_id}"}


def members() -> InMemoryWorkspaceMembershipRepository:
    """``user-1`` and ``user-2`` of ``tenant-a`` and ``user-1`` of ``tenant-b`` in ``workspace-a``."""
    repository = InMemoryWorkspaceMembershipRepository()
    for tenant_id, user_id in (("tenant-a", "user-1"), ("tenant-a", "user-2"), ("tenant-b", "user-1")):
        repository.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=tenant_id,
                workspace_id="workspace-a",
                membership_id=f"membership-{tenant_id}-{user_id}",
                principal_id=user_id,
                role=WorkspaceMembershipRole.MEMBER,
                status=MembershipStatus.ACTIVE,
            )
        )
    return repository


def api_client(ports: SfxPorts | None = None, *, host_tenant_id: str = "tenant-a", door: str = "STUDIO") -> TestClient:
    """A client of the API door; another ``door`` prepares the world of another transport."""
    app = FastAPI()
    layer = build_service_layer(ports or SfxPorts())
    if door != "STUDIO":
        layer = with_door(layer, door)
    register_sfx_routes(app, layer, harness_auth(), host_tenant_id=host_tenant_id)
    return TestClient(app)
