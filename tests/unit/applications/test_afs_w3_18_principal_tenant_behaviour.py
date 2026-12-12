# © Artur Czarnecki. All rights reserved.
"""AFS-W3-18 behavioural reds for NT-TEN-10-2 and FRZ-TEN-07.

The MCP ``run_agent`` identity binding (``resolve_mcp_run_agent_identity``) delegates principal
resolution to ``resolve_harness_authenticated_principal_for_state``; these tests exercise that shared
resolution and the assertion-conflict guard without ``fastmcp``, so they run in the PR smoke job.

Before the fix a verified principal without a tenant was minted into the ``"default"`` tenant
(``tenant_required=False``); the tests below fail on an assertion at that prefix (the principal is
returned with tenant ``"default"`` instead of being refused).
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from intergrax.http_auth.harness_auth import (
    HarnessAuthState,
    resolve_harness_authenticated_principal_for_state,
)
from intergrax.http_auth.harness_principal import (
    harness_principal_to_request_identity,
    reject_identity_assertion_conflicts,
)
from intergrax.integrations.contracts.identity_provider import IdentityUser

pytestmark = pytest.mark.unit

_KEY = "vk"


class _Provider:
    def __init__(self, *, tenant_id: str) -> None:
        self._tenant_id = tenant_id

    def verify_token(self, token: str) -> IdentityUser:
        if token != "good-token":
            raise ValueError("invalid token")
        return IdentityUser(user_id="user-1", tenant_id=self._tenant_id)

    def userinfo(self, token: str) -> IdentityUser:
        return self.verify_token(token)

    def list_tenants(self, *, limit: int = 50) -> tuple[()]:
        return ()


@pytest.mark.parametrize("tenant", [None, "", "   "])
def test_api_key_principal_without_tenant_is_refused_not_defaulted(tenant: str | None) -> None:
    state = HarnessAuthState(require_api_key=True, resolved_api_key=_KEY, api_key_principal_tenant_id=tenant)
    with pytest.raises(HTTPException) as exc:
        resolve_harness_authenticated_principal_for_state(harness_auth=state, x_api_key=_KEY)
    assert exc.value.status_code == 403


@pytest.mark.parametrize("tenant", ["", "   "])
def test_identity_provider_principal_without_tenant_is_refused_not_defaulted(tenant: str) -> None:
    state = HarnessAuthState(
        identity_provider=_Provider(tenant_id=tenant),
        require_api_key=True,
    )
    with pytest.raises(HTTPException) as exc:
        resolve_harness_authenticated_principal_for_state(harness_auth=state, authorization="Bearer good-token")
    assert exc.value.status_code == 403


def test_principal_with_tenant_binds_exactly_that_tenant() -> None:
    state = HarnessAuthState(require_api_key=True, resolved_api_key=_KEY, api_key_principal_tenant_id="bound-t")
    principal = resolve_harness_authenticated_principal_for_state(harness_auth=state, x_api_key=_KEY)
    assert principal is not None
    assert harness_principal_to_request_identity(principal).tenant_id == "bound-t"


@pytest.mark.parametrize("asserted", ["forged", "", " bound-t", "BOUND-T"])
def test_client_asserted_tenant_never_overrides_the_verified_tenant(asserted: str) -> None:
    state = HarnessAuthState(require_api_key=True, resolved_api_key=_KEY, api_key_principal_tenant_id="bound-t")
    principal = resolve_harness_authenticated_principal_for_state(harness_auth=state, x_api_key=_KEY)
    assert principal is not None
    identity = harness_principal_to_request_identity(principal)
    with pytest.raises(HTTPException) as exc:
        reject_identity_assertion_conflicts(canonical=identity, asserted_tenant_id=asserted, asserted_user_id=None)
    assert exc.value.status_code == 400


def test_matching_assertion_is_accepted_and_absent_assertion_is_not_needed() -> None:
    state = HarnessAuthState(require_api_key=True, resolved_api_key=_KEY, api_key_principal_tenant_id="bound-t")
    principal = resolve_harness_authenticated_principal_for_state(harness_auth=state, x_api_key=_KEY)
    assert principal is not None
    identity = harness_principal_to_request_identity(principal)
    reject_identity_assertion_conflicts(canonical=identity, asserted_tenant_id="bound-t", asserted_user_id=None)
    reject_identity_assertion_conflicts(canonical=identity, asserted_tenant_id=None, asserted_user_id=None)


def test_local_dev_bypass_mints_no_principal_and_no_default_tenant() -> None:
    assert resolve_harness_authenticated_principal_for_state(harness_auth=HarnessAuthState()) is None
