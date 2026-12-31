# © Artur Czarnecki. All rights reserved.

"""``python -m scenario_studio_application.tests.e2e_host``: the seeded host on 127.0.0.1.

The two tokens come from the environment and are never written out: ``SFX_E2E_TOKEN`` signs in the person who
decides, ``SFX_E2E_AUTHOR_TOKEN`` the person who writes. The port is ``SFX_E2E_PORT`` (default 8097).

The real host takes run evidence from the platform events. This offline host has none, so it composes a test double
that resolves any evidence reference: a run report shown here proves the screens, never a run.
"""

from __future__ import annotations

import os
import secrets
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from unittest import mock

import uvicorn
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.tests.reporting.support import FakeEvidence
from fastapi import FastAPI
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.integrations.contracts.identity_provider import IdentityTenant, IdentityUser

from scenario_studio_application.host.approval_rights import APPROVAL_SCOPE
from scenario_studio_application.serving.api_v1 import register_sfx_routes
from scenario_studio_application.tests.e2e_host.seed import seed_reference
from scenario_studio_application.tests.serving import lifecycle_support as studio_support


class _Tokens:
    """Test double of the identity provider: the two generated tokens and no other."""

    def __init__(self, users: dict[str, str]) -> None:
        self._users = users

    def verify_token(self, token: str) -> IdentityUser:
        for known, user_id in self._users.items():
            if secrets.compare_digest(known.encode(), token.encode()):
                return IdentityUser(user_id=user_id, tenant_id=studio_support.TENANT)
        raise ValueError("unknown token")

    def userinfo(self, token: str) -> IdentityUser:
        return self.verify_token(token)

    def list_tenants(self, *, limit: int = 50) -> Sequence[IdentityTenant]:
        return ()


def main() -> None:
    users = {
        os.environ["SFX_E2E_TOKEN"]: studio_support.APPROVER,
        os.environ["SFX_E2E_AUTHOR_TOKEN"]: studio_support.OPERATOR,
    }
    with tempfile.TemporaryDirectory(prefix="sfx-e2e-", ignore_cleanup_errors=True) as root:
        # As `host.approval_rights` grants it: approval in the whole workspace, so a scenario the walk opens can be
        # approved too. The test composition would grant it for the work item of REF-1 only.
        with mock.patch.object(studio_support, "work_item_resource_scope", lambda **_: APPROVAL_SCOPE):
            studio = studio_support.Studio(Path(root))
        seed_reference(studio)
        studio.ports = replace(studio.ports, run_evidence=FakeEvidence(tenant_id=studio_support.TENANT))
        app = FastAPI()
        auth = HarnessAuthState(
            identity_provider=_Tokens(users),
            resolved_api_key=secrets.token_urlsafe(),
            tenant_required=True,
            api_key_principal_tenant_id=studio_support.TENANT,
        )
        register_sfx_routes(app, build_service_layer(studio.ports), auth, host_tenant_id=studio_support.TENANT)
        uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("SFX_E2E_PORT", "8097")), log_level="warning")


if __name__ == "__main__":
    main()
