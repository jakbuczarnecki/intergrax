# © Artur Czarnecki. All rights reserved.

"""``python -m scenario_studio_application.tests.e2e_host``: the seeded host on 127.0.0.1.

The two tokens come from the environment and are never printed: ``SFX_E2E_TOKEN`` signs in the person who
decides, ``SFX_E2E_AUTHOR_TOKEN`` the person who writes. The port is ``SFX_E2E_PORT`` (default 8097).

Without them it is a trial for one person: it makes two tokens, puts them in a file that is deleted when the host
stops, and prints only where that file is. The built web client is served on the same address.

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
from agents.scenario_factory.persistence.sessions import ScenarioSessionStore
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.tests.reporting.support import FakeEvidence
from fastapi import FastAPI
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.integrations.contracts.identity_provider import IdentityTenant, IdentityUser
from intergrax.runtime.nexus.session.session_manager import SessionManager
from intergrax.runtime.nexus.session.sqlite_session_storage import SQLiteSessionStorage

from scenario_studio_application.host.approval_rights import APPROVAL_SCOPE
from scenario_studio_application.host.spa_mount import DEFAULT_WEB_DIST_DIR, mount_studio_spa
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


_TOKENS = ("SFX_E2E_TOKEN", "SFX_E2E_AUTHOR_TOKEN")


def _tokens(port: int, root: Path) -> tuple[str, str]:
    given = [os.environ.get(name, "") for name in _TOKENS]
    if all(given):
        return given[0], given[1]
    if any(given):
        raise SystemExit(f"set both {_TOKENS[0]} and {_TOKENS[1]}, or neither for a trial")
    approver, author = secrets.token_hex(24), secrets.token_hex(24)
    sign_in = root / "sign-in.txt"
    sign_in.write_text(
        f"Workspace: {studio_support.WORKSPACE}\n\n"
        f"Token of the person who writes:\n{author}\n\n"
        f"Token of the person who approves:\n{approver}\n",
        encoding="utf-8",
    )
    print(
        f"Scenario Studio trial: http://127.0.0.1:{port}/\nSign-in data: {sign_in}\n"
        "Invented data and test doubles; everything is lost when the host stops (Ctrl+C).",
        flush=True,
    )
    return approver, author


def main() -> None:
    port = int(os.environ.get("SFX_E2E_PORT", "8097"))
    with tempfile.TemporaryDirectory(prefix="sfx-e2e-", ignore_cleanup_errors=True) as root:
        approver, author = _tokens(port, Path(root))
        users = {approver: studio_support.APPROVER, author: studio_support.OPERATOR}
        # As `host.approval_rights` grants it: approval in the whole workspace, so a scenario the walk opens can be
        # approved too. The test composition would grant it for the work item of REF-1 only.
        with mock.patch.object(studio_support, "work_item_resource_scope", lambda **_: APPROVAL_SCOPE):
            studio = studio_support.Studio(Path(root))
        seed_reference(studio)
        sessions = SessionManager(SQLiteSessionStorage(str(Path(root) / "sessions.sqlite")))
        studio.ports = replace(
            studio.ports,
            run_evidence=FakeEvidence(tenant_id=studio_support.TENANT),
            sessions=ScenarioSessionStore(sessions, studio.records),
        )
        app = FastAPI()
        auth = HarnessAuthState(
            identity_provider=_Tokens(users),
            resolved_api_key=secrets.token_urlsafe(),
            tenant_required=True,
            api_key_principal_tenant_id=studio_support.TENANT,
        )
        register_sfx_routes(app, build_service_layer(studio.ports), auth, host_tenant_id=studio_support.TENANT)
        mount_studio_spa(app, DEFAULT_WEB_DIST_DIR)
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
