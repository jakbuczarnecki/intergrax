# © Artur Czarnecki. All rights reserved.

"""LKW technical accounts are service principals and can never be recorded as human approvers."""

from __future__ import annotations

import pytest
from intergrax.contracts.agent_run import PrincipalType

from local_workspace_application.serving.tenant_authority import lkw_request_identity

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.mark.parametrize("account", ["lkw.managed_workspace", "background_ingest"])
def test_a_technical_account_is_a_service_principal(account: str) -> None:
    assert lkw_request_identity("tenant-a", account).principal_type is PrincipalType.SERVICE


@pytest.mark.parametrize("user_id", ["alice", None])
def test_a_caller_named_user_stays_a_user_principal(user_id: str | None) -> None:
    assert lkw_request_identity("tenant-a", user_id).principal_type is PrincipalType.USER
