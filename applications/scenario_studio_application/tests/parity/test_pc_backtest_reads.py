# © Artur Czarnecki. All rights reserved.

"""SFP-S13-01: a recorded back-test is listed and read through the record doors (SFP-S10-01)."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.backtest.support import bench
from agents.scenario_factory.tests.execution.support import SCOPE
from agents.scenario_factory.tests.parity.samples import encode
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from scenario_studio_application.tests.parity.doors import DOORS
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_PERSON = "user-operator"


@pytest.mark.parametrize("door", ["STUDIO", "MCP"])
def test_a_back_test_is_read_by_its_tenant_only(door: str) -> None:
    # The scaffold refuses a directory inside the repository.
    with tempfile.TemporaryDirectory() as directory:
        kit = bench(Path(directory))
        record = asyncio.run(kit.harness().run(SCOPE, kit.order()))
        memberships = InMemoryWorkspaceMembershipRepository()
        memberships.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=SCOPE.tenant_id,
                workspace_id=SCOPE.workspace_id,
                membership_id=f"membership-{_PERSON}",
                principal_id=_PERSON,
                role=WorkspaceMembershipRole.MEMBER,
                status=MembershipStatus.ACTIVE,
            )
        )
        layer = build_service_layer(SfxPorts(records=kit.world.records, memberships=memberships))
        address = {
            "workspace_id": SCOPE.workspace_id,
            "scenario_id": record.scenario_id,
            "artifact_id": record.artifact_id,
            "version": record.version,
        }

        def read(tenant_id: str) -> dict[str, Any]:
            who = principal(tenant_id=tenant_id, user_id=_PERSON)
            return DOORS[door](layer, "sfx.read_version", encode(address), who, workspace=SCOPE.workspace_id)

        assert read(SCOPE.tenant_id)["record"] == record.model_dump(mode="json")
        assert read("tenant-other")["sfx.error"]["code"] in {
            "sfx.policy.not_a_workspace_member",
            "sfx.policy.tenant_mismatch",
        }
