# © Artur Czarnecki. All rights reserved.

"""One success path per operation family through the API door, and the door refusals."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.autonomy.contracts import GrantQuery
from agents.scenario_factory.catalog.operations import CatalogListRequest
from agents.scenario_factory.persistence import SfxArtifactStore, SfxConflict
from agents.scenario_factory.persistence.scope import CATALOG_WORK_ITEM
from agents.scenario_factory.services.discovery_records import StoredDiscoveryRecords
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.autonomy import support as autonomy
from agents.scenario_factory.tests.blueprint.support import APPROVER, Harness
from agents.scenario_factory.tests.candidates import support as candidates
from agents.scenario_factory.tests.catalog import support as catalog
from agents.scenario_factory.tests.dossier import test_dossier as dossier
from agents.scenario_factory.tests.persistence.support import Platform
from agents.scenario_factory.tests.value import support as value
from fastapi.testclient import TestClient
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole
from pydantic import BaseModel

from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.support import API_KEY, api_client, bearer

pytestmark = pytest.mark.unit


def _members(
    tenant_id: str, workspace_id: str, users: Sequence[str], role: WorkspaceMembershipRole
) -> InMemoryWorkspaceMembershipRepository:
    repository = InMemoryWorkspaceMembershipRepository()
    for user_id in users:
        repository.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                membership_id=f"membership-{user_id}",
                principal_id=user_id,
                role=role,
                status=MembershipStatus.ACTIVE,
            )
        )
    return repository


class _Caller:
    """A member of one workspace calling the API door."""

    def __init__(
        self,
        scope: Any,
        ports: dict[str, Any],
        *,
        user: str = "user-1",
        role: WorkspaceMembershipRole = WorkspaceMembershipRole.MEMBER,
    ) -> None:
        self.tenant_id: str = scope.tenant_id
        self.workspace_id: str = scope.workspace_id
        self.user = user
        memberships = _members(self.tenant_id, self.workspace_id, (user,), role)
        # The host serves one tenant: that of the scope.
        self.client: TestClient = api_client(SfxPorts(memberships=memberships, **ports), host_tenant_id=self.tenant_id)

    def post(self, operation_id: str, body: object, **params: str) -> tuple[int, dict[str, Any]]:
        content = body.model_dump(mode="json", by_alias=True) if isinstance(body, BaseModel) else body
        response = self.client.post(
            route_path(operation_id),
            content=json.dumps(content),
            params={"workspace": self.workspace_id, **params},
            headers=bearer(self.tenant_id, self.user),
        )
        return response.status_code, response.json()

    def ok(self, operation_id: str, body: object) -> dict[str, Any]:
        status, result = self.post(operation_id, body)
        assert status == 200, result
        return result

    def refused(self, operation_id: str, body: object, **params: str) -> str:
        status, result = self.post(operation_id, body, **params)
        assert status != 200, result
        return result["sfx.error"]["code"]


def _scenario(**members: Any) -> dict[str, Any]:
    return {"workspace_id": "workspace-a", "scenario_id": "ref1", **members}


def _open_body(**members: Any) -> dict[str, Any]:
    return _scenario(
        work_item_id="work-item-ref1",
        problem_text_untrusted="Invoices are checked by hand.",
        language="en",
        domain="finance",
        business_objective="Validate invoices",
        success_criteria=[{"criterion_id": "G1", "statement": "Every invoice is checked"}],
        data_classification="INTERNAL",
        **members,
    )


def _product(tmp_path: Path, **options: Any) -> _Caller:
    records = Platform("memory", tmp_path).open().records
    scope = type("Scope", (), {"tenant_id": "tenant-a", "workspace_id": "workspace-a"})
    return _Caller(scope, {"records": records, "discovery_records": StoredDiscoveryRecords(records)}, **options)


def test_a_problem_statement_reaches_a_stored_specification(tmp_path: Path) -> None:
    caller = _product(tmp_path)
    caller.ok("sfx.open_scenario", _open_body())
    view = caller.ok("sfx.discovery_turn", _scenario(action="START"))["record"]
    for _ in range(30):
        if not view["next_question_id"]:
            break
        answer = _scenario(action="ANSWER", question_id=view["next_question_id"], answer="one line")
        view = caller.ok("sfx.discovery_turn", answer)["record"]

    specification = caller.ok("sfx.store_specification", _scenario(scenario_slug="invoice_validation"))

    assert specification["schema_id"] == "sfx.business_scenario_specification.v1"


def test_an_opening_interrupted_after_the_work_item_is_finished_by_its_author(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller = _product(tmp_path)
    append = SfxArtifactStore.append
    pending = [True]

    def interrupted(self: SfxArtifactStore, *arguments: Any) -> None:
        if pending:
            pending.clear()
            raise SfxConflict("the write of the problem statement fails")
        append(self, *arguments)

    monkeypatch.setattr(SfxArtifactStore, "append", interrupted)
    caller.refused("sfx.open_scenario", _open_body())

    assert caller.ok("sfx.open_scenario", _open_body())["record"]["work_item_id"] == "work-item-ref1"
    # A repeat after success gives the same answer; another statement is another scenario.
    assert caller.ok("sfx.open_scenario", _open_body())["record"]["work_item_id"] == "work-item-ref1"
    caller.refused("sfx.open_scenario", _open_body() | {"title": "Another title"})
    # The work item now holds records, so it opens no second scenario.
    caller.refused("sfx.open_scenario", _open_body() | {"scenario_id": "ref2"})
    reserved = _open_body() | {"scenario_id": "ref2", "work_item_id": CATALOG_WORK_ITEM}
    assert caller.refused("sfx.open_scenario", reserved) == "sfx.persistence.scope_violation"


def test_metrics_are_declared_and_the_mission_is_read(tmp_path: Path) -> None:
    world = candidates.candidates(tmp_path)
    records = world.missions._records  # pyright: ignore[reportPrivateUsage]
    caller = _Caller(candidates.SCOPE, {"records": records, "approvals": Harness().service})
    command = {
        "workspace_id": candidates.SCOPE.workspace_id,
        "scenario_id": candidates.SCENARIO,
        "mission_id": candidates.MISSION_ID,
        "work_item_id": world.work_item_id,
        "rules": [rule.model_dump(mode="json") for rule in candidates.RULES],
    }

    declared = caller.ok("sfx.declare_metrics", command)

    assert declared["schema_id"] == "sfx.candidate_metric_declaration.v1"


def test_the_autonomy_status_of_a_mission_is_read(tmp_path: Path) -> None:
    # Recording through the door needs the whole recorded blueprint chain for the contributors.
    world = autonomy.World("in_memory", tmp_path)
    try:
        world.grant()
        ports = {"records": world.backend.records, "approvals": world.approvals, "clock": world.clock}
        caller = _Caller(autonomy.SCOPE, ports, user=APPROVER)
        query = GrantQuery.sealed(
            tenant_id=autonomy.SCOPE.tenant_id, scenario_id=autonomy.SCENARIO, mission_id=autonomy.MISSION
        )

        status = caller.ok("sfx.autonomy_status", query)

        assert status["record"]["state"] == "ACTIVE"
    finally:
        world.close()


def test_the_catalog_of_a_workspace_is_listed() -> None:
    world = catalog.World()
    caller = _Caller(catalog.SCOPE, {"records": world.records})
    request = CatalogListRequest.sealed(
        tenant_id=catalog.SCOPE.tenant_id, workspace_id=catalog.SCOPE.workspace_id, tag=None, include_retired=False
    )

    caller.ok("sfx.catalog_list", request)


def test_a_dossier_is_assembled_and_approved_by_a_human_who_did_not_author_it() -> None:
    world = catalog.World()
    chain = world.chain()
    dossier.mission(world, champion=catalog.RUN[1])
    ports = {"records": world.records, "approvals": world.harness.service}
    author = _Caller(catalog.SCOPE, ports, user="user-operator")
    approver = _Caller(catalog.SCOPE, ports, user=APPROVER)

    assembled = dossier.assembled(world, chain).dossier
    assert assembled is not None
    command = {
        "workspace_id": catalog.SCOPE.workspace_id,
        "scenario_id": catalog.SCENARIO,
        "dossier_ref": assembled.artifact_ref().model_dump(mode="json"),
        "reviewed_digest": assembled.canonical_digest,
        "reason": "The dossier is complete.",
    }

    approver.ok("sfx.dossier_assemble", dossier.request(chain))
    assert author.refused("sfx.approve_dossier_export", command).startswith("sfx.")
    approval = approver.ok("sfx.approve_dossier_export", command)

    assert approval["record"]["approval_kind"] == "DOSSIER_EXPORT"


def test_a_value_estimate_is_recorded(tmp_path: Path) -> None:
    case = value.delivery(tmp_path)
    caller = _Caller(value.SCOPE, {"records": case.world.records})

    caller.ok("sfx.value_estimate", case.request())


def test_a_foreign_workspace_is_refused(tmp_path: Path) -> None:
    caller = _product(tmp_path)

    code = caller.refused("sfx.open_scenario", _open_body() | {"workspace_id": "workspace-b"}, workspace="workspace-b")

    assert code == "sfx.policy.not_a_workspace_member"


def test_an_observer_writes_nothing(tmp_path: Path) -> None:
    caller = _product(tmp_path, role=WorkspaceMembershipRole.OBSERVER)

    assert caller.refused("sfx.open_scenario", _open_body()) == "sfx.policy.read_only_member"


@pytest.mark.parametrize("operation_id", ["sfx.store_mission", "sfx.approve_dossier_export", "sfx.mission_pause"])
def test_an_api_key_takes_no_human_action(operation_id: str) -> None:
    response = api_client().post(
        route_path(operation_id), content="{}", params={"level": "L2"}, headers={"X-Api-Key": API_KEY}
    )

    assert response.json()["sfx.error"]["code"] == "sfx.policy.authority_exceeded"


@pytest.mark.parametrize("identity", [{"principal_id": "user-9"}, {"created_by": "user-9"}])
def test_an_identity_named_in_the_payload_is_refused(tmp_path: Path, identity: dict[str, str]) -> None:
    caller = _product(tmp_path)

    assert caller.refused("sfx.open_scenario", _open_body(**identity)) == "sfx.validation.failed"


def test_the_payload_cannot_move_the_request_to_another_workspace(tmp_path: Path) -> None:
    caller = _product(tmp_path)

    code = caller.refused("sfx.open_scenario", _open_body() | {"workspace_id": "workspace-b"})

    assert code == "sfx.policy.workspace_mismatch"
