# © Artur Czarnecki. All rights reserved.

"""``sfx.verify_delivery`` through the API door, after a human-submitted agentic hand-off.

Test doubles, each standing for an owner outside SFX: the SEF-X client, its submission ledger,
the engineering gates and, where a delivery is accepted, the bundle verification itself.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.engineering.agentic import (
    AgenticEngineeringAdapter,
    AgenticEngineeringSettings,
    SefDeliveryView,
    SefExecutionView,
)
from agents.scenario_factory.services.approvals import RecordedBlueprintApprovals
from agents.scenario_factory.services.support import job_workspace
from agents.scenario_factory.tests.engineering.agentic.support import Gates, Ledger, SefClient
from agents.scenario_factory.tests.ref1_fixtures import DIGEST, NOW, SHA, payloads

from scenario_studio_application.tests.support import api_client

from .lifecycle_support import APPROVER, SCENARIO, SCOPE, TENANT, WORK_ITEM, WORKSPACE, Studio, _ref

pytestmark = pytest.mark.unit


class _Agentic:
    """A Studio at ``BUILDING`` whose SEF-X is the client double."""

    def __init__(self, studio: Studio) -> None:
        self.studio = studio
        self.client = SefClient()
        ports = studio.ports
        assert ports.records is not None and ports.approvals is not None
        self.adapter = AgenticEngineeringAdapter(
            approvals=RecordedBlueprintApprovals(ports.records, ports.approvals),
            ledger=Ledger(),
            settings=AgenticEngineeringSettings(enabled=True),
            client=self.client,
            gates=Gates(),
        )
        studio.walk_to("APPROVED")
        studio.plan()
        self._use(self.adapter)
        self.request = self._request()
        studio.ok(
            "sfx.submit_agentic_handoff",
            APPROVER,
            request=self.request.model_dump(mode="json"),
            specification_ref=_ref(studio.specification, "sfx.business_scenario_specification.v1"),
            test_plan_ref=_ref(studio.test_plan, "sfx.scenario_test_plan.v1"),
        )
        assert studio.state() == "BUILDING"

    def _use(self, adapter: Any) -> None:
        self.studio.ports = replace(self.studio.ports, agentic=adapter)
        self.studio.client = api_client(self.studio.ports)

    def _record(self, record: dict[str, Any], record_type: Any) -> Any:
        stored = self.studio.records.get(SCOPE, record["artifact_id"], record["version"], record_type)
        assert stored is not None
        return stored

    def _request(self) -> c.EngineeringHandoffRequest:
        studio = self.studio
        blueprint = self._record(studio.blueprint, c.ScenarioBlueprint)
        approval_ref = studio.approval["binding_id"]
        draft = self.adapter.prepare_draft(
            tenant_id=TENANT,
            approval_ref=approval_ref,
            blueprint=blueprint,
            specification=self._record(studio.specification, c.BusinessScenarioSpecification),
            test_plan=self._record(studio.test_plan, c.ScenarioTestPlan),
        )
        return c.EngineeringHandoffRequest.sealed(
            **{
                **payloads()[c.EngineeringHandoffRequest],
                "tenant_id": TENANT,
                "workspace_id": WORKSPACE,
                "work_item_id": WORK_ITEM,
                "scenario_id": SCENARIO,
                "artifact_id": f"sfx:{SCENARIO}:handoff-agentic",
                "version": 1,
                "created_at": NOW,
                "created_by": c.PrincipalRef(principal_id=APPROVER, actor_kind="HUMAN"),
                "blueprint_ref": blueprint.artifact_ref(),
                "blueprint_digest": blueprint.canonical_digest,
                "approval_ref": approval_ref,
                "workspace_path": blueprint.workspace_path,
                "sef_intent_draft": draft,
            }
        )

    def answer(self, state: str) -> None:
        draft = self.request.sef_intent_draft
        assert draft is not None
        job = self.client.jobs[(TENANT, draft.intent_id)]
        view = SefDeliveryView(
            execution=SefExecutionView(
                job_id=job.job_id, intent_id=job.intent_id, state=state, head_sha=SHA, lease_id="lease-1"
            ),
            manifest=None,
            evidence_bundle=None,
            lease=None,
            egress=None,
            merge=None,
        )
        # The reference double answers only its own tenant.
        self.client.read_delivery = MagicMock(return_value=view)

    def verify_body(self) -> dict[str, Any]:
        return {
            "scenario_id": SCENARIO,
            "handoff_request_ref": self.request.artifact_ref().model_dump(mode="json"),
        }

    def verify(self) -> dict[str, Any]:
        return self.studio.ok("sfx.verify_delivery", APPROVER, **self.verify_body())


@pytest.fixture
def agentic(tmp_path: Path) -> _Agentic:
    return _Agentic(Studio(tmp_path))


def test_a_waiting_delivery_changes_nothing(agentic: _Agentic) -> None:
    before = agentic.studio.states()

    first = agentic.verify()
    second = agentic.verify()

    assert first["delivery_state"] == second["delivery_state"] == "WAITING"
    assert first["job"] is None
    assert agentic.studio.states() == before


def test_a_failed_delivery_returns_the_scenario_to_the_approval_once(agentic: _Agentic) -> None:
    agentic.answer("failed")

    first = agentic.verify()
    second = agentic.verify()

    assert first["delivery_state"] == second["delivery_state"] == "FAILED"
    assert first["job"]["job_state"] == "FAILED"
    assert agentic.studio.states()[-2:] == ["BUILDING", "APPROVED"]


def test_a_verified_delivery_builds_the_scenario(agentic: _Agentic) -> None:
    agentic.answer("publishable")
    output = c.EngineeringJobOutput(
        package=c.PackageIdentity(package_id="ref1-package", package_version="0.1.0", package_checksum=DIGEST),
        generated_tree_digest=DIGEST,
        delivery_manifest_digest=DIGEST,
        evidence_bundle_digest=DIGEST,
    )
    agentic.adapter.verify_delivery = MagicMock(return_value=MagicMock(verified=True, output=output, checks=()))
    digest = agentic.request.artifact_ref().canonical_digest.partition(":")[2]
    job_workspace(agentic.studio.ports, SCOPE, f"job-{digest}").mkdir(parents=True)

    first = agentic.verify()
    second = agentic.verify()

    assert first["delivery_state"] == second["delivery_state"] == "SUCCEEDED"
    assert agentic.studio.state() == "BUILT"
    assert agentic.studio.states().count("BUILT") == 1
    assert agentic.adapter.verify_delivery.call_count == 1


@pytest.mark.parametrize(
    ("user", "extra", "code"),
    [
        (APPROVER, {"workspace_id": f"{WORKSPACE}-b"}, "sfx.policy.not_a_workspace_member"),
        ("user-observer", {}, "sfx.policy.read_only_member"),
        (APPROVER, {"scenario_id": "scn-other"}, "sfx.persistence.scope_violation"),
    ],
)
def test_a_foreign_caller_and_another_scenario_read_no_delivery(
    agentic: _Agentic, user: str, extra: dict[str, str], code: str
) -> None:
    agentic.answer("failed")

    refused = agentic.studio.refused("sfx.verify_delivery", user, **{**agentic.verify_body(), **extra})

    assert refused == code
    assert agentic.studio.state() == "BUILDING"


def test_without_a_sef_port_the_verification_refuses(agentic: _Agentic) -> None:
    agentic._use(None)

    code = agentic.studio.refused("sfx.verify_delivery", APPROVER, **agentic.verify_body())

    assert code == "sfx.port.unbound"
    assert agentic.studio.state() == "BUILDING"
