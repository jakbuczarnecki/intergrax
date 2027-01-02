# © Artur Czarnecki. All rights reserved.

"""SFP-S13-01: compose, approve and export of a proposal package through the service layer.

Stores and approvals are the ones of the proposal suite; the package shows no run, so no run data is read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore
from intergrax.collaborative_work.in_memory_repository import InMemoryWorkspaceMembershipRepository
from intergrax.collaborative_work.repository import CreateWorkspaceMembershipCommand
from intergrax.contracts.collaborative_work import MembershipStatus, WorkspaceMembershipRole

from agents.scenario_factory.proposal import ProposalApprovalService
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.services.operations import build_service_layer
from agents.scenario_factory.services.policy import SfxRequestContext
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.blueprint.support import Harness
from agents.scenario_factory.tests.parity.samples import encode
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, WORK_ITEM
from agents.scenario_factory.tests.proposal.support import APPROVER, Proposal, build_proposal

pytestmark = pytest.mark.unit

_AUTHOR = "user-1"


@pytest.fixture
def proposal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Proposal:
    built = build_proposal(tmp_path, monkeypatch)
    built.alternatives()
    built.plan()
    # Rights of exactly the scope of the records, as a host grants them.
    built.harness = Harness(
        members=(APPROVER, _AUTHOR), work_item=WORK_ITEM, tenant=SCOPE.tenant_id, workspace=SCOPE.workspace_id
    )
    built.approvals = ProposalApprovalService(
        bindings=built.harness.binding_service,
        artifact_versions=built.harness.artifacts.version,
        authority=built.harness.gate,
        decisions=PlatformApprovalDecisions(
            human_records=built.harness.human_records, finalizations=built.harness.finalizations
        ),
    )
    return built


def _invoke(proposal: Proposal, operation_id: str, user: str, body: dict[str, Any], **caller: Any) -> dict[str, Any]:
    memberships = InMemoryWorkspaceMembershipRepository()
    for member in (_AUTHOR, APPROVER):
        memberships.create(
            CreateWorkspaceMembershipCommand(
                tenant_id=SCOPE.tenant_id,
                workspace_id=SCOPE.workspace_id,
                membership_id=f"membership-{member}",
                principal_id=member,
                role=WorkspaceMembershipRole.MEMBER,
                status=MembershipStatus.ACTIVE,
            )
        )
    records = proposal.world.backend.records
    ports = SfxPorts(
        records=records,
        proposal_approvals=proposal.approvals,
        decision_bindings=proposal.harness.bindings,
        content_store=ObjectStorageArtifactContentStore(proposal.world.backend.content),
        memberships=memberships,
    )
    context = SfxRequestContext.model_validate(
        {
            "door": "STUDIO",
            "mode": "MANUAL",
            "tenant_id": SCOPE.tenant_id,
            "principal_id": user,
            "actor_kind": "HUMAN",
            "credential": "IDP_BEARER",
            "workspace_id": SCOPE.workspace_id,
        }
        | caller
    )
    content = encode({"workspace_id": SCOPE.workspace_id, "scenario_id": SCENARIO, **body})
    result = build_service_layer(ports).invoke(operation_id, content, context)
    assert result.record is not None
    return result.record


def _composed(proposal: Proposal) -> dict[str, Any]:
    record = _invoke(proposal, "sfx.compose_proposal", _AUTHOR, {"work_item_id": WORK_ITEM})
    stored = _invoke(proposal, "sfx.read_proposal", _AUTHOR, {})
    assert stored["package"] == record and stored["approval"] is None
    return record


def _publish(proposal: Proposal) -> None:
    from agents.scenario_factory.persistence import sfx_artifact_id
    from agents.scenario_factory.persistence.scope import PROPOSAL_PACKAGE_KIND
    from agents.scenario_factory.proposal import ProposalPackage

    package = proposal.world.backend.records.current(
        SCOPE, sfx_artifact_id(SCENARIO, PROPOSAL_PACKAGE_KIND), ProposalPackage
    )
    assert package is not None
    proposal.harness.publish(package)


def test_a_composed_package_is_approved_by_another_person_and_exported(proposal: Proposal) -> None:
    record = _composed(proposal)
    _publish(proposal)
    approval = _invoke(
        proposal,
        "sfx.approve_proposal",
        APPROVER,
        {"reviewed_digest": record["canonical_digest"], "reason": "read it"},
    )

    # Read again, as a reloaded page does: the recorded approval is shown and is enough to export.
    reread = _invoke(proposal, "sfx.read_proposal", _AUTHOR, {})
    assert reread["approval"] == approval
    exported = _invoke(proposal, "sfx.export_proposal", _AUTHOR, {"approval": reread["approval"]})

    files = {item["name"]: item["content"] for item in exported["files"]}
    assert sorted(files) == ["approval.json", "package.json", "proposal.txt"]
    shipped = json.loads(files["package.json"])
    assert (shipped["artifact_id"], shipped["version"]) == (record["artifact_id"], record["version"])


@pytest.mark.parametrize(
    ("user", "caller", "code"),
    [
        (_AUTHOR, {}, "sfx.approval.self_approval"),
        (APPROVER, {"credential": "API_KEY"}, "sfx.policy.authority_exceeded"),
        (APPROVER, {"actor_kind": "AGENT", "door": "MCP"}, "sfx.policy.authority_exceeded"),
    ],
)
def test_the_author_and_a_non_person_approve_nothing(
    proposal: Proposal, user: str, caller: dict[str, Any], code: str
) -> None:
    record = _composed(proposal)
    _publish(proposal)

    with pytest.raises(SfxError) as refused:
        _invoke(
            proposal,
            "sfx.approve_proposal",
            user,
            {"reviewed_digest": record["canonical_digest"], "reason": "read it"},
            **caller,
        )

    assert refused.value.code == code


def test_an_export_without_a_package_is_refused(proposal: Proposal) -> None:
    with pytest.raises(SfxError) as refused:
        _invoke(proposal, "sfx.read_proposal", _AUTHOR, {})

    assert refused.value.code == "sfx.persistence.not_found"
