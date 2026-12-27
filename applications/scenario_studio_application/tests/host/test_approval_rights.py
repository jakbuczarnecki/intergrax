# © Artur Czarnecki. All rights reserved.

"""The operator command is what lets a named member approve, and nothing more."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import ApprovalError, ScenarioApprovalService
from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.tests.blueprint import support
from agents.scenario_factory.tests.persistence.support import DictObjectStorage
from intergrax.collaborative_work.persistence import open_sqlite_collaborative_work_repositories
from intergrax.collaborative_work.repository import (
    CreateArtifactWithInitialVersionCommand,
    CreatePrincipalAuthorityGrantCommand,
    CreateWorkItemCommand,
)
from intergrax.contracts.collaborative_work import (
    ArtifactContentRef,
    AuthorityGrantStatus,
    CollaborativeWorkAuthorizationDenied,
    WorkArtifactVersionRef,
)
from intergrax.contracts.human_approver import HumanApproverAuthMode

from scenario_studio_application.host.approval_rights import (
    ApprovalRightsError,
    grant_approval_rights,
    revoke_approval_rights,
)
from scenario_studio_application.host.composition import compose_ports
from scenario_studio_application.host.membership import add_membership
from scenario_studio_application.host.resources import build_host_resources, collaborative_work_db
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.manifest import build_scenario_studio_manifest

pytestmark = pytest.mark.unit

TENANT, WORKSPACE, APPROVER = support.TENANT, support.WORKSPACE, support.APPROVER
SECOND = "user-second"
AUTHOR = "user-composer"


def _member(data: Path, principal_id: str, *, tenant_id: str = TENANT, workspace_id: str = WORKSPACE) -> None:
    add_membership(str(data), tenant_id=tenant_id, workspace_id=workspace_id, principal_id=principal_id, role="member")


def _grant(data: Path, principal_id: str, *, tenant_id: str = TENANT, workspace_id: str = WORKSPACE) -> str:
    return grant_approval_rights(str(data), tenant_id=tenant_id, workspace_id=workspace_id, principal_id=principal_id)


@contextmanager
def _host(data: Path) -> Iterator[tuple[ScenarioApprovalService, c.ScenarioBlueprint, WorkArtifactVersionRef]]:
    """A started host's approval service with one published blueprint to approve."""
    environment = build_scenario_studio_manifest().environment
    assert environment is not None
    built = build_host_resources(
        ScenarioStudioApplicationSettings(data_dir=str(data)), environment, object_storage=DictObjectStorage()
    )
    try:
        work = built.resources.collaborative_work
        approvals = compose_ports(built.resources, workspace_root=None, job_worker_principal_id=None).approvals
        assert work is not None and approvals is not None
        record = support.composed().blueprint
        version_id = f"{record.artifact_id}:v1"
        work.work_items.create(
            CreateWorkItemCommand(
                tenant_id=record.tenant_id,
                workspace_id=record.workspace_id,
                work_item_id=record.work_item_id,
                created_by_principal_id=AUTHOR,
                created_at=support.NOW,
                updated_at=support.NOW,
            )
        )
        work.publication.create_artifact_with_initial_version(
            CreateArtifactWithInitialVersionCommand(
                tenant_id=record.tenant_id,
                workspace_id=record.workspace_id,
                work_item_id=record.work_item_id,
                work_artifact_id=record.artifact_id,
                work_artifact_version_id=version_id,
                created_by_principal_id=AUTHOR,
                published_by_principal_id=AUTHOR,
                content_ref=ArtifactContentRef(
                    content_ref=f"test://{version_id}",
                    media_type="application/json",
                    integrity_digest=record.canonical_digest,
                    size_bytes=len(canonical_json_bytes(record)),
                ),
                artifact_created_at=support.NOW,
                artifact_updated_at=support.NOW,
                version_created_at=support.NOW,
                version_published_at=support.NOW,
            )
        )
        version = WorkArtifactVersionRef(
            tenant_id=record.tenant_id,
            workspace_id=record.workspace_id,
            work_item_id=record.work_item_id,
            work_artifact_id=record.artifact_id,
            work_artifact_version_id=version_id,
        )
        yield approvals, record, version
    finally:
        built.close()


def _approve(
    data: Path, principal_id: str, *, auth_mode: HumanApproverAuthMode = HumanApproverAuthMode.IDENTITY_PROVIDER
) -> c.ScenarioApprovalRef:
    with _host(data) as (approvals, blueprint, version):
        return approvals.approve(
            approval_kind="BLUEPRINT_APPROVAL",
            artifact=blueprint,
            reviewed_digest=blueprint.canonical_digest,
            version_ref=version,
            decision_proposal=support.proposal(),
            approver=support.evidence(principal_id, auth_mode=auth_mode),
            principal=support.principal(principal_id),
            contributors=(),
        )


def test_approval_is_refused_before_the_command_and_allowed_after_it(tmp_path: Path) -> None:
    _member(tmp_path / "before", APPROVER)
    with pytest.raises(CollaborativeWorkAuthorizationDenied):
        _approve(tmp_path / "before", APPROVER)

    _member(tmp_path / "after", APPROVER)
    assert _grant(tmp_path / "after", APPROVER).startswith("granted")
    assert _approve(tmp_path / "after", APPROVER).approver.principal_id == APPROVER


def test_a_second_person_needs_and_gets_an_own_grant(tmp_path: Path) -> None:
    _member(tmp_path, APPROVER)
    _member(tmp_path, SECOND)
    _grant(tmp_path, APPROVER)
    with pytest.raises(CollaborativeWorkAuthorizationDenied):
        _approve(tmp_path, SECOND)


def test_a_second_person_approves_after_an_own_grant(tmp_path: Path) -> None:
    _member(tmp_path, APPROVER)
    _member(tmp_path, SECOND)
    _grant(tmp_path, APPROVER)

    assert _grant(tmp_path, SECOND).startswith("granted")
    assert _approve(tmp_path, SECOND).approver.principal_id == SECOND


@pytest.mark.parametrize(("tenant_id", "workspace_id"), [(TENANT, "ws-other"), ("tenant-other", WORKSPACE)])
def test_a_grant_elsewhere_opens_nothing_here(tmp_path: Path, tenant_id: str, workspace_id: str) -> None:
    _member(tmp_path, APPROVER)
    _member(tmp_path, APPROVER, tenant_id=tenant_id, workspace_id=workspace_id)
    _grant(tmp_path, APPROVER, tenant_id=tenant_id, workspace_id=workspace_id)

    with pytest.raises(CollaborativeWorkAuthorizationDenied):
        _approve(tmp_path, APPROVER)


@pytest.mark.parametrize(
    ("principal_id", "auth_mode", "code"),
    [
        (AUTHOR, HumanApproverAuthMode.IDENTITY_PROVIDER, "sfx.approval.self_approval"),
        (APPROVER, HumanApproverAuthMode.API_KEY, "sfx.approval.not_attributable"),
    ],
)
def test_the_grant_does_not_lift_the_approver_rules(
    tmp_path: Path, principal_id: str, auth_mode: HumanApproverAuthMode, code: str
) -> None:
    _member(tmp_path, principal_id)
    _grant(tmp_path, principal_id)

    with pytest.raises(ApprovalError) as refused:
        _approve(tmp_path, principal_id, auth_mode=auth_mode)

    assert refused.value.code == code


def test_repeating_is_safe_revocation_holds_and_the_command_grants_again(tmp_path: Path) -> None:
    scope = {"tenant_id": TENANT, "workspace_id": WORKSPACE, "principal_id": APPROVER}
    _member(tmp_path / "revoked", APPROVER)
    _grant(tmp_path / "revoked", APPROVER)
    assert _grant(tmp_path / "revoked", APPROVER).startswith("unchanged")
    assert revoke_approval_rights(str(tmp_path / "revoked"), **scope).startswith("revoked")
    assert revoke_approval_rights(str(tmp_path / "revoked"), **scope).startswith("unchanged")
    with pytest.raises(CollaborativeWorkAuthorizationDenied):
        _approve(tmp_path / "revoked", APPROVER)

    _member(tmp_path / "again", APPROVER)
    _grant(tmp_path / "again", APPROVER)
    revoke_approval_rights(str(tmp_path / "again"), **scope)
    assert _grant(tmp_path / "again", APPROVER).startswith("granted")
    assert _approve(tmp_path / "again", APPROVER).approver.principal_id == APPROVER


def test_a_revoked_grant_of_another_scope_stays_revoked(tmp_path: Path) -> None:
    _member(tmp_path, APPROVER)
    repositories = open_sqlite_collaborative_work_repositories(str(collaborative_work_db(str(tmp_path))))
    repositories.core.principal_authority.create(
        CreatePrincipalAuthorityGrantCommand(
            tenant_id=TENANT,
            workspace_id=WORKSPACE,
            authority_grant_id="grant-other",
            principal_id=APPROVER,
            authority_scopes=("workspace.read",),
            status=AuthorityGrantStatus.REVOKED,
        )
    )
    repositories.close()

    with pytest.raises(ApprovalRightsError, match="not overwritten"):
        _grant(tmp_path, APPROVER)


def test_a_conflicting_row_is_not_overwritten(tmp_path: Path) -> None:
    _member(tmp_path, APPROVER)
    repositories = open_sqlite_collaborative_work_repositories(str(collaborative_work_db(str(tmp_path))))
    repositories.core.principal_authority.create(
        CreatePrincipalAuthorityGrantCommand(
            tenant_id=TENANT,
            workspace_id=WORKSPACE,
            authority_grant_id="grant-other",
            principal_id=APPROVER,
            authority_scopes=("workspace.read",),
        )
    )
    repositories.close()

    with pytest.raises(ApprovalRightsError, match="not overwritten"):
        _grant(tmp_path, APPROVER)


def test_without_a_membership_nothing_is_granted(tmp_path: Path) -> None:
    with pytest.raises(ApprovalRightsError, match="no active membership"):
        _grant(tmp_path, APPROVER)
