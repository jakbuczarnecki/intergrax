# © Artur Czarnecki. All rights reserved.

"""SFP-S13-08: after closing nothing can be read, the proof names what was removed, a repeat changes nothing."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from intergrax.collaborative_work.repository import CreateWorkItemCommand

from agents.scenario_factory.audit_export import CustomerAuditManifest
from agents.scenario_factory.audit_export.errors import AuditExportRefused
from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.customer import (
    ClosingResult,
    CustomerClosureApprovalRef,
    CustomerClosureProof,
    CustomerProfile,
    CustomerRefused,
    files,
)
from agents.scenario_factory.customer.kept import FREE_TEXT_FIELDS
from agents.scenario_factory.customer.records import CustomerRecords, scan
from agents.scenario_factory.deployment.contracts import DeploymentRecord
from agents.scenario_factory.deployment.suspension import SuspensionBoard
from agents.scenario_factory.intake.processing_contracts import CustomerDataProcessingRecord
from agents.scenario_factory.intake.stores import DATA_STORES
from agents.scenario_factory.persistence.scope import CUSTOMER_PROFILE_KIND
from agents.scenario_factory.tests.blueprint.support import evidence, principal
from agents.scenario_factory.tests.deployment.stop_support import TARGET
from agents.scenario_factory.tests.deployment.support import T0

from .support import (
    ADMIN,
    APPROVER,
    HOME,
    MARKER,
    SCOPES,
    SECOND,
    TENANT,
    VIEWER,
    Crash,
    Customer,
    order,
    person,
)

pytestmark = pytest.mark.unit


def _open(root: Path) -> Customer:
    root.mkdir(parents=True, exist_ok=True)
    customer = Customer(root)
    customer.open()
    customer.work()
    return customer


def _refused(code: str, call) -> None:
    with pytest.raises((CustomerRefused, ApprovalError)) as refused:
        call()
    assert refused.value.code == code


def _proof(result: ClosingResult) -> CustomerClosureProof:
    assert result.proof is not None
    return result.proof


def _manifest(result: ClosingResult) -> CustomerAuditManifest:
    assert result.manifest is not None
    return result.manifest


def _board(customer: Customer) -> SuspensionBoard:
    assert customer.deployment is not None
    return customer.deployment.board


def _erasable(customer: Customer) -> set[tuple[str, str, int]]:
    return {item.key for item in scan(customer.records, SCOPES) if item.erasable}


def _keys(records) -> set[tuple[str, str, int]]:
    # Incident ids are random per process; everything else has a stable name.
    return {(item.workspace_id, re.sub(r"inc-[0-9a-f]+", "inc", item.artifact_id), item.version) for item in records}


def test_closing_stops_exports_then_deletes_and_the_proof_names_it_all(tmp_path: Path) -> None:
    customer = _open(tmp_path)
    request = customer.request()
    approval = customer.approve(request)
    assert customer.marker_copies() == 1

    waiting = customer.closing().close(HOME, approval=approval, destination=customer.destination)

    assert waiting.status == "AWAITING_EXPORT_APPROVAL"
    board = _board(customer)
    assert board.holder(*TARGET) is not None
    assert customer.marker_copies() == 1 and customer.readable_erasable() and not customer.destination.exists()
    before = _erasable(customer)
    assert any(item.version.schema_id == DeploymentRecord.SCHEMA_ID for item in scan(customer.records, SCOPES))

    result = customer.closing().close(
        HOME,
        approval=approval,
        destination=customer.destination,
        export_approval=customer.approve_export(_manifest(waiting)),
    )

    proof = _proof(result)
    assert result.status == "CLOSED" and (customer.destination / "verify.py").is_file()
    assert customer.readable_erasable() == [] and customer.marker_copies() == 0
    named = {(item.workspace_id, item.artifact_id, item.version) for item in proof.removed_records}
    assert named == before and proof.removed_without_export == ()
    assert [item.held_by for item in proof.removed_objects] == ["processing:1"]
    assert not any(
        customer.eraser.is_readable(tenant_id=TENANT, workspace_id=item.workspace_id, content_digest=item.digest)
        for item in proof.removed_objects
    )
    assert [item.deployment_id for item in proof.stopped] == [TARGET[2]]
    assert proof.export_manifest_digest == _manifest(waiting).canonical_digest
    assert {item.store_id for item in proof.stores} == {store.store_id for store in DATA_STORES}
    assert all(item.reason for item in (*proof.kept, *proof.not_proven))
    assert "platform.session_storage" in {item.name for item in proof.not_proven}
    assert (proof.memberships_revoked, proof.authority_grants_revoked) == (6, 4)
    assert proof.approver.principal_id == APPROVER
    members = customer.memberships_of((ADMIN, APPROVER, VIEWER))
    assert len(members) == 6 and {status for _, _, status in members} == {"revoked"}
    assert "Zofia" not in proof.model_dump_json() and "contract-ended" not in proof.model_dump_json()


def test_a_repeated_close_changes_nothing_and_a_closed_customer_is_not_reopened(tmp_path: Path) -> None:
    customer = _open(tmp_path)
    approval = customer.approve(customer.request())
    proof = _proof(customer.close(approval))
    writes, objects = customer.fuse.writes, dict(customer.objects.objects)

    assert customer.close(approval).proof == proof
    assert (customer.fuse.writes, customer.objects.objects) == (writes, objects)
    _refused("sfx.customer.closed", customer.open)


def test_a_closing_that_crashes_between_any_two_writes_ends_in_the_same_state(tmp_path: Path) -> None:
    def prepared(name: str) -> tuple[Customer, CustomerClosureApprovalRef]:
        customer = _open(tmp_path / name)
        return customer, customer.approve(customer.request())

    whole, approval = prepared("whole")
    start = whole.fuse.writes
    expected = _proof(whole.close(approval))
    writes = whole.fuse.writes - start
    assert writes > 10
    for step in range(writes):
        customer, approval = prepared(str(step))
        customer.fuse.left = step
        with pytest.raises(Crash):
            customer.close(approval)
        customer.fuse.left = None
        proof = _proof(customer.close(approval))
        assert customer.readable_erasable() == [] and customer.marker_copies() == 0, step
        assert _keys(proof.removed_records) == _keys(expected.removed_records), step
        assert {item.digest for item in proof.removed_objects} == {item.digest for item in expected.removed_objects}
        assert (proof.memberships_revoked, proof.authority_grants_revoked) == (6, 4), step
        assert proof.removed_without_export == (), step


def test_without_the_decision_of_another_person_nothing_happens(tmp_path: Path) -> None:
    customer = _open(tmp_path)
    closing = customer.closing()
    _refused("sfx.customer.no_request", lambda: closing.close(HOME, approval=None, destination=customer.destination))
    request = customer.request()
    writes = customer.fuse.writes

    _refused("sfx.approval.missing", lambda: closing.close(HOME, approval=None, destination=customer.destination))
    _refused("sfx.approval.self_approval", lambda: customer.approve(request, ADMIN))
    with pytest.raises(ApprovalError):
        customer.approve(request, auth_mode="api_key")
    approval = customer.approve(request)
    other = customer.request("another-reason")
    writes = customer.fuse.writes
    _refused(
        "sfx.approval.stale_digest",
        lambda: closing.close(HOME, approval=approval, destination=customer.destination),
    )
    assert other.version == request.version + 1
    assert customer.fuse.writes == writes and _board(customer).holder(*TARGET) is None


@pytest.mark.parametrize("principal_id", [APPROVER, VIEWER, "user-stranger"])
def test_only_an_admin_person_asks_to_close(tmp_path: Path, principal_id: str) -> None:
    customer = _open(tmp_path)
    _refused(
        "sfx.customer.not_an_admin",
        lambda: customer.closing().request(HOME, reason_code="x", requested_by=person(principal_id)),
    )


def test_a_foreign_tenant_is_refused_at_every_door(tmp_path: Path) -> None:
    customer = _open(tmp_path)
    foreign = HOME.__class__("tenant-b", HOME.workspace_id)
    closing = customer.closing()
    _refused(
        "sfx.customer.foreign_tenant", lambda: closing.request(foreign, reason_code="x", requested_by=person(ADMIN))
    )
    _refused(
        "sfx.customer.foreign_tenant",
        lambda: closing.close(foreign, approval=None, destination=customer.destination),
    )


def test_a_destination_holding_something_else_stops_before_the_deletion(tmp_path: Path) -> None:
    customer = _open(tmp_path)
    approval = customer.approve(customer.request())
    customer.destination.mkdir()

    _refused("sfx.customer.destination", lambda: customer.close(approval))
    assert customer.marker_copies() == 1 and customer.readable_erasable()


def test_an_export_approval_by_the_one_who_asked_is_refused(tmp_path: Path) -> None:
    customer = _open(tmp_path)
    approval = customer.approve(customer.request())
    waiting = customer.closing().close(HOME, approval=approval, destination=customer.destination)
    manifest = _manifest(waiting)
    with pytest.raises((ApprovalError, AuditExportRefused)):
        customer.audit.approve(
            HOME,
            manifest=manifest,
            reviewed_digest=manifest.canonical_digest,
            approver=evidence(ADMIN, tenant_id=TENANT),
            principal=principal(ADMIN, tenant_id=TENANT),
        )


def _write_again(customer: Customer) -> tuple[str, str, int]:
    """A further version of the customer profile: something written while the closing runs."""
    records = CustomerRecords(customer.records, customer.clock)
    later = records.append(HOME, CustomerProfile, CUSTOMER_PROFILE_KIND, person(ADMIN), order=order())
    return (HOME.workspace_id, later.artifact_id, later.version)


def test_a_record_written_before_the_export_asks_for_a_new_export_approval(tmp_path: Path) -> None:
    customer = _open(tmp_path)
    approval = customer.approve(customer.request())
    waiting = customer.closing().close(HOME, approval=approval, destination=customer.destination)
    old = customer.approve_export(_manifest(waiting))
    written = _write_again(customer)

    again = customer.closing().close(HOME, approval=approval, destination=customer.destination, export_approval=old)

    assert again.status == "AWAITING_EXPORT_APPROVAL" and not customer.destination.exists()
    assert _manifest(again).canonical_digest != _manifest(waiting).canonical_digest
    proof = _proof(customer.close(approval))
    assert written in {(item.workspace_id, item.artifact_id, item.version) for item in proof.removed_records}


def test_a_record_written_after_the_export_is_erased_and_named_as_not_exported(tmp_path: Path) -> None:
    customer = _open(tmp_path)
    approval = customer.approve(customer.request())

    customer.memberships.stop_at_revoke = True
    with pytest.raises(Crash):
        customer.close(approval)
    customer.memberships.stop_at_revoke = False
    written = _write_again(customer)

    proof = _proof(customer.close(approval))

    assert {(item.workspace_id, item.artifact_id, item.version) for item in proof.removed_without_export} == {written}
    assert customer.readable_erasable() == []


def test_the_factory_directories_of_the_customer_are_deleted_and_titles_are_neutral(tmp_path: Path) -> None:
    customer = _open(tmp_path)
    job, runtime = customer.job(), customer.runtime_directory()
    other = customer.workspace_root / "another-customer"
    other.mkdir()
    customer.platform.work_items.create(
        CreateWorkItemCommand(
            tenant_id=TENANT,
            workspace_id=SECOND.workspace_id,
            work_item_id="titled",
            created_by_principal_id=ADMIN,
            created_at=T0,
            updated_at=T0,
            title=f"invoices of {MARKER}",
            description=MARKER,
        )
    )

    proof = _proof(customer.close(customer.approve(customer.request())))

    assert not job.exists() and not runtime.exists() and other.is_dir()
    removed_names = {(item.store, item.name) for item in proof.removed_directories}
    assert {("job_workspace", job.name), ("scenario_runtime", runtime.name)} <= removed_names
    items = [
        item
        for scope in SCOPES
        for item in customer.platform.work_items.list_for_workspace(tenant_id=TENANT, workspace_id=scope.workspace_id)
    ]
    assert {(item.title, item.description) for item in items} == {("closed customer", None)}
    assert proof.neutral_work_items == len(items)


def test_a_directory_that_cannot_be_deleted_stops_the_closing_until_it_can(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    customer = _open(tmp_path)
    job = customer.job()
    approval = customer.approve(customer.request())

    def held(path: str) -> None:
        raise PermissionError(path)

    monkeypatch.setattr(files.shutil, "rmtree", held)
    _refused("sfx.customer.not_erased", lambda: customer.close(approval))
    assert job.exists()
    monkeypatch.undo()
    assert _proof(customer.close(approval)).removed_directories and not job.exists()


def test_the_proof_names_every_kept_field_with_free_text_or_a_member(tmp_path: Path) -> None:
    customer = _open(tmp_path)

    proof = _proof(customer.close(customer.approve(customer.request())))

    free = {item.field for item in proof.kept_fields if item.contains == "free_text"}
    assert free == {"legal_basis", "purpose", "source_origins[]"}
    assert free <= FREE_TEXT_FIELDS[CustomerDataProcessingRecord.SCHEMA_ID]
    named = {(item.artifact_id, item.version, item.field) for item in proof.kept_fields}
    members = {ADMIN, APPROVER, VIEWER}
    for item in scan(customer.records, SCOPES):
        document = item.document()
        if item.erasable or document is None:
            continue
        artifact = (item.version.artifact_id, item.version.version)
        assert document["created_by"]["principal_id"] not in members or (*artifact, "created_by.principal_id") in named
        if document.get("member_ids"):
            assert (*artifact, "member_ids[]") in named
        if document.get("approver"):
            assert (*artifact, "approver.principal_id") in named
