# © Artur Czarnecki. All rights reserved.

"""SFP-S13-05: a restore brings the records back and keeps deleted customer data deleted."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.customer.contracts import (
    CustomerClosureProof,
    KeptClass,
    NotProvenItem,
    RemovedObject,
    StoreEntry,
)
from agents.scenario_factory.persistence import SfxArtifactStore
from agents.scenario_factory.tests.persistence import support as stores

from scenario_studio_application.host.resources import long_path
from scenario_studio_application.operation.__main__ import main
from scenario_studio_application.operation.backup import back_up
from scenario_studio_application.operation.deletions import content_path, read_deletions
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.ledger import export_deletions
from scenario_studio_application.operation.restore import DeletionSource, restore
from scenario_studio_application.tests.operation.installation import MARKER_TEXT, holds_marker, installation

pytestmark = pytest.mark.unit


def refused(code: str, call: object) -> None:
    with pytest.raises(OperationRefused) as caught:
        call()  # type: ignore[operator]
    assert caught.value.code == code


def test_a_restore_brings_every_record_back(tmp_path: Path) -> None:
    data = tmp_path / "data"
    with installation(data) as running:
        stores.open_scenario(running.records)
        ref = running.open_customer_data("processing:1")
        kept = running.records.workspace_artifact_ids(stores.SCOPE)

    back_up(data, tmp_path / "backup")
    report = restore(tmp_path / "backup", tmp_path / "restored", DeletionSource(current_data_dir=data))

    assert report.deletions_applied == 0 and holds_marker(tmp_path / "restored") == 1
    with installation(tmp_path / "restored") as again:
        assert again.records.workspace_artifact_ids(stores.SCOPE) == kept
        assert ref.artifact_id() in kept


@pytest.mark.parametrize("lost", [False, True])
def test_data_deleted_after_the_backup_stays_deleted(tmp_path: Path, lost: bool) -> None:
    data, ledger = tmp_path / "data", tmp_path / "deletions.json"
    with installation(data) as running:
        stores.open_scenario(running.records)
        deleted = running.open_customer_data("processing:1")
        running.open_customer_data("processing:2")
    back_up(data, tmp_path / "backup")
    with installation(data) as running:
        running.delete_customer_data(deleted)
        export_deletions(data, ledger)
    source = DeletionSource(ledger=ledger, confirmed_complete_by="operator-1") if lost else DeletionSource(data)

    report = restore(tmp_path / "backup", tmp_path / "restored", source)

    assert report.deletions_applied == 1 and not report.closing_to_repeat
    assert holds_marker(tmp_path / "backup") == 2
    assert holds_marker(tmp_path / "restored") == 1


def test_without_the_deletions_nothing_is_restored(tmp_path: Path) -> None:
    data, ledger = tmp_path / "data", tmp_path / "deletions.json"
    with installation(data) as running:
        stores.open_scenario(running.records)
        running.open_customer_data("processing:1")
    export_deletions(data, ledger)
    with installation(tmp_path / "other"):
        pass
    back_up(data, tmp_path / "backup")
    target = tmp_path / "restored"

    for source, code in (
        (DeletionSource(), "sfx.restore.deletions_unknown"),
        (DeletionSource(ledger=ledger), "sfx.restore.deletions_unknown"),
        (DeletionSource(ledger=ledger, confirmed_complete_by=" "), "sfx.restore.deletions_unknown"),
        (DeletionSource(current_data_dir=tmp_path / "other"), "sfx.restore.other_installation"),
        (DeletionSource(current_data_dir=tmp_path / "gone"), "sfx.restore.other_installation"),
    ):
        refused(code, lambda: restore(tmp_path / "backup", target, source))
        assert not target.exists()


def test_deletions_older_than_the_backup_are_refused(tmp_path: Path) -> None:
    data, ledger = tmp_path / "data", tmp_path / "deletions.json"
    with installation(data) as running:
        stores.open_scenario(running.records)
        ref = running.open_customer_data("processing:1")
        export_deletions(data, ledger)
        running.delete_customer_data(ref)
    back_up(data, tmp_path / "backup")
    source = DeletionSource(ledger=ledger, confirmed_complete_by="operator-1")

    refused("sfx.restore.deletions_older", lambda: restore(tmp_path / "backup", tmp_path / "restored", source))


def test_a_running_host_refuses_backup_and_a_backup_refuses_nothing_after(tmp_path: Path) -> None:
    data = tmp_path / "data"
    with installation(data):
        refused("sfx.store.host_running", lambda: back_up(data, tmp_path / "backup"))
    assert back_up(data, tmp_path / "backup").files
    with installation(data):
        pass


def test_a_foreign_file_in_the_data_directory_is_not_copied(tmp_path: Path) -> None:
    data = tmp_path / "data"
    with installation(data):
        pass
    (data / ".env").write_text("SECRET=1", encoding="utf-8")

    refused("sfx.backup.unknown_entry", lambda: back_up(data, tmp_path / "backup"))

    assert not (tmp_path / "backup" / "data" / ".env").exists()


@pytest.mark.parametrize("damage", ["changed", "missing", "added", "no_manifest", "outside"])
def test_a_damaged_backup_is_refused(tmp_path: Path, damage: str) -> None:
    data, backup = tmp_path / "data", tmp_path / "backup"
    with installation(data):
        pass
    back_up(data, backup)
    marker = backup / "data" / "studio_store.json"
    match damage:
        case "changed":
            marker.write_bytes(marker.read_bytes() + b" ")
        case "missing":
            marker.unlink()
        case "added":
            (backup / "data" / "extra").write_text("x", encoding="utf-8")
        case "no_manifest":
            (backup / "manifest.json").unlink()
        case _:
            manifest = (backup / "manifest.json").read_text(encoding="utf-8")
            (backup / "manifest.json").write_text(
                manifest.replace("data/studio_store.json", "data/../../escape"), encoding="utf-8"
            )

    refused(
        "sfx.restore.backup_damaged",
        lambda: restore(backup, tmp_path / "restored", DeletionSource(current_data_dir=data)),
    )
    assert not (tmp_path / "restored").exists()


def test_a_restore_goes_into_an_empty_directory_only(tmp_path: Path) -> None:
    data = tmp_path / "data"
    with installation(data):
        pass
    back_up(data, tmp_path / "backup")

    refused(
        "sfx.restore.not_empty",
        lambda: restore(tmp_path / "backup", data, DeletionSource(current_data_dir=data)),
    )


def test_the_commands_say_why_they_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    with installation(data):
        pass
    monkeypatch.setenv("SCENARIO_STUDIO_DATA_DIR", str(data))
    monkeypatch.delenv("SCENARIO_STUDIO_WORKSPACE_ROOT", raising=False)

    assert main(["backup", str(tmp_path / "backup")]) == 0
    assert main(["restore", str(tmp_path / "backup"), "--into", str(tmp_path / "restored")]) == 2
    assert "sfx.restore.deletions_unknown" in capsys.readouterr().err


def _close_customer(records: SfxArtifactStore, removed: str) -> None:
    """Publishes the proof of a closing that removed the object ``removed``."""
    records.append_envelope(
        stores.SCOPE,
        CustomerClosureProof.sealed(
            tenant_id=stores.SCOPE.tenant_id,
            workspace_id=stores.SCOPE.workspace_id,
            work_item_id=stores.WORK_ITEM,
            scenario_id=stores.SCENARIO,
            artifact_id=f"sfx:{stores.SCENARIO}:closure-proof",
            version=1,
            created_at=stores.at(1),
            created_by=c.PrincipalRef(principal_id="user-1", actor_kind="HUMAN"),
            request_digest="sha256:" + "1" * 64,
            approver=c.HumanApprover(principal_id="user-2", actor_kind="HUMAN"),
            export_manifest_digest="sha256:" + "2" * 64,
            source_content_exported=False,
            stopped=(),
            removed_records=(),
            removed_objects=(
                RemovedObject(workspace_id=stores.SCOPE.workspace_id, digest=removed, held_by="referenced-by-records"),
            ),
            removed_without_export=(),
            deletion_proofs=(),
            removed_directories=(),
            neutral_work_items=0,
            memberships_revoked=0,
            authority_grants_revoked=0,
            stores=(StoreEntry(store_id="artifact-content", treatment="ERASED_VERIFIED", reason="removed"),),
            kept=(KeptClass(name="sfx.customer_closure_proof.v1", reason="the proof", count=1),),
            kept_fields=(),
            not_proven=(NotProvenItem(name="provider-logs", reason="not held here"),),
        ),
    )


def test_a_closing_after_the_backup_is_applied_and_named(tmp_path: Path) -> None:
    data = tmp_path / "data"
    body = b"customer,amount\n" + MARKER_TEXT + b",10\n"
    digest = "sha256:" + hashlib.sha256(body).hexdigest()
    with installation(data) as running:
        stores.open_scenario(running.records)
        path = content_path(running.data, stores.SCOPE.tenant_id, stores.SCOPE.workspace_id, digest)
        path.parent.mkdir(parents=True)
        path.write_bytes(body)
    back_up(data, tmp_path / "backup")
    with installation(data) as running:
        _close_customer(running.records, digest)

    report = restore(tmp_path / "backup", tmp_path / "restored", DeletionSource(current_data_dir=data))

    assert report.closing_to_repeat and report.deletions_applied == 1
    assert holds_marker(tmp_path / "restored") == 0


def test_a_deletion_proof_that_cannot_be_read_stops_the_restore(tmp_path: Path) -> None:
    data = tmp_path / "data"
    with installation(data) as running:
        stores.open_scenario(running.records)
        ref = running.open_customer_data("processing:1")
    back_up(data, tmp_path / "backup")
    with installation(data) as running:
        running.delete_customer_data(ref)
    (proof,) = read_deletions(long_path(data))
    content_path(long_path(data), proof.tenant_id, stores.SCOPE.workspace_id, proof.proof_digest).unlink()

    refused(
        "sfx.deletions.proof_unreadable",
        lambda: restore(tmp_path / "backup", tmp_path / "restored", DeletionSource(current_data_dir=data)),
    )
    assert not (tmp_path / "restored").exists()
