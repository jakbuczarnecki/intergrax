# © Artur Czarnecki. All rights reserved.

"""SFP-S13-05: an upgrade keeps every record, can be repeated; a newer store is refused."""

from __future__ import annotations

from pathlib import Path

import pytest
from agents.scenario_factory.tests.persistence import support as stores

from scenario_studio_application.host import approval_rights, membership
from scenario_studio_application.operation.__main__ import main
from scenario_studio_application.operation.backup import back_up, sha256_of
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.restore import DeletionSource, restore
from scenario_studio_application.operation.store_format import MARKER, StoreMarker, read_marker, write_marker
from scenario_studio_application.operation.upgrade import upgrade
from scenario_studio_application.tests.operation.installation import installation

pytestmark = pytest.mark.unit


def refused(code: str, call: object) -> None:
    with pytest.raises(OperationRefused) as caught:
        call()  # type: ignore[operator]
    assert caught.value.code == code


def objects(data: Path) -> dict[str, str]:
    return {path.name: sha256_of(path) for path in (data / "objects").rglob("*") if path.is_file()}


def older(data: Path) -> tuple[str, ...]:
    """A filled data directory as the program before the marker left it."""
    with installation(data) as running:
        stores.open_scenario(running.records)
        running.open_customer_data("processing:1")
        kept = running.records.workspace_artifact_ids(stores.SCOPE)
    (data / MARKER).unlink()
    return kept


def test_an_older_store_is_refused_until_upgraded_and_keeps_every_record(tmp_path: Path) -> None:
    data = tmp_path / "data"
    kept = older(data)
    content = objects(data)

    with pytest.raises(OperationRefused) as caught, installation(data):
        pytest.fail("a host started over an older store")
    assert caught.value.code == "sfx.store.needs_upgrade"

    assert upgrade(data) == (0, 1)
    assert upgrade(data) == (1, 1)
    assert objects(data) == content
    with installation(data) as running:
        assert running.records.workspace_artifact_ids(stores.SCOPE) == kept


def test_a_backup_taken_before_the_upgrade_upgrades_nothing(tmp_path: Path) -> None:
    data = tmp_path / "data"
    older(data)
    back_up(data, tmp_path / "backup")
    marker = read_marker(data)
    assert marker is not None and marker.format == 0

    restore(tmp_path / "backup", tmp_path / "restored", DeletionSource(current_data_dir=data))

    assert upgrade(tmp_path / "restored") == (0, 1)


def test_an_interrupted_upgrade_is_run_again(tmp_path: Path) -> None:
    data = tmp_path / "data"
    older(data)
    calls: list[int] = []

    def first(_data: Path) -> None:
        calls.append(0)

    def second(_data: Path) -> None:
        calls.append(1)
        if calls.count(1) == 1:
            raise OSError("power lost")

    steps = {0: first, 1: second}
    with pytest.raises(OSError, match="power lost"):
        upgrade(data, steps, target=2)

    assert read_marker(data) is not None and read_marker(data).format == 1  # type: ignore[union-attr]
    assert upgrade(data, steps, target=2) == (1, 2)
    assert calls == [0, 1, 1]


def test_a_newer_store_is_refused_everywhere_and_left_alone(tmp_path: Path) -> None:
    data = tmp_path / "data"
    with installation(data):
        pass
    write_marker(data, StoreMarker(2, "installation-1"))
    marker = (data / MARKER).read_bytes()

    refused("sfx.store.newer", lambda: upgrade(data))
    refused("sfx.store.newer", lambda: back_up(data, tmp_path / "backup"))
    with pytest.raises(OperationRefused) as caught, installation(data):
        pytest.fail("a host started over a newer store")

    assert caught.value.code == "sfx.store.newer"
    assert (data / MARKER).read_bytes() == marker


def test_a_damaged_marker_is_refused(tmp_path: Path) -> None:
    data = tmp_path / "data"
    with installation(data):
        pass
    (data / MARKER).write_text('{"format": "1"}', encoding="utf-8")

    refused("sfx.store.marker_damaged", lambda: upgrade(data))


def test_a_running_host_refuses_the_upgrade(tmp_path: Path) -> None:
    data = tmp_path / "data"
    with installation(data):
        refused("sfx.store.host_running", lambda: upgrade(data))


def test_the_upgrade_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    older(data)
    monkeypatch.setenv("SCENARIO_STUDIO_DATA_DIR", str(data))

    assert main(["upgrade"]) == 0
    assert "from format 0 to 1" in capsys.readouterr().out


@pytest.mark.parametrize("command", [membership.main, approval_rights.main])
def test_the_operator_commands_mark_a_new_directory_and_refuse_an_older_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: object
) -> None:
    arguments = ["--tenant", "tenant-a", "--workspace", "workspace-a", "--principal", "user-1"]
    monkeypatch.setenv("SCENARIO_STUDIO_HOST_TENANT_ID", "tenant-a")
    monkeypatch.setenv("SCENARIO_STUDIO_DATA_DIR", str(tmp_path / "data"))
    if command is approval_rights.main:
        assert membership.main(arguments) == 0
    assert command(arguments) == 0  # type: ignore[operator]
    marker = read_marker(tmp_path / "data")
    assert marker is not None and marker.format == 1

    (tmp_path / "data" / MARKER).unlink()
    with pytest.raises(SystemExit):
        command(arguments)  # type: ignore[operator]
    assert read_marker(tmp_path / "data") is None
