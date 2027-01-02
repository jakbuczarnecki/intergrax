# © Artur Czarnecki. All rights reserved.

"""SFP-S13-05: removal says what stays and removes nothing without the explicit command."""

from __future__ import annotations

from pathlib import Path

import pytest
from agents.scenario_factory.tests.persistence import support as stores

from scenario_studio_application.operation import removal
from scenario_studio_application.operation.__main__ import main
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.removal import plan_removal, remove
from scenario_studio_application.tests.operation.installation import installation

pytestmark = pytest.mark.unit


def refused(code: str, call: object) -> None:
    with pytest.raises(OperationRefused) as caught:
        call()  # type: ignore[operator]
    assert caught.value.code == code


def files(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def stored(root: Path) -> set[str]:
    """The files that stay between two commands: lock files come and go."""
    return {name for name in files(root) if not name.startswith(".") and not name.startswith("hosts/")}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    built = tmp_path / "data"
    with installation(built) as running:
        stores.open_scenario(running.records)
    (built / "notes.txt").write_text("mine", encoding="utf-8")
    return built


def test_the_plan_says_what_stays_and_removes_nothing(
    data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = files(data)
    monkeypatch.setenv("SCENARIO_STUDIO_DATA_DIR", str(data))
    monkeypatch.delenv("SCENARIO_STUDIO_WORKSPACE_ROOT", raising=False)

    assert main(["remove"]) == 0

    said = capsys.readouterr().out
    assert "stays: notes.txt" in said and "PostgreSQL" in said and "nothing removed" in said
    assert before <= files(data)


def test_a_wrong_confirmation_and_a_running_host_remove_nothing(data: Path, tmp_path: Path) -> None:
    plan = plan_removal(data)
    before = stored(data)

    refused("sfx.remove.not_confirmed", lambda: remove(plan, confirm="yes"))
    with installation(data):
        refused("sfx.store.host_running", lambda: remove(plan, confirm=plan.installation_id))

    assert before <= files(data)
    refused("sfx.remove.unmarked", lambda: plan_removal(tmp_path))


def test_confirmed_removal_takes_the_stores_and_leaves_the_rest(data: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "tree").write_text("x", encoding="utf-8")
    plan = plan_removal(data)

    remove(plan, confirm=plan.installation_id)

    assert files(data) == {"notes.txt"} and files(workspace) == {"tree"}


def test_the_workspace_trees_go_only_when_asked(data: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "tree").write_text("x", encoding="utf-8")
    plan = plan_removal(data, workspace)

    remove(plan, confirm=plan.installation_id)

    assert files(workspace) == set()


def test_deletions_of_customer_data_are_kept_before_the_data_goes(data: Path, tmp_path: Path) -> None:
    with installation(data) as running:
        ref = running.open_customer_data("processing:1")
        running.delete_customer_data(ref)
    plan = plan_removal(data)
    ledger = tmp_path / "deletions.json"

    refused("sfx.remove.keep_deletions", lambda: remove(plan, confirm=plan.installation_id))
    refused(
        "sfx.remove.keep_deletions",
        lambda: remove(plan, confirm=plan.installation_id, deletions_out=data / "deletions.json"),
    )
    remove(plan, confirm=plan.installation_id, deletions_out=ledger)

    assert ledger.is_file() and files(data) == {"notes.txt"}


def test_a_file_in_use_is_a_coded_refusal_and_the_command_can_be_repeated(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = plan_removal(data)

    def held(_path: Path) -> None:
        raise PermissionError("held by another program")

    with monkeypatch.context() as patched:
        patched.setattr(removal, "_delete", held)
        refused("sfx.remove.incomplete", lambda: remove(plan, confirm=plan.installation_id))
    remove(plan, confirm=plan.installation_id)

    assert files(data) == {"notes.txt"}
