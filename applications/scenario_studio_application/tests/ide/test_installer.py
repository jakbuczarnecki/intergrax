# © Artur Czarnecki. All rights reserved.

"""Explicit installer: write set, refusals and an unchanged shared environment (D1)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from agents.scenario_factory.services import SfxError, SfxPolicyError

from scenario_studio_application.ide import RECORD_NAME, extension_files, install, installer, status, uninstall
from scenario_studio_application.ide.__main__ import main

pytestmark = pytest.mark.unit

REPOSITORY = Path(__file__).resolve().parents[4]


def tree(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_install_writes_exactly_its_own_files_and_records_their_digests(tmp_path: Path) -> None:
    (tmp_path / "mine.txt").write_bytes(b"user")
    installed = install(str(tmp_path))
    written = tree(tmp_path)
    assert written.pop("mine.txt") == b"user"
    record = json.loads(written.pop(RECORD_NAME))
    assert written == extension_files()
    assert record["files"] == {
        name: "sha256:" + hashlib.sha256(content).hexdigest() for name, content in written.items()
    }
    assert set(installed.files.values()) == {"installed"}
    assert install(str(tmp_path)) == installed


def test_uninstall_restores_the_folder(tmp_path: Path) -> None:
    (tmp_path / "mine.txt").write_bytes(b"user")
    install(str(tmp_path))
    assert not uninstall(str(tmp_path)).installed
    assert [path.name for path in tmp_path.iterdir()] == ["mine.txt"]


def test_uninstall_removes_a_folder_it_created_and_keeps_what_the_user_added(tmp_path: Path) -> None:
    target = tmp_path / "new"
    install(str(target))
    (target / "steps" / "own.md").write_bytes(b"user")
    uninstall(str(target))
    assert tree(target) == {"steps/own.md": b"user"}


@pytest.mark.parametrize("name", ["SESSION_GUIDE.md", "mcp.json", "personas/sfx-critic.md", RECORD_NAME])
def test_a_foreign_file_refuses_the_whole_installation(name: str, tmp_path: Path) -> None:
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"{}")
    with pytest.raises(SfxPolicyError) as caught:
        install(str(tmp_path))
    assert caught.value.code == "sfx.ide.foreign_file"
    assert tree(tmp_path) == {name: b"{}"}


@pytest.mark.parametrize("action", [install, uninstall])
def test_a_changed_file_is_neither_overwritten_nor_removed(action: object, tmp_path: Path) -> None:
    install(str(tmp_path))
    (tmp_path / "mcp.json").write_bytes(b"changed")
    before = tree(tmp_path)
    with pytest.raises(SfxPolicyError) as caught:
        action(str(tmp_path))  # type: ignore[operator]
    assert caught.value.code == "sfx.ide.changed_file"
    assert tree(tmp_path) == before
    assert status(str(tmp_path)).files["mcp.json"] == "changed"


def test_a_missing_file_is_reported_and_restored(tmp_path: Path) -> None:
    install(str(tmp_path))
    (tmp_path / "mcp.json").unlink()
    assert status(str(tmp_path)).files["mcp.json"] == "missing"
    assert install(str(tmp_path)).files["mcp.json"] == "installed"


def test_a_tampered_record_cannot_name_a_user_file(tmp_path: Path) -> None:
    install(str(tmp_path))
    record = json.loads((tmp_path / RECORD_NAME).read_bytes())
    (tmp_path / "mine.txt").write_bytes(b"user")
    record["files"]["mine.txt"] = "sha256:" + hashlib.sha256(b"user").hexdigest()
    (tmp_path / RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SfxPolicyError):
        uninstall(str(tmp_path))
    assert (tmp_path / "mine.txt").read_bytes() == b"user"


@pytest.mark.parametrize(
    "relative", ["agent-env", "agent-env/skills", ".claude", ".claude/x", ".cursor", ".cursor/rules", ".codex"]
)
def test_the_shared_environment_is_refused_and_unchanged(relative: str) -> None:
    folder = REPOSITORY / relative
    existed = folder.exists()
    with pytest.raises(SfxPolicyError) as caught:
        install(str(folder))
    assert caught.value.code == "sfx.ide.shared_environment"
    assert folder.exists() == existed
    assert not (folder / RECORD_NAME).exists()


def test_uninstall_needs_an_installation_and_the_target_must_be_a_folder(tmp_path: Path) -> None:
    with pytest.raises(SfxError):
        uninstall(str(tmp_path))
    (tmp_path / "file").write_bytes(b"")
    for name in ["", "//server/share", str(tmp_path / "file")]:
        with pytest.raises(SfxError):
            install(name)


def test_the_command_reports_status_and_refusal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["status", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["installed"] is False
    assert main(["install", str(REPOSITORY / "agent-env")]) == 3


@pytest.mark.parametrize("finish", [installer.install, installer.uninstall])
def test_an_interrupted_upgrade_is_recoverable(
    finish: Callable[[str], object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = installer.extension_files()
    monkeypatch.setattr(installer, "extension_files", lambda: {name: b"older\n" for name in current})
    installer.install(str(tmp_path))
    monkeypatch.setattr(installer, "extension_files", lambda: current)
    write = installer._write  # pyright: ignore[reportPrivateUsage]
    written: list[Path] = []

    def dies_after_two_files(path: Path, content: bytes) -> None:
        if len(written) == 3:  # the record and two files
            raise OSError("the disk is gone")
        written.append(path)
        write(path, content)

    monkeypatch.setattr(installer, "_write", dies_after_two_files)
    with pytest.raises(SfxError):
        installer.install(str(tmp_path))
    monkeypatch.setattr(installer, "_write", write)
    assert set(installer.status(str(tmp_path)).files.values()) == {"installed", "outdated"}

    finish(str(tmp_path))

    found = installer.status(str(tmp_path))
    assert set(found.files.values()) <= {"installed"}
    assert found.installed or list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("content", [b"mine", b""])
@pytest.mark.parametrize("name", ["mcp.json", "steps/specify.md", RECORD_NAME])
def test_a_foreign_staged_file_is_neither_overwritten_nor_removed(name: str, content: bytes, tmp_path: Path) -> None:
    staged = tmp_path / f"{name}.sfx-new"
    staged.parent.mkdir(exist_ok=True)
    staged.write_bytes(content)
    before = tree(tmp_path)
    with pytest.raises(SfxPolicyError) as refused:
        install(str(tmp_path))
    assert refused.value.code == "sfx.ide.foreign_file"
    assert tree(tmp_path) == before

    staged.unlink()
    install(str(tmp_path))
    staged.write_bytes(content)
    uninstall(str(tmp_path))
    assert tree(tmp_path) == before


def test_a_staged_link_is_not_followed(tmp_path: Path) -> None:
    other = tmp_path / "other.txt"
    other.write_bytes(b"mine")
    target = tmp_path / "target"
    target.mkdir()
    try:
        (target / "mcp.json.sfx-new").symlink_to(other)
    except OSError:
        pytest.skip("this account may not create symbolic links")
    with pytest.raises(SfxPolicyError):
        install(str(target))
    assert other.read_bytes() == b"mine"


@pytest.mark.parametrize("finish", [install, uninstall])
def test_a_staged_file_of_an_interrupted_write_is_replaced_or_removed(
    finish: Callable[[str], object], tmp_path: Path
) -> None:
    install(str(tmp_path))
    (tmp_path / "mcp.json.sfx-new").write_bytes(extension_files()["mcp.json"][:20])
    (tmp_path / f"{RECORD_NAME}.sfx-new").write_bytes((tmp_path / RECORD_NAME).read_bytes()[:40])
    finish(str(tmp_path))
    assert not list(tmp_path.rglob("*.sfx-new"))


def _install_with_a_retired_file(target: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    current = extension_files()
    monkeypatch.setattr(installer, "extension_files", lambda: {**current, "steps/retired.md": b"older\n"})
    installer.install(str(target))
    monkeypatch.setattr(installer, "extension_files", lambda: current)
    monkeypatch.setattr(installer, "_RETIRED_FILES", frozenset({"steps/retired.md"}))


def test_an_upgrade_removes_a_retired_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_with_a_retired_file(tmp_path, monkeypatch)
    installer.install(str(tmp_path))
    written = tree(tmp_path)
    assert set(json.loads(written.pop(RECORD_NAME))["files"]) == set(written)
    assert written == extension_files()


def test_an_older_installation_is_uninstalled_completely(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_with_a_retired_file(tmp_path, monkeypatch)
    installer.uninstall(str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_a_changed_retired_file_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_with_a_retired_file(tmp_path, monkeypatch)
    (tmp_path / "steps/retired.md").write_bytes(b"mine")
    before = tree(tmp_path)
    with pytest.raises(SfxPolicyError) as refused:
        installer.install(str(tmp_path))
    assert refused.value.code == "sfx.ide.changed_file"
    assert tree(tmp_path) == before
