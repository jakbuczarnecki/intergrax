# © Artur Czarnecki. All rights reserved.

import subprocess
import sys

import pytest
from intergrax.runtime.workspace.manager import ShadowWorkspaceManager
from intergrax.runtime.workspace.shadow_workspace import ShadowWorkspace

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_shadow_workspace_write_read_and_manifest(tmp_path):
    workspace = ShadowWorkspace.create(
        tmp_path,
        tenant_id="t1",
        task_id="task-1",
    )
    artifact = workspace.write_text("notes/summary.txt", "hello shadow")
    assert artifact.relative_path == "notes/summary.txt"
    assert workspace.read_text("notes/summary.txt") == "hello shadow"

    manifest = workspace.manifest()
    assert manifest.artifact_count == 1
    assert manifest.artifacts[0].sha256 == artifact.sha256


def test_shadow_workspace_snapshot_and_rollback(tmp_path):
    workspace = ShadowWorkspace.create(
        tmp_path,
        tenant_id="t1",
        task_id="task-2",
    )
    workspace.write_text("v1.txt", "version one")
    snapshot = workspace.snapshot()

    workspace.write_text("v1.txt", "version two")
    workspace.write_text("extra.txt", "extra")
    assert workspace.read_text("v1.txt") == "version two"

    workspace.rollback(snapshot)
    assert workspace.read_text("v1.txt") == "version one"
    assert {artifact.relative_path for artifact in workspace.list_artifacts()} == {"v1.txt"}


def test_shadow_workspace_rejects_unsafe_paths(tmp_path):
    workspace = ShadowWorkspace.create(
        tmp_path,
        tenant_id="t1",
        task_id="task-3",
    )
    with pytest.raises(ValueError):
        workspace.write_text("../escape.txt", "nope")


def test_shadow_workspace_manager_cleanup(tmp_path):
    manager = ShadowWorkspaceManager(root=tmp_path)
    workspace = manager.open_or_create(tenant_id="t1", task_id="task-4")
    workspace.write_text("data.txt", "persist")
    assert workspace.exists_on_disk()

    assert manager.cleanup(workspace.workspace_id) is True
    assert not workspace.exists_on_disk()
    assert manager.get(workspace.workspace_id) is None


_ESCAPING_PATHS = [
    "/etc/x.txt",
    "\\evil.txt",
    "C:evil",
    "C:\\evil",
    "//host/share/x",
    "a/../../x",
    "..\\x",
    "a\\..\\..\\x",
    "",
    "   ",
    ".",
    "a\x00b",
]


def _symlink_or_skip(link, target, *, directory):
    try:
        link.symlink_to(target, target_is_directory=directory)
        return
    except (OSError, NotImplementedError):
        pass
    if directory and sys.platform == "win32":
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if done.returncode == 0:
            return
    pytest.skip("OS refuses link creation")


@pytest.mark.parametrize("bad", _ESCAPING_PATHS)
def test_shadow_workspace_refuses_escaping_paths_everywhere(tmp_path, bad):
    workspace = ShadowWorkspace.create(tmp_path, tenant_id="t1", task_id="neg")
    for call in (
        lambda: workspace.write_text(bad, "x"),
        lambda: workspace.write_artifact_bytes(bad, b"x"),
        lambda: workspace.read_text(bad),
        lambda: workspace.read_artifact_bytes(bad),
        lambda: workspace.delete_file(bad),
    ):
        with pytest.raises(ValueError):
            call()
    assert list(tmp_path.rglob("evil*")) == []


@pytest.mark.parametrize("good", ["a.txt", "notes/b.txt", "deep/er/c.txt", "win\\style\\d.txt"])
def test_shadow_workspace_accepts_valid_relative_paths(tmp_path, good):
    workspace = ShadowWorkspace.create(tmp_path, tenant_id="t1", task_id="pos")
    artifact = workspace.write_text(good, "ok")
    assert artifact.relative_path == good.replace("\\", "/")
    assert workspace.read_text(good) == "ok"
    assert workspace.delete_file(good) is True


def test_shadow_workspace_refuses_directory_link_escape(tmp_path):
    workspace = ShadowWorkspace.create(tmp_path, tenant_id="t1", task_id="link")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    _symlink_or_skip(workspace.root / "lnk", outside, directory=True)
    with pytest.raises(ValueError):
        workspace.write_text("lnk/new.txt", "x")
    with pytest.raises(ValueError):
        workspace.read_text("lnk/secret.txt")
    with pytest.raises(ValueError):
        workspace.delete_file("lnk/secret.txt")
    assert not (outside / "new.txt").exists()
    assert (outside / "secret.txt").exists()
    assert all(a.relative_path != "lnk/secret.txt" for a in workspace.list_artifacts())
    assert "lnk/secret.txt" not in workspace.snapshot().files


def test_shadow_workspace_refuses_file_link_escape(tmp_path):
    workspace = ShadowWorkspace.create(tmp_path, tenant_id="t1", task_id="flink")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    _symlink_or_skip(workspace.root / "f.txt", outside, directory=False)
    with pytest.raises(ValueError):
        workspace.read_text("f.txt")
    with pytest.raises(ValueError):
        workspace.write_text("f.txt", "overwrite")
    assert outside.read_text(encoding="utf-8") == "secret"
    assert workspace.list_artifacts() == []
    assert workspace.snapshot().files == {}
