# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 — two different tenant and task pairs never share a shadow workspace."""

from __future__ import annotations

import pytest
from intergrax.runtime.workspace.manager import ShadowWorkspaceManager
from intergrax.runtime.workspace.shadow_workspace import ShadowWorkspace

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.fixture
def manager(tmp_path, monkeypatch: pytest.MonkeyPatch) -> ShadowWorkspaceManager:
    """Workspace directories are named apart from the ids, so ids with ':' work on every platform."""
    created: list[ShadowWorkspace] = []

    def _create(cls, base_dir, *, tenant_id: str, task_id: str) -> ShadowWorkspace:
        root = base_dir / f"w{len(created)}"
        root.mkdir(parents=True)
        workspace = ShadowWorkspace(
            workspace_id=f"shadow_{len(created)}",
            root=root,
            tenant_id=tenant_id,
            task_id=task_id,
            created_at_utc="test",
        )
        created.append(workspace)
        return workspace

    monkeypatch.setattr(ShadowWorkspace, "create", classmethod(_create))
    return ShadowWorkspaceManager(root=tmp_path / "shadow")


def test_pairs_that_join_to_the_same_text_get_separate_workspaces(manager: ShadowWorkspaceManager) -> None:
    first = manager.open_or_create(tenant_id="a:b", task_id="c")
    second = manager.open_or_create(tenant_id="a", task_id="b:c")

    assert second is not first
    assert (second.tenant_id, second.task_id) == ("a", "b:c")
    assert manager.active_count == 2


def test_cleanup_for_one_pair_leaves_the_other(manager: ShadowWorkspaceManager) -> None:
    first = manager.open_or_create(tenant_id="a:b", task_id="c")

    assert manager.cleanup_for_task(tenant_id="a", task_id="b:c") is False
    assert manager.get(first.workspace_id) is first


def test_the_same_pair_reuses_its_workspace(manager: ShadowWorkspaceManager) -> None:
    first = manager.open_or_create(tenant_id="a:b", task_id="c")

    assert manager.open_or_create(tenant_id="a:b", task_id="c") is first
    assert manager.cleanup_for_task(tenant_id="a:b", task_id="c") is True
    assert manager.get(first.workspace_id) is None
