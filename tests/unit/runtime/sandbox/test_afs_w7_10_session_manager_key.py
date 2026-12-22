# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 — two different tenant and task pairs never share a sandbox session."""

from __future__ import annotations

import pytest
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.sandbox.session import SandboxSession

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.fixture
def manager(tmp_path, monkeypatch: pytest.MonkeyPatch) -> SandboxSessionManager:
    """Session directories are named apart from the ids, so ids with ':' work on every platform."""
    created: list[SandboxSession] = []

    def _create(cls, base_dir, *, tenant_id: str, task_id: str) -> SandboxSession:
        session = SandboxSession(
            session_id=f"sbox_{len(created)}",
            root=base_dir / f"s{len(created)}",
            tenant_id=tenant_id,
            task_id=task_id,
            created_at_utc="test",
        )
        created.append(session)
        return session

    monkeypatch.setattr(SandboxSession, "create", classmethod(_create))
    return SandboxSessionManager(root=tmp_path / "sandbox")


def test_pairs_that_join_to_the_same_text_get_separate_sessions(manager: SandboxSessionManager) -> None:
    first = manager.open_or_create(tenant_id="a:b", task_id="c")
    second = manager.open_or_create(tenant_id="a", task_id="b:c")

    assert second is not first
    assert (second.tenant_id, second.task_id) == ("a", "b:c")
    assert manager.active_count == 2


def test_cleanup_for_one_pair_leaves_the_other(manager: SandboxSessionManager) -> None:
    first = manager.open_or_create(tenant_id="a:b", task_id="c")

    assert manager.cleanup_for_task(tenant_id="a", task_id="b:c") is False
    assert manager.get(first.session_id) is first


def test_the_same_pair_reuses_its_session(manager: SandboxSessionManager) -> None:
    first = manager.open_or_create(tenant_id="a:b", task_id="c")

    assert manager.open_or_create(tenant_id="a:b", task_id="c") is first
    assert manager.cleanup_for_task(tenant_id="a:b", task_id="c") is True
    assert manager.get(first.session_id) is None
