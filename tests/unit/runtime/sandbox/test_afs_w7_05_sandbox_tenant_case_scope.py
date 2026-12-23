# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05-P25 (DF-081) — tenants that differ only in letter case never share a sandbox directory."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.runtime.sandbox.manager import SandboxSessionManager

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_case_differing_tenant_cannot_reattach_a_session(tmp_path: Path) -> None:
    opened = SandboxSessionManager(root=tmp_path).open_or_create(tenant_id="Acme", task_id="task-1")
    assert opened.execute("write_file", {"path": "secret.txt", "content": "Acme only"}).success

    reattached = SandboxSessionManager(root=tmp_path).resolve_session(
        session_id=opened.session_id,
        tenant_id="acme",
        task_id="task-1",
    )

    assert reattached is None, "tenant 'acme' reattached the session of tenant 'Acme'"


def test_case_differing_tenants_get_distinct_directories(tmp_path: Path) -> None:
    manager = SandboxSessionManager(root=tmp_path)
    first = manager.open_or_create(tenant_id="Acme", task_id="task-1")
    second = manager.open_or_create(tenant_id="acme", task_id="task-1")

    assert not first.root.parent.parent.samefile(second.root.parent.parent)


@pytest.mark.parametrize("tenant_id", ["acme", "Acme", "ACME"])
def test_exact_tenant_reattaches_its_own_session(tmp_path: Path, tenant_id: str) -> None:
    opened = SandboxSessionManager(root=tmp_path).open_or_create(tenant_id=tenant_id, task_id="task-1")

    reattached = SandboxSessionManager(root=tmp_path).resolve_session(
        session_id=opened.session_id,
        tenant_id=tenant_id,
        task_id="task-1",
    )

    assert reattached is not None
    assert reattached.root == opened.root
    assert reattached.tenant_id == tenant_id
