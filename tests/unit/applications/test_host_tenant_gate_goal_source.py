# © Artur Czarnecki. All rights reserved.

"""The host tenant gate stays outermost over the accepted goal source, on both entry points."""

from __future__ import annotations

from dataclasses import fields
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.root_execution_launch import RootExecutionLaunchDisposition
from intergrax.runtime.execution.authority.goal_source_composition import with_accepted_goal_source
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.task.host_tenant_gate import HostTenantRefused, TenantBoundHostTaskExecution
from intergrax.runtime.task.task import Task

pytestmark = pytest.mark.unit


def _gated(source: MagicMock) -> TenantBoundHostTaskExecution:
    execution = HostTaskExecution(**{field.name: MagicMock() for field in fields(HostTaskExecution)})
    return TenantBoundHostTaskExecution.bind(with_accepted_goal_source(execution, source), tenant_id="tenant-a")


def test_gate_keeps_the_accepted_goal_source() -> None:
    source = MagicMock()

    assert _gated(source)._accepted_goal_source is source


async def test_foreign_task_is_refused_before_the_goal_source_is_read() -> None:
    source = MagicMock()

    with pytest.raises(HostTenantRefused):
        await _gated(source).execute(Task(tenant_id="tenant-b", user_id="u"))

    assert source.mock_calls == []


async def test_foreign_root_launch_is_denied_before_the_goal_source_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unbound_launch = AsyncMock()
    monkeypatch.setattr(HostTaskExecution, "launch_root_execution", unbound_launch)
    source = MagicMock()

    result = await _gated(source).launch_root_execution(Task(tenant_id="tenant-b", user_id="u"), MagicMock())

    assert result.disposition is RootExecutionLaunchDisposition.DENIED
    unbound_launch.assert_not_awaited()
    assert source.mock_calls == []
