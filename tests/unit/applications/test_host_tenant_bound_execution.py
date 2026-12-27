# © Artur Czarnecki. All rights reserved.

"""Binding a host execution to its tenant carries every dependency over."""

from __future__ import annotations

from dataclasses import fields
from unittest.mock import AsyncMock

import pytest
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.task.host_tenant_gate import (
    HOST_TENANT_MISMATCH,
    HostTenantRefused,
    TenantBoundHostTaskExecution,
)
from intergrax.runtime.task.task import Task

pytestmark = pytest.mark.unit


def test_binding_carries_every_host_execution_field() -> None:
    # A field added to HostTaskExecution with a default would otherwise be dropped silently.
    dependencies = {field.name: object() for field in fields(HostTaskExecution)}
    execution = HostTaskExecution(**dependencies)

    bound = TenantBoundHostTaskExecution.bind(execution, tenant_id=" tenant-a ")

    assert bound.__getstate__() == [*dependencies.values(), "tenant-a"]


def _bound_execution(monkeypatch: pytest.MonkeyPatch) -> tuple[TenantBoundHostTaskExecution, AsyncMock]:
    # Only the unbound execution behind the gate is replaced; the gate itself is real.
    unbound_execute = AsyncMock()
    monkeypatch.setattr(HostTaskExecution, "execute", unbound_execute)
    execution = HostTaskExecution(**{field.name: object() for field in fields(HostTaskExecution)})
    return TenantBoundHostTaskExecution.bind(execution, tenant_id="tenant-a"), unbound_execute


@pytest.mark.parametrize("task_tenant_id", ["tenant-b", ""], ids=["foreign", "empty"])
async def test_bound_execution_refuses_a_task_of_another_tenant(
    monkeypatch: pytest.MonkeyPatch,
    task_tenant_id: str,
) -> None:
    bound, unbound_execute = _bound_execution(monkeypatch)
    # ``model_copy`` skips validation, which would refuse an empty tenant before the gate.
    task = Task(tenant_id="tenant-a", user_id="u").model_copy(update={"tenant_id": task_tenant_id})

    with pytest.raises(HostTenantRefused, match=HOST_TENANT_MISMATCH):
        await bound.execute(task)

    unbound_execute.assert_not_awaited()


async def test_bound_execution_runs_a_task_of_the_host_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    bound, unbound_execute = _bound_execution(monkeypatch)
    task = Task(tenant_id="tenant-a", user_id="u")

    await bound.execute(task)

    assert unbound_execute.await_args is not None
    assert unbound_execute.await_args.args == (task,)
