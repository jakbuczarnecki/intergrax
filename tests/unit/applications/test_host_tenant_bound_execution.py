# © Artur Czarnecki. All rights reserved.

"""Binding a host execution to its tenant carries every dependency over."""

from __future__ import annotations

from dataclasses import fields

import pytest
from intergrax.applications._shared.host_tenant_gate import TenantBoundHostTaskExecution
from intergrax.runtime.execution.host_task import HostTaskExecution

pytestmark = pytest.mark.unit


def test_binding_carries_every_host_execution_field() -> None:
    # A field added to HostTaskExecution with a default would otherwise be dropped silently.
    dependencies = {field.name: object() for field in fields(HostTaskExecution)}
    execution = HostTaskExecution(**dependencies)

    bound = TenantBoundHostTaskExecution.bind(execution, tenant_id=" tenant-a ")

    assert bound.__getstate__() == [*dependencies.values(), "tenant-a"]
