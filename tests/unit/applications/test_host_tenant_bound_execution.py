# © Artur Czarnecki. All rights reserved.

"""Binding a host execution to its tenant carries every dependency over."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.harness_registry_authority import RegistryAssemblyMode
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.host_tenant_gate import (
    HOST_TENANT_MISMATCH,
    HostTenantRefused,
    TenantBoundHostTaskExecution,
)
from intergrax.runtime.task.task import Task
from testing_support.builder import MeteringFakeLLMAdapter

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit


def test_binding_carries_every_host_execution_field() -> None:
    # A field added to HostTaskExecution with a default would otherwise be dropped silently.
    dependencies = {field.name: object() for field in fields(HostTaskExecution)}
    execution = HostTaskExecution(**dependencies)

    bound = TenantBoundHostTaskExecution.bind(execution, tenant_id=" tenant-a ")

    assert bound.__getstate__() == [*dependencies.values(), "tenant-a", False]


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


@pytest.mark.parametrize(("require_tenant", "runs"), [(True, False), (False, True)])
async def test_a_blank_host_tenant_is_refused_only_where_a_tenant_is_required(
    monkeypatch: pytest.MonkeyPatch, require_tenant: bool, runs: bool
) -> None:
    unbound_execute = AsyncMock()
    monkeypatch.setattr(HostTaskExecution, "execute", unbound_execute)
    execution = HostTaskExecution(**{field.name: object() for field in fields(HostTaskExecution)})
    bound = TenantBoundHostTaskExecution.bind(execution, tenant_id="  ", require_tenant=require_tenant)
    task = Task(tenant_id="tenant-a", user_id="u")

    if runs:
        await bound.execute(task)
    else:
        with pytest.raises(HostTenantRefused, match="host_tenant_required"):
            await bound.execute(task)

    assert unbound_execute.await_count == (1 if runs else 0)


def _manifest(posture: str) -> ApplicationManifest:
    if posture == "product":
        environment = ApplicationEnvironmentProfile.product_defaults(profile_id="gate.product")
        environment.execution_mode = ExecutionMode.BALANCED
        environment.observability_profile = environment.observability_profile.model_copy(
            update={"otel_enabled": False, "otlp_export_endpoint": "http://127.0.0.1:0/v1/logs"},
        )
        # Capability grants of catalog tools and the online evaluation registry (G-09) already refuse a
        # tenant-less PRODUCT host at composition; a host without both has only the execution gate left.
        environment.evaluation_profile = environment.evaluation_profile.model_copy(
            update={"online_registry_enabled": False, "require_baseline_for_release": False},
        )
    else:
        environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="gate.lab")
    return ApplicationManifest.lab(
        app_id="host_gate_test",
        name="Host Gate Test",
        route_prefix="/v1/host_gate_test",
        env_prefix="HOST_GATE_TEST_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
        environment=environment,
    )


@pytest.mark.parametrize(
    ("posture", "tenant_id", "runs"),
    [("lab", None, True), ("product", None, False), ("product", "tenant-a", True)],
)
async def test_a_composed_product_host_without_a_tenant_runs_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, posture: str, tenant_id: str | None, runs: bool
) -> None:
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    adapter = MeteringFakeLLMAdapter()
    monkeypatch.setattr(
        "intergrax.applications._shared.llm_resolver.resolve_llm_adapter",
        lambda env, agent_override=None, **_: agent_override or adapter,
    )
    manifest = _manifest(posture)
    monkeypatch.setattr(
        "intergrax.applications._shared.declarative_tool_wiring.declarative_catalog_tools_enabled",
        lambda _profile: False,
    )
    registry = AgentRegistry()
    registry.register(EchoAgent())
    runtime = build_harness_host_runtime(
        manifest,
        manifest.environment,
        registry=registry,
        registry_assembly_mode=RegistryAssemblyMode.MANIFEST_DEVELOPMENT,
        document_store=InMemoryDocumentStore(),
        trace_db_path=tmp_path / "trace.db",
        runtime_events_db_path=tmp_path / "events.db",
        tenant_id=tenant_id,
    )
    unbound_execute = AsyncMock()
    monkeypatch.setattr(HostTaskExecution, "execute", unbound_execute)
    task = Task(tenant_id="tenant-a", user_id="u")

    if runs:
        await runtime.execution.execute(task)
    else:
        with pytest.raises(HostTenantRefused, match="host_tenant_required"):
            await runtime.execution.execute(task)

    assert unbound_execute.await_count == (1 if runs else 0)
