# © Artur Czarnecki. All rights reserved.

"""A generated product host and ``HarnessApplication`` can name the one tenant they serve."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from intergrax.applications._shared import harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.harness import HarnessApplication
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.task.host_tenant_gate import HostTenantRefused
from intergrax.runtime.task.task import Task
from intergrax.scaffold.application_names import ScaffoldApplicationNames
from testing_support.builder import MeteringFakeLLMAdapter
from tests.unit.applications.scaffold_runtime_helper import (
    factory_callable,
    import_scaffold_modules,
    prepare_scaffold_package,
    product_settings_class,
)

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.fixture
def _offline_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    adapter = MeteringFakeLLMAdapter()
    monkeypatch.setattr(
        "intergrax.applications._shared.llm_resolver.resolve_llm_adapter",
        lambda env, agent_override=None, **_: agent_override or adapter,
    )
    monkeypatch.setattr(
        "intergrax.applications._shared.declarative_tool_wiring.declarative_catalog_tools_enabled",
        lambda _profile: False,
    )
    # The echo agent names a harness skill; a skill on a fail-closed host already requires a tenant at composition.
    contract = EchoAgent.get_contract
    monkeypatch.setattr(EchoAgent, "get_contract", lambda agent: contract(agent).model_copy(update={"skills": []}))
    # The shipped harness skill bundle names tools a plain test host does not carry.
    monkeypatch.setattr(
        "intergrax.applications._shared.environment_wiring.validate_capability_dependencies_for_environment",
        lambda *_args, **_kwargs: None,
    )


def _balanced_product(environment: ApplicationEnvironmentProfile) -> ApplicationEnvironmentProfile:
    """The product posture without the parts that need a live backend or that refuse a blank tenant earlier."""
    environment.execution_mode = ExecutionMode.BALANCED
    environment.observability_profile = environment.observability_profile.model_copy(
        update={"otel_enabled": False, "otlp_export_endpoint": "http://127.0.0.1:0/v1/logs"},
    )
    environment.evaluation_profile = environment.evaluation_profile.model_copy(
        update={"online_registry_enabled": False, "require_baseline_for_release": False},
    )
    environment.skill_profile = type(environment.skill_profile)()
    return environment


def _supply_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    """``HarnessApplication`` passes no document store, which PRODUCT central diagnostics require."""
    compose = harness_host_runtime.build_harness_host_runtime

    def _compose(*args: Any, **kwargs: Any) -> Any:
        return compose(*args, document_store=InMemoryDocumentStore(), **kwargs)

    monkeypatch.setattr(harness_host_runtime, "build_harness_host_runtime", _compose)


async def _assert_serves_only(execution: Any, tenant_id: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    ran = AsyncMock()
    monkeypatch.setattr(HostTaskExecution, "execute", ran)
    own = Task(tenant_id="tenant-a", user_id="u")
    if tenant_id is None:
        with pytest.raises(HostTenantRefused, match="host_tenant_required"):
            await execution.execute(own)
        assert ran.await_count == 0
        return
    await execution.execute(own)
    with pytest.raises(HostTenantRefused, match="host_tenant_mismatch"):
        await execution.execute(Task(tenant_id="tenant-b", user_id="u"))
    assert ran.await_count == 1


@pytest.mark.usefixtures("_offline_host")
@pytest.mark.parametrize("tenant_id", [None, "tenant-a"])
async def test_harness_application_serves_the_named_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tenant_id: str | None
) -> None:
    named = {} if tenant_id is None else {"tenant_id": tenant_id}
    application = (
        HarnessApplication("harness_tenant", **named)
        .agents(EchoAgent, contract_id="echo")
        .environment(_balanced_product(ApplicationEnvironmentProfile.product_defaults(profile_id="harness.tenant")))
    )

    _supply_documents(monkeypatch)

    await _assert_serves_only(
        application.build_runtime(
            use_in_memory_trace=False,
            trace_db_path=tmp_path / "trace.db",
            runtime_events_db_path=tmp_path / "events.db",
        ).execution,
        tenant_id,
        monkeypatch,
    )


class _Composed(Exception):
    """Stops the generated factory at composition, with the arguments it composes with."""


@pytest.mark.parametrize(("configured", "named"), [(None, None), ("  ", None), (" tenant-a ", "tenant-a")])
def test_a_generated_product_host_composes_with_the_configured_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, configured: str | None, named: str | None
) -> None:
    """The strict product posture needs live backends, so the proof is what the factory hands to composition."""
    target, pkg, short = prepare_scaffold_package(
        tmp_path, name="tenant_product", profile="product", port=8299, route_prefix="/v1/tenant_product"
    )
    env_prefix = ScaffoldApplicationNames.resolve(short, port=8299).env_prefix
    assert f"# {env_prefix}HOST_TENANT_ID=" in (target / ".env.example").read_text(encoding="utf-8")
    monkeypatch.delenv(f"{env_prefix}HOST_TENANT_ID", raising=False)
    if configured is not None:
        monkeypatch.setenv(f"{env_prefix}HOST_TENANT_ID", configured)
    factory_mod, settings_mod = import_scaffold_modules(pkg)
    composed: dict[str, object] = {}

    def _compose(*_args: object, **kwargs: object) -> object:
        composed.update(kwargs)
        raise _Composed

    monkeypatch.setattr(factory_mod, "build_harness_host_runtime", _compose)
    with pytest.raises(_Composed):
        create = cast("Callable[..., object]", factory_callable(factory_mod, short, product=True))
        create(
            registry_projection=object(),
            settings=product_settings_class(settings_mod, short).from_env(),
            checkpoints_db_path=tmp_path / "checkpoints.db",
        )

    assert composed["tenant_id"] == named
