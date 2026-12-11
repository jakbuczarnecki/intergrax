# © Artur Czarnecki. All rights reserved.

"""AGENT-CONSOLIDATION-3 harness host registry authority proofs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from intergrax.agent_distribution.roster import EffectiveRosterEntry
from intergrax.applications._shared.acp_session_host_wiring import build_acp_session_host_from_harness
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.harness_registry_authority import (
    HarnessHostRegistryAuthorityError,
    RegistryAssemblyMode,
    resolve_registry_assembly_mode,
)
from intergrax.applications._shared.package_wiring import PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT
from intergrax.applications._shared.production_platform_persistence import (
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications._shared.registry_projection import (
    MaterializedRegistryProjection,
    RegistryProjectionInputBundle,
    build_registry_projection,
)
from intergrax.applications._shared.roster_agent_contract_authority import (
    ManifestAgentContractAuthority,
    materialize_manifest_contract_authority_lab_compat,
)
from intergrax.applications._shared.sandbox_wiring import ENV_SANDBOX_ROOT
from intergrax.applications._shared.wiring import build_manifest_development_registry
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.integrations.registry.reference_document_store import create_reference_in_memory_document_store
from intergrax.runtime.governance.decision_requirement_policy import (
    PermissiveDecisionRequirementPolicy,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)
from tests.unit.applications.task_control_product_host_test_support import (
    durable_execution_continuation_state_store_for_tests,
    in_memory_collaborative_work_repositories_for_tests,
)
from tests.unit.applications.test_registry_projection_ap10 import (
    _APP,
    _ARTIFACT,
    _ENV,
    _ROSTER_A,
    ECHO_BUILDERS,
    _echo_factory,
    _entry,
    _manifest,
    _resolver_from_roster,
    _revision,
    _roster,
)

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


StrictHostKwargs = Callable[[ApplicationManifest], dict[str, Any]]


def _contract_authority(manifest: ApplicationManifest) -> ManifestAgentContractAuthority:
    """Strict hosts need an explicit authority whose contract ids match the roster bindings."""
    snapshots = materialize_manifest_contract_authority_lab_compat(manifest).contracts_by_id
    return ManifestAgentContractAuthority(
        contracts_by_id={
            contract_id: contract.model_copy(update={"id": contract_id}) for contract_id, contract in snapshots.items()
        },
    )


def _strict_environment(*, profile_id: str = _ENV) -> ApplicationEnvironmentProfile:
    env = resolve_reference_production_strict_host_environment(
        ApplicationEnvironmentProfile.product_defaults(profile_id=profile_id),
    )
    # Registry authority proofs bind no external service backend.
    return env.model_copy(
        update={
            # A STRICT host with catalog tools requires explicit dependency concurrency admission.
            "reliability_profile": env.reliability_profile.model_copy(
                update={
                    "dependency_concurrency_admission": tool_dependency_concurrency_admission_configuration("ac3-tool"),
                },
            ),
            # Strict wiring refuses OTLP export without an endpoint (WP2-OBS); no backend is bound, so OTel is off.
            "observability_profile": env.observability_profile.model_copy(
                update={"otel_enabled": False, "otlp_export_endpoint": PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT},
            ),
        },
    )


@pytest.fixture
def strict_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StrictHostKwargs:
    """Infrastructure a STRICT host requires before registry authority is reached."""
    # The reference strict environment binds sandbox tools, which need an explicit guarded root.
    monkeypatch.setenv(ENV_SANDBOX_ROOT, str(tmp_path / "sandbox"))

    def _kwargs(manifest: ApplicationManifest) -> dict[str, Any]:
        return {
            "key_value_cache": SqliteDistributedKVStore(tmp_path / "kv.db"),
            # Strict orchestration needs durable runtime events, which the in-memory trace shortcut disables.
            "trace_db_path": tmp_path / "trace.db",
            "runtime_events_db_path": tmp_path / "events.db",
            "tenant_id": manifest.app_id,
            # No human decision is exercised here.
            "disable_human_decision_persistence": True,
            "document_store": create_reference_in_memory_document_store(),
            "execution_continuation_state_store": durable_execution_continuation_state_store_for_tests(),
            "agent_contract_authority": _contract_authority(manifest),
            "orchestration_decision_requirement_policy": PermissiveDecisionRequirementPolicy(),
            "collaborative_work_repositories": in_memory_collaborative_work_repositories_for_tests(),
        }

    return _kwargs


def _build_projection(*, roster_entries: tuple[EffectiveRosterEntry, ...]) -> MaterializedRegistryProjection:
    roster = _roster(roster_entries)
    manifest = _manifest()
    revision = _revision(
        "rev-ac3",
        roster_revision_id=roster.effective_roster_revision_id or _ROSTER_A,
    )
    bundle = RegistryProjectionInputBundle(
        runtime_revision=revision,
        effective_roster=roster,
        manifest=manifest,
        build_context=ApplicationBuildContext.for_manifest(manifest),
        factory_resolver=_resolver_from_roster(roster),
        builders=ECHO_BUILDERS,
        materialization_artifact_digest=_ARTIFACT,
    )
    return build_registry_projection(bundle)


def test_resolve_registry_assembly_mode_strict_is_revision_bound() -> None:
    env = _strict_environment()
    assert resolve_registry_assembly_mode(env) is RegistryAssemblyMode.REVISION_BOUND


def test_resolve_registry_assembly_mode_lab_is_manifest_development() -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="lab.ac3")
    assert resolve_registry_assembly_mode(env) is RegistryAssemblyMode.MANIFEST_DEVELOPMENT


def test_revision_bound_host_uses_projection_registry_only(strict_host: StrictHostKwargs) -> None:
    manifest = _manifest()
    environment = _strict_environment()
    projection = _build_projection(roster_entries=(_entry("search"),))
    runtime = build_harness_host_runtime(
        manifest,
        environment,
        registry_projection=projection,
        **strict_host(manifest),
    )
    assert runtime.registry.list_agent_ids() == ["search"]
    assert runtime.registry_projection_evidence is not None
    assert runtime.registry_projection_evidence.runtime_revision_id == "rev-ac3"
    assert runtime.registry.list_agent_ids() == ["search"]


def test_manifest_extra_agent_absent_from_revision_bound_nexus_registry(strict_host: StrictHostKwargs) -> None:
    manifest = _manifest()
    environment = _strict_environment()
    projection = _build_projection(roster_entries=(_entry("search"),))
    runtime = build_harness_host_runtime(
        manifest,
        environment,
        registry_projection=projection,
        **strict_host(manifest),
    )
    assert "indexer" in {binding.contract_id for binding in manifest.enabled_agents()}
    assert "indexer" not in runtime.registry.list_agent_ids()
    assert "synthesizer" not in runtime.registry.list_agent_ids()
    assert runtime._owned_declarative_tool_invoker is not None
    # The ACP session path materializes grants for the same revision-bound agent set.
    session_host = build_acp_session_host_from_harness(runtime)
    assert session_host.declarative_tool_invoker is not None


def test_revision_bound_without_projection_fails_closed(strict_host: StrictHostKwargs) -> None:
    manifest = _manifest()
    environment = _strict_environment()
    with pytest.raises(HarnessHostRegistryAuthorityError, match="MaterializedRegistryProjection"):
        build_harness_host_runtime(
            manifest,
            environment,
            **strict_host(manifest),
        )


def test_revision_bound_without_projection_does_not_call_manifest_builder(strict_host: StrictHostKwargs) -> None:
    manifest = _manifest()
    environment = _strict_environment()
    with patch(
        "intergrax.applications._shared.harness_registry_authority.build_manifest_development_registry",
    ) as manifest_builder:
        with pytest.raises(HarnessHostRegistryAuthorityError):
            build_harness_host_runtime(
                manifest,
                environment,
                **strict_host(manifest),
            )
    manifest_builder.assert_not_called()


def test_projection_scope_mismatch_application_id_fails_closed(strict_host: StrictHostKwargs) -> None:
    manifest = _manifest(app_id="host_app")
    environment = _strict_environment(profile_id=_ENV)
    projection = _build_projection(roster_entries=(_entry("search"),))
    mismatched = replace(
        projection,
        evidence=projection.evidence.model_copy(update={"application_id": _APP}),
    )
    with pytest.raises(HarnessHostRegistryAuthorityError, match="application_id"):
        build_harness_host_runtime(
            manifest,
            environment,
            registry_projection=mismatched,
            **strict_host(manifest),
        )


def test_projection_scope_mismatch_environment_id_fails_closed(strict_host: StrictHostKwargs) -> None:
    manifest = _manifest()
    environment = _strict_environment(profile_id="host-env")
    projection = _build_projection(roster_entries=(_entry("search"),))
    with pytest.raises(HarnessHostRegistryAuthorityError, match="application_environment_id"):
        build_harness_host_runtime(
            manifest,
            environment,
            registry_projection=projection,
            **strict_host(manifest),
        )


def test_explicit_manifest_development_mode_builds_from_manifest() -> None:
    manifest = _manifest(
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", factory=_echo_factory)],
        app_id="dev_app",
    )
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="dev_env")
    runtime = build_harness_host_runtime(
        manifest,
        environment,
        registry_assembly_mode=RegistryAssemblyMode.MANIFEST_DEVELOPMENT,
        use_in_memory_trace=True,
    )
    assert runtime.registry.list_agent_ids() == ["echo"]
    assert runtime.registry_projection_evidence is None


def test_build_manifest_development_registry_is_explicit_non_production_path() -> None:
    manifest = ApplicationManifest.lab(
        app_id="inline_dev",
        name="Inline Dev",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", factory=_echo_factory)],
    )
    ctx = ApplicationBuildContext.for_manifest(manifest)
    registry = build_manifest_development_registry(manifest, ctx, builders=ECHO_BUILDERS)
    assert registry.list_agent_ids() == ["echo"]


def test_revision_bound_rejects_anonymous_registry_override(strict_host: StrictHostKwargs) -> None:
    manifest = _manifest()
    environment = _strict_environment()
    projection = _build_projection(roster_entries=(_entry("search"),))
    injected = AgentRegistry()
    with pytest.raises(HarnessHostRegistryAuthorityError, match="anonymous AgentRegistry"):
        build_harness_host_runtime(
            manifest,
            environment,
            registry_projection=projection,
            registry=injected,
            **strict_host(manifest),
        )


def test_revision_bound_rejects_builders_fallback(strict_host: StrictHostKwargs) -> None:
    manifest = _manifest()
    environment = _strict_environment()
    projection = _build_projection(roster_entries=(_entry("search"),))
    with pytest.raises(HarnessHostRegistryAuthorityError, match="builders fallback"):
        build_harness_host_runtime(
            manifest,
            environment,
            registry_projection=projection,
            builders=ECHO_BUILDERS,
            **strict_host(manifest),
        )


def test_strict_environment_infers_revision_bound_without_silent_manifest_fallback(
    strict_host: StrictHostKwargs,
) -> None:
    manifest = _manifest()
    environment = _strict_environment()
    assert environment.execution_mode is ExecutionMode.STRICT
    with pytest.raises(HarnessHostRegistryAuthorityError, match="manifest-only registry fallback"):
        build_harness_host_runtime(
            manifest,
            environment,
            builders=ECHO_BUILDERS,
            **strict_host(manifest),
        )


def test_strict_explicit_manifest_development_override_fails_closed() -> None:
    env = _strict_environment()
    with pytest.raises(
        HarnessHostRegistryAuthorityError,
        match="STRICT execution mode requires revision-bound registry authority",
    ):
        resolve_registry_assembly_mode(
            env,
            explicit=RegistryAssemblyMode.MANIFEST_DEVELOPMENT,
        )


def test_strict_explicit_manifest_development_host_build_fails_without_manifest_builder(
    strict_host: StrictHostKwargs,
) -> None:
    manifest = _manifest()
    environment = _strict_environment()
    with patch(
        "intergrax.applications._shared.harness_registry_authority.build_manifest_development_registry",
    ) as manifest_builder:
        with pytest.raises(HarnessHostRegistryAuthorityError):
            build_harness_host_runtime(
                manifest,
                environment,
                registry_assembly_mode=RegistryAssemblyMode.MANIFEST_DEVELOPMENT,
                **strict_host(manifest),
            )
    manifest_builder.assert_not_called()
