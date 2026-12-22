# © Artur Czarnecki. All rights reserved.

"""Reference production lifecycle launcher proofs (AGENT-CONSOLIDATION-3-FIX-4)."""

from __future__ import annotations

import dataclasses
import os
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.harness_registry_authority import HarnessHostRegistryAuthorityError
from intergrax.applications._shared.notification_wiring import resolve_host_notification_adapter
from intergrax.applications._shared.package_wiring import package_gate_memory_admission_evidence
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.applications._shared.production_host_composition import (
    bootstrap_production_registry_projection,
)
from intergrax.applications._shared.production_platform_persistence import (
    resolve_harness_host_profile_persistence_kwargs_from_composition,
    resolve_reference_production_strict_host_environment,
)
from intergrax.applications._shared.production_process_composition import (
    create_reference_production_process_composition,
)
from intergrax.applications._shared.reference_production_governance_wiring import (
    wire_governed_reference_production_launcher,
)
from intergrax.applications._shared.reference_production_lifecycle import (
    ReferenceProductionLifecycleLauncher,
)
from intergrax.applications._shared.reference_runtime_materialization import (
    prepare_reference_runtime_materialization,
)
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.registry_projection_input_bundle import (
    build_reference_activation_request,
    build_reference_registry_projection_input_bundle,
    reference_admission_mutation_id,
)
from intergrax.applications._shared.roster_agent_contract_authority import (
    StrictAgentContractAuthorityError,
)
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.memory.contracts.provider_admission import MemoryProviderAdmissionError
from intergrax.runtime.execution.continuation.durable_serialized_seal_store import (
    SerializedSealExecutionContinuationStateStore,
)

from research_application.host.agent_builders import RESEARCH_AGENT_BUILDERS
from research_application.host.environment_profile import ResearchHostConfigurationError
from research_application.host.factory import create_research_backend_app

# The host entry point runs load_dotenv() at import; a developer .env must not leak into later tests.
with patch.dict(os.environ):
    from research_application.host.main import create_research_process_app
from research_application.host.orchestration_decision_requirement_policy import (
    resolve_research_harness_orchestration_decision_requirement_policy,
)
from research_application.host.reference_lifecycle_input import build_research_reference_lifecycle_input
from research_application.host.settings import ResearchBackendSettings
from research_application.host.wiring import build_research_environment_profile
from research_application.manifest import RESEARCH_APPLICATION_MANIFEST

pytestmark = [pytest.mark.unit, pytest.mark.gate]


_STATE_STORES: list[SerializedSealExecutionContinuationStateStore] = []


@pytest.fixture(autouse=True)
def _research_host_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("RESEARCH_HOST_TENANT_ID", "tenant-lifecycle")
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", "synthetic-lifecycle-launcher-secret")
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")
    monkeypatch.setenv("RESEARCH_VECTOR_STORE", "chroma")
    monkeypatch.setenv("INTERGRAX_CHROMA_MODE", "embedded")
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("RESEARCH_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("RESEARCH_LLM_MODEL", "llama3.1")
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setenv("RESEARCH_OBSERVABILITY_OTLP_ENDPOINT", "http://127.0.0.1:4318")
    monkeypatch.setenv("INTERGRAX_CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    monkeypatch.setenv("RESEARCH_CONTINUATION_STATE_FILE", str(tmp_path / "continuation.state"))
    yield
    while _STATE_STORES:
        _STATE_STORES.pop().close()


def _composition():
    store = open_production_execution_continuation_state_store(
        Path(os.environ["RESEARCH_CONTINUATION_STATE_FILE"]).with_name(f"c{len(_STATE_STORES)}.state"),
        missing_file_policy="empty",
    )
    _STATE_STORES.append(store)
    composition = create_reference_production_process_composition(
        execution_continuation_state_store=store,
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )
    # The reference launcher refuses NOT_COMPOSED trust admission (W-09), so the lifecycle tests
    # compose a trust admission that admits (this suite does not test trust verdicts).
    admitting_runtime = SimpleNamespace(
        admin_service=SimpleNamespace(assert_revision_trust_admissible=lambda _revision: None),
    )
    return dataclasses.replace(composition, agent_capability_runtime=admitting_runtime)


def _governed_launcher(
    composition,
    *,
    settings: ResearchBackendSettings | None = None,
    application_id: str | None = None,
    application_environment_id: str | None = None,
) -> tuple[ReferenceProductionLifecycleLauncher, object]:
    resolved_settings = settings or ResearchBackendSettings.from_env()
    manifest = RESEARCH_APPLICATION_MANIFEST
    if application_id is not None:
        manifest = manifest.model_copy(update={"app_id": application_id})
    env = manifest.environment or build_research_environment_profile(resolved_settings)
    if application_environment_id is not None:
        env = env.model_copy(update={"profile_id": application_environment_id})
    return wire_governed_reference_production_launcher(composition, env)


def _deploy_launcher(
    launcher: ReferenceProductionLifecycleLauncher,
    projection_input,
    activation_request,
    *,
    principal,
):
    prepare_reference_runtime_materialization(
        launcher.process_composition.agent_platform_runtime.stores,
        projection_input,
        artifact_locator=activation_request.artifact_locator,
    )
    return launcher.deploy_and_activate(
        projection_input,
        activation_request,
        principal=principal,
        admission_mutation_id=reference_admission_mutation_id(projection_input.runtime_revision.runtime_revision_id),
    )


def _deploy_and_activate(
    composition,
    projection_input,
    activation_request,
    *,
    settings: ResearchBackendSettings | None = None,
    application_id: str | None = None,
    application_environment_id: str | None = None,
):
    launcher, governance = _governed_launcher(
        composition,
        settings=settings,
        application_id=application_id,
        application_environment_id=application_environment_id,
    )
    prepare_reference_runtime_materialization(
        composition.agent_platform_runtime.stores,
        projection_input,
        artifact_locator=activation_request.artifact_locator,
    )
    return launcher.deploy_and_activate(
        projection_input,
        activation_request,
        principal=governance.principal,
        admission_mutation_id=reference_admission_mutation_id(projection_input.runtime_revision.runtime_revision_id),
    )


def _research_bundle(
    settings: ResearchBackendSettings,
    *,
    revision_id: str,
    application_id: str | None = None,
    application_environment_id: str | None = None,
    enabled_contract_ids: tuple[str, ...] | None = ("research",),
):
    manifest = RESEARCH_APPLICATION_MANIFEST
    if application_id is not None:
        manifest = manifest.model_copy(update={"app_id": application_id})
    env = build_research_environment_profile(settings)
    if application_environment_id is not None:
        env = env.model_copy(update={"profile_id": application_environment_id})
    return build_reference_registry_projection_input_bundle(
        manifest,
        env,
        builders=RESEARCH_AGENT_BUILDERS,
        runtime_revision_id=revision_id,
        enabled_contract_stems=frozenset(enabled_contract_ids) if enabled_contract_ids else None,
        settings=settings,
        tenant_id=settings.host_tenant_id or None,
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )


def _seed_active_projection_without_activation(
    *,
    serving_store,
    projection_store,
    application_id: str,
    application_environment_id: str,
    projection: MaterializedRegistryProjection,
) -> None:
    projection_store.put(projection)
    serving_store.atomic_swap_serving_revision(
        application_id=application_id,
        application_environment_id=application_environment_id,
        expected_current_revision_id=None,
        expected_pointer_revision=0,
        new_revision_id=projection.evidence.runtime_revision_id,
        prior_revision_id=None,
        committed_at=datetime.now(UTC),
    )


def test_reference_lifecycle_research_e2e_without_seed_helper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "test-lifecycle-launcher-key")
    # STRICT requires an explicit events store path named by the deployment.
    monkeypatch.setenv("RESEARCH_RUNTIME_EVENTS_DB_PATH", str(tmp_path / "events.db"))
    settings = ResearchBackendSettings.from_env()
    composition = _composition()
    projection_input, activation_request = build_research_reference_lifecycle_input(
        settings,
        runtime_revision_id="rev-lifecycle-e2e",
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )
    digests = projection_input.runtime_revision.installed_agent_package_digests
    assert len(set(digests)) == 2
    launcher, governance = _governed_launcher(composition, settings=settings)
    result = _deploy_launcher(
        launcher,
        projection_input,
        activation_request,
        principal=governance.principal,
    )

    manifest = RESEARCH_APPLICATION_MANIFEST
    env = build_research_environment_profile(settings)
    resolved = bootstrap_production_registry_projection(
        application_id=manifest.app_id,
        application_environment_id=env.profile_id,
        stores=composition.agent_platform_runtime.stores,
    )
    assert result.runtime_revision_id == "rev-lifecycle-e2e"
    assert resolved.evidence.runtime_revision_id == "rev-lifecycle-e2e"
    assert resolved.agent_registry.list_agent_ids() == ["research", "research-summary"]

    app = create_research_process_app(process_composition=composition)
    runtime = _strict_research_runtime(composition, settings, resolved)
    assert runtime.registry_projection_evidence.runtime_revision_id == "rev-lifecycle-e2e"
    assert runtime.registry.list_agent_ids() == ["research", "research-summary"]
    assert app is not None
    assert launcher.process_composition is composition
    with TestClient(app):
        pass
    runtime.close()


def _strict_research_runtime(composition, settings: ResearchBackendSettings, resolved: MaterializedRegistryProjection):
    """Strict Research harness runtime bound to one activated revision."""
    manifest = RESEARCH_APPLICATION_MANIFEST
    env = build_research_environment_profile(settings)
    strict_env = resolve_reference_production_strict_host_environment(env)
    projection_authority = composition.agent_platform_runtime.registry_projection_authority
    persistence = resolve_harness_host_profile_persistence_kwargs_from_composition(
        production_mode=strict_env.execution_mode.value == "strict",
        composition=composition,
    )
    return build_harness_host_runtime(
        manifest.model_copy(update={"environment": strict_env}),
        strict_env,
        settings=settings,
        registry_projection=resolved,
        document_store=persistence.document_store,
        key_value_cache=persistence.key_value_cache,
        # STRICT requires explicit persistence paths; the scratch directory stays outside the repository.
        runtime_events_db_path=Path(tempfile.mkdtemp(prefix="lifecycle-launcher-")) / "events.db",
        tenant_id=settings.host_tenant_id,
        agent_contract_authority=projection_authority.roster_contract_authority_for(
            resolved=projection_authority.require_for_revision(
                application_id=manifest.app_id,
                application_environment_id=env.profile_id,
                runtime_revision_id=resolved.evidence.runtime_revision_id,
            ),
            manifest=manifest,
        ),
        execution_continuation_state_store=composition.execution_continuation_state_store,
        memory_admission_evidence=composition.memory_admission_evidence,
        notification_adapter=resolve_host_notification_adapter(
            strict_env,
            integration_profile=strict_env.integration_profile,
        ),
        disable_human_decision_persistence=True,
        orchestration_decision_requirement_policy=resolve_research_harness_orchestration_decision_requirement_policy(
            None
        ),
    )


def test_strict_research_host_refuses_roster_missing_a_manifest_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "test-lifecycle-launcher-key")
    settings = ResearchBackendSettings.from_env()
    composition = _composition()
    projection_input, activation_request = build_research_reference_lifecycle_input(
        settings,
        runtime_revision_id="rev-lifecycle-partial",
        enabled_contract_ids=("research",),
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )
    launcher, governance = _governed_launcher(composition, settings=settings)
    _deploy_launcher(launcher, projection_input, activation_request, principal=governance.principal)

    with pytest.raises(StrictAgentContractAuthorityError, match="research-summary"):
        create_research_process_app(process_composition=composition)


def test_fresh_composition_serve_without_activation_fails() -> None:
    composition = _composition()
    with pytest.raises(HarnessHostRegistryAuthorityError, match="no active traffic-serving"):
        create_research_process_app(process_composition=composition)


def test_projection_without_activation_pointer_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = ResearchBackendSettings.from_env()
    composition = _composition()
    projection_input, _ = build_research_reference_lifecycle_input(
        settings,
        runtime_revision_id="rev-projection-only",
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )
    from intergrax.applications._shared.registry_projection import build_registry_projection

    projection = build_registry_projection(projection_input)
    stores = composition.agent_platform_runtime.stores
    stores.registry_projection_store.put(projection)
    manifest = RESEARCH_APPLICATION_MANIFEST
    env = manifest.environment or build_research_environment_profile(settings)
    with pytest.raises(HarnessHostRegistryAuthorityError, match="no active traffic-serving"):
        bootstrap_production_registry_projection(
            application_id=manifest.app_id,
            application_environment_id=env.profile_id,
            stores=stores,
        )


def test_serving_pointer_without_projection_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = ResearchBackendSettings.from_env()
    composition = _composition()
    projection_input, activation_request = build_research_reference_lifecycle_input(
        settings,
        runtime_revision_id="rev-missing-projection",
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )
    launcher, governance = _governed_launcher(composition, settings=settings)
    _deploy_launcher(
        launcher,
        projection_input,
        activation_request,
        principal=governance.principal,
    )
    stores = composition.agent_platform_runtime.stores
    stores.registry_projection_store.put(
        launcher.services.projection_coordinator.get_projection("rev-missing-projection")
    )
    # Remove projection while serving pointer still references revision.
    stores.registry_projection_store._projections.clear()  # noqa: SLF001
    manifest = RESEARCH_APPLICATION_MANIFEST
    env = manifest.environment or build_research_environment_profile(settings)
    with pytest.raises(HarnessHostRegistryAuthorityError, match="registry projection missing"):
        bootstrap_production_registry_projection(
            application_id=manifest.app_id,
            application_environment_id=env.profile_id,
            stores=stores,
        )


def test_app_env_mismatch_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = ResearchBackendSettings.from_env()
    composition = _composition()
    projection_input, activation_request = build_research_reference_lifecycle_input(
        settings,
        runtime_revision_id="rev-env-mismatch",
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )
    result = _deploy_and_activate(composition, projection_input, activation_request, settings=settings)
    stores = composition.agent_platform_runtime.stores
    stores.serving_store.atomic_swap_serving_revision(
        application_id="legal",
        application_environment_id="prod",
        expected_current_revision_id=None,
        expected_pointer_revision=0,
        new_revision_id=result.runtime_revision_id,
        prior_revision_id=None,
        committed_at=datetime.now(UTC),
    )
    with pytest.raises(HarnessHostRegistryAuthorityError, match="does not match requested"):
        bootstrap_production_registry_projection(
            application_id="legal",
            application_environment_id="prod",
            stores=stores,
        )


def test_cross_composition_serve_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = ResearchBackendSettings.from_env()
    composition_a = _composition()
    composition_b = _composition()
    projection_input, activation_request = build_research_reference_lifecycle_input(
        settings,
        runtime_revision_id="rev-cross-composition",
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )
    _deploy_and_activate(composition_a, projection_input, activation_request, settings=settings)
    with pytest.raises(HarnessHostRegistryAuthorityError, match="no active traffic-serving"):
        create_research_process_app(process_composition=composition_b)


def test_multi_app_same_composition(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = ResearchBackendSettings.from_env()
    composition = _composition()
    launcher, governance = _governed_launcher(composition, settings=settings)
    research_bundle = _research_bundle(settings, revision_id="rev-multi-a")
    legal_bundle = _research_bundle(
        settings,
        revision_id="rev-multi-b",
        application_id="legal",
        application_environment_id="prod",
    )
    _deploy_launcher(
        launcher,
        research_bundle,
        build_reference_activation_request(research_bundle),
        principal=governance.principal,
    )
    legal_launcher, legal_governance = _governed_launcher(
        composition,
        settings=settings,
        application_id="legal",
        application_environment_id="prod",
    )
    _deploy_launcher(
        legal_launcher,
        legal_bundle,
        build_reference_activation_request(legal_bundle),
        principal=legal_governance.principal,
    )
    stores = composition.agent_platform_runtime.stores
    research_manifest = RESEARCH_APPLICATION_MANIFEST
    research_env = research_manifest.environment or build_research_environment_profile(settings)
    resolved_a = bootstrap_production_registry_projection(
        application_id=research_manifest.app_id,
        application_environment_id=research_env.profile_id,
        stores=stores,
    )
    resolved_b = bootstrap_production_registry_projection(
        application_id="legal",
        application_environment_id="prod",
        stores=stores,
    )
    assert resolved_a.evidence.runtime_revision_id == "rev-multi-a"
    assert resolved_b.evidence.runtime_revision_id == "rev-multi-b"


def test_lifecycle_and_serving_share_store_instances() -> None:
    composition = _composition()
    services = ReferenceProductionLifecycleLauncher(composition).services
    stores = composition.agent_platform_runtime.stores
    assert services.activation_service._serving_store is stores.serving_store  # noqa: SLF001
    assert services.projection_coordinator._projection_store is stores.registry_projection_store  # noqa: SLF001


def test_strict_research_host_refuses_missing_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESEARCH_HOST_TENANT_ID", "")
    monkeypatch.setenv("INTERGRAX_LLM_PROVIDER", "ollama")
    with pytest.raises(ResearchHostConfigurationError, match="RESEARCH_HOST_TENANT_ID"):
        create_research_backend_app(registry_projection=None, process_composition=_composition())


def test_strict_research_host_refuses_missing_continuation_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_LLM_PROVIDER", "ollama")
    with pytest.raises(ResearchHostConfigurationError, match="continuation store"):
        create_research_backend_app(
            registry_projection=None,
            process_composition=create_reference_production_process_composition(),
        )


def test_strict_research_host_refuses_beta_vector_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESEARCH_VECTOR_STORE", "inmemory")
    with pytest.raises(IntegrationConfigurationError, match="'inmemory' has catalog status beta"):
        build_research_reference_lifecycle_input(ResearchBackendSettings.from_env())


def test_strict_research_input_without_memory_evidence_is_refused() -> None:
    with pytest.raises(MemoryProviderAdmissionError, match="qualification_evidence_missing"):
        build_research_reference_lifecycle_input(ResearchBackendSettings.from_env())
