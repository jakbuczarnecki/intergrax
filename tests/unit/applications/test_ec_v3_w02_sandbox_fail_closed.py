# © Artur Czarnecki. All rights reserved.

"""T-IGX-074-A (EC-V3-W02) package-gate sandbox qualification isolation and fail-closed posture."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.package_wiring import (
    PACKAGE_GATE_TENANT_ID,
    build_application_package,
    package_gate_environment,
    package_gate_integration_profile,
    package_gate_metadata_environment,
    package_gate_qualification,
    release_all_package_gate_qualifications,
)
from intergrax.applications._shared.sandbox_wiring import (
    SandboxCompositionError,
    product_requires_sandbox,
    wire_sandbox_sessions,
)
from intergrax.applications.contracts.application_host import ApplicationFeatures, ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.contracts.sandbox_profile import SandboxProfile
from intergrax.integrations.contracts.base import IntegrationCategory, IntegrationStatus
from intergrax.integrations.contracts.ref import normalize_integration_binding
from intergrax.integrations.contracts.shipped_manifests import INMEMORY, QDRANT
from intergrax.integrations.registry.bootstrap import register_default_integrations, reset_default_integrations_state
from intergrax.integrations.registry.catalog import clear_catalog, iter_entries
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.rag.embedding.contracts.runtime_binding import EmbeddingProviderConfigurationError
from intergrax.tools.contracts.tool_profile import ToolProfile
from intergrax.tools.registry.bootstrap import register_default_tools, reset_default_tools_bootstrap
from intergrax.tools.registry.catalog import (
    UnknownToolBundleError,
    clear_tool_catalog,
    get_bundle,
    is_tool_bundle_registered,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TOOLS = ["sandbox.exec", "workspace.write_file"]


def _strict_product_manifest() -> ApplicationManifest:
    env = ApplicationEnvironmentProfile.product_defaults(tool_ids=_TOOLS)
    env = env.model_copy(
        update={
            "integration_profile": env.integration_profile.model_copy(
                update={"embedding_provider": normalize_integration_binding("ollama")},
            ),
            "sandbox": SandboxProfile(enable_exec_tool=True),
            "observability_profile": env.observability_profile.model_copy(
                update={"otlp_export_endpoint": ""},
            ),
        },
    )
    return ApplicationManifest(
        app_id="ecv3_gate_host",
        name="ECV3 Gate Host",
        description="",
        version="0.1.0",
        profile=ApplicationProfile.PRODUCT,
        route_prefix="/v1/ecv3",
        env_prefix="ECV3_",
        default_host="127.0.0.1",
        default_port=8090,
        default_capability=None,
        agents=[],
        integration_profile=IntegrationProfile.lab(),
        features=ApplicationFeatures.lab_defaults(),
        environment=env,
    )


def test_package_gate_qualification_runs_use_isolated_sandbox_roots() -> None:
    manifest = _strict_product_manifest()
    source = manifest.resolved_environment()
    with package_gate_qualification(source) as first:
        with package_gate_qualification(source) as second:
            first_root = first.composition_env.sandbox
            second_root = second.composition_env.sandbox
            assert first_root is not None and second_root is not None
            assert first_root.root != second_root.root
            assert first_root.root is not None
            assert first_root.root.is_dir()
            assert first_root.root.name.startswith("igx-package-gate-sandbox-")
    release_all_package_gate_qualifications()


def test_package_gate_qualification_cleans_up_on_success(tmp_path: Path) -> None:
    manifest = _strict_product_manifest()
    source = manifest.resolved_environment()
    with package_gate_qualification(source) as run:
        root = run.composition_env.sandbox
        assert root is not None and root.root is not None
        tracked = root.root
        assert tracked.is_dir()
    assert not tracked.exists()


def test_package_gate_qualification_cleans_up_on_exception(tmp_path: Path) -> None:
    manifest = _strict_product_manifest()
    source = manifest.resolved_environment()
    tracked: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with package_gate_qualification(source) as run:
            sandbox = run.composition_env.sandbox
            assert sandbox is not None and sandbox.root is not None
            tracked = sandbox.root
            raise RuntimeError("boom")
    assert tracked is not None
    assert not tracked.exists()


def test_package_gate_metadata_preserves_source_sandbox_policy() -> None:
    explicit_root = Path("/tmp/explicit-sandbox-root")
    source = _with_embedding_binding(ApplicationEnvironmentProfile.product_defaults(tool_ids=_TOOLS), "ollama")
    source = source.model_copy(
        update={
            "sandbox": SandboxProfile(root=explicit_root, enable_exec_tool=False),
        },
    )
    metadata = package_gate_metadata_environment(source)
    assert metadata.sandbox == source.sandbox
    gate = package_gate_environment(source)
    assert gate.sandbox is not None
    assert gate.sandbox.root == explicit_root
    assert gate.sandbox.enable_exec_tool is False


def _env_with_posture(
    base: ApplicationEnvironmentProfile,
    *,
    profile: ApplicationProfile,
    mode: ExecutionMode,
) -> ApplicationEnvironmentProfile:
    meta = base.meta.model_copy(update={"application_profile": profile, "execution_mode": mode})
    return base.model_copy(update={"meta": meta})


def test_package_gate_integration_profile_lab_balanced_uses_inmemory_vector_store() -> None:
    env = _env_with_posture(
        ApplicationEnvironmentProfile.lab_defaults(),
        profile=ApplicationProfile.LAB,
        mode=ExecutionMode.BALANCED,
    )
    profile = package_gate_integration_profile(env)
    assert profile.vector_store is not None
    assert profile.vector_store.resolved_slug() == INMEMORY.slug
    assert not profile.options


def _with_embedding_binding(env: ApplicationEnvironmentProfile, slug: str) -> ApplicationEnvironmentProfile:
    profile = env.integration_profile.model_copy(
        update={"embedding_provider": normalize_integration_binding(slug)},
    )
    return env.model_copy(update={"integration_profile": profile})


def test_package_gate_integration_profile_lab_strict_uses_stable_qdrant() -> None:
    env = _with_embedding_binding(
        _env_with_posture(
            ApplicationEnvironmentProfile.lab_defaults(),
            profile=ApplicationProfile.LAB,
            mode=ExecutionMode.STRICT,
        ),
        "ollama",
    )
    profile = package_gate_integration_profile(env)
    assert profile.vector_store is not None
    assert profile.vector_store.resolved_slug() == QDRANT.slug
    qdrant_options = (profile.options or {}).get(QDRANT.slug) or {}
    assert qdrant_options.get("tenant_id") == PACKAGE_GATE_TENANT_ID
    assert profile.embedding_provider is not None
    assert profile.embedding_provider.resolved_slug() == "ollama"


def test_package_gate_integration_profile_strict_without_explicit_embedding_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("INTERGRAX_INTEGRATION_EMBEDDING_PROVIDER", raising=False)
    env = _env_with_posture(
        ApplicationEnvironmentProfile.lab_defaults(),
        profile=ApplicationProfile.LAB,
        mode=ExecutionMode.STRICT,
    )
    assert env.integration_profile.embedding_provider is None
    with pytest.raises(EmbeddingProviderConfigurationError):
        package_gate_integration_profile(env)


def test_package_gate_integration_profile_strict_uses_explicit_embedding_binding() -> None:
    env = _with_embedding_binding(
        _env_with_posture(
            ApplicationEnvironmentProfile.lab_defaults(),
            profile=ApplicationProfile.LAB,
            mode=ExecutionMode.STRICT,
        ),
        "openai",
    )
    profile = package_gate_integration_profile(env)
    assert profile.embedding_provider is not None
    assert profile.embedding_provider.resolved_slug() == "openai"


def test_package_gate_metadata_strict_integration_profile_uses_stable_vector_store() -> None:
    clear_catalog()
    reset_default_integrations_state()
    register_default_integrations(preset="full")
    try:
        product_env = _with_embedding_binding(
            ApplicationEnvironmentProfile.product_defaults(tool_ids=_TOOLS),
            "ollama",
        )
        profile = package_gate_integration_profile(product_env)
        assert profile.vector_store is not None
        assert profile.vector_store.resolved_slug() == QDRANT.slug
        qdrant_options = (profile.options or {}).get(QDRANT.slug) or {}
        assert qdrant_options.get("tenant_id") == PACKAGE_GATE_TENANT_ID
        beta_slugs = {
            entry.slug
            for entry in iter_entries()
            if IntegrationCategory.VECTOR_STORE in entry.categories and entry.status is not IntegrationStatus.STABLE
        }
        assert INMEMORY.slug in beta_slugs
        assert profile.vector_store.resolved_slug() not in beta_slugs
        manifest = _strict_product_manifest()
        metadata = package_gate_metadata_environment(manifest.resolved_environment())
        meta_binding = metadata.integration_profile.vector_store
        assert meta_binding is not None
        assert meta_binding.resolved_slug() == QDRANT.slug
        lab_env = _env_with_posture(
            ApplicationEnvironmentProfile.lab_defaults(),
            profile=ApplicationProfile.LAB,
            mode=ExecutionMode.BALANCED,
        )
        lab_metadata = package_gate_metadata_environment(lab_env)
        lab_binding = lab_metadata.integration_profile.vector_store
        assert lab_binding is not None
        assert lab_binding.resolved_slug() == INMEMORY.slug
    finally:
        clear_catalog()
        reset_default_integrations_state()


def test_package_gate_metadata_yields_stable_package_checksum() -> None:
    manifest = _strict_product_manifest()
    source = manifest.resolved_environment()
    with package_gate_qualification(source) as first:
        with package_gate_qualification(source) as second:
            pkg_a = build_application_package(manifest, first.metadata_env)
            pkg_b = build_application_package(manifest, second.metadata_env)
    assert pkg_a.distribution.checksum == pkg_b.distribution.checksum
    assert first.metadata_env.sandbox is not None
    assert first.metadata_env.sandbox.root is None


def test_product_requires_sandbox_without_qualification_fallback() -> None:
    env = _with_embedding_binding(ApplicationEnvironmentProfile.product_defaults(tool_ids=["sandbox.exec"]), "ollama")
    assert product_requires_sandbox(env)
    with pytest.raises(SandboxCompositionError):
        wire_sandbox_sessions(env.model_copy(update={"sandbox": None}))


def _strict_product_env_with_tool_bundles(bundles: list[str]) -> ApplicationEnvironmentProfile:
    env = _with_embedding_binding(ApplicationEnvironmentProfile.product_defaults(), "ollama")
    return env.model_copy(
        update={
            "tool_profile": ToolProfile(enabled_bundles=bundles),
            "sandbox": SandboxProfile(enable_exec_tool=True),
        },
    )


def test_package_gate_qualification_bootstraps_catalog_bundle_with_empty_catalog() -> None:
    clear_tool_catalog()
    reset_default_tools_bootstrap()
    try:
        env = _strict_product_env_with_tool_bundles(["catalog", "workspace"])
        with package_gate_qualification(env) as run:
            assert run.composition_env.sandbox is not None
            assert run.composition_env.sandbox.root is not None
            assert is_tool_bundle_registered("catalog")
            entry = get_bundle("catalog")
            assert entry.tool_ids
    finally:
        release_all_package_gate_qualifications()
        clear_tool_catalog()
        reset_default_tools_bootstrap()


def test_package_gate_qualification_rejects_unknown_tool_bundle() -> None:
    clear_tool_catalog()
    reset_default_tools_bootstrap()
    try:
        env = _strict_product_env_with_tool_bundles(["workspace", "not-a-shipped-bundle"])
        with pytest.raises(UnknownToolBundleError, match="not-a-shipped-bundle"):
            with package_gate_qualification(env):
                pass
    finally:
        release_all_package_gate_qualifications()
        clear_tool_catalog()
        reset_default_tools_bootstrap()


def test_package_gate_qualification_does_not_reregister_existing_catalog_bundles() -> None:
    clear_tool_catalog()
    reset_default_tools_bootstrap()
    try:
        register_default_tools(bundle_ids=["eval"])
        eval_before = get_bundle("eval")
        env = _strict_product_env_with_tool_bundles(["eval", "catalog", "workspace"])
        with package_gate_qualification(env) as run:
            assert run.composition_env.sandbox is not None
            eval_after = get_bundle("eval")
            assert eval_after is eval_before
            assert eval_after.tool_ids == eval_before.tool_ids
            assert is_tool_bundle_registered("catalog")
    finally:
        release_all_package_gate_qualifications()
        clear_tool_catalog()
        reset_default_tools_bootstrap()


def test_package_gate_register_all_catalog_registers_only_missing_bundles() -> None:
    clear_tool_catalog()
    reset_default_tools_bootstrap()
    try:
        register_default_tools(bundle_ids=["eval"])
        eval_before = get_bundle("eval")
        env = _with_embedding_binding(ApplicationEnvironmentProfile.product_defaults(), "ollama")
        env = env.model_copy(
            update={
                "tool_profile": ToolProfile(register_all_catalog_bundles=True),
                "sandbox": SandboxProfile(enable_exec_tool=True),
            },
        )
        with package_gate_qualification(env) as run:
            assert run.composition_env.sandbox is not None
            eval_after = get_bundle("eval")
            assert eval_after is eval_before
            assert eval_after.tool_ids == eval_before.tool_ids
    finally:
        release_all_package_gate_qualifications()
        clear_tool_catalog()
        reset_default_tools_bootstrap()


def test_package_gate_metadata_stable_vector_store_preserves_source_integration() -> None:
    source = _with_embedding_binding(ApplicationEnvironmentProfile.product_defaults(tool_ids=_TOOLS), "ollama")
    original_vector_slug = None
    if source.integration_profile is not None and source.integration_profile.vector_store is not None:
        original_vector_slug = source.integration_profile.vector_store.resolved_slug()
    metadata = package_gate_metadata_environment(source)
    if original_vector_slug is not None:
        assert source.integration_profile is not None
        assert source.integration_profile.vector_store is not None
        assert source.integration_profile.vector_store.resolved_slug() == original_vector_slug
    assert metadata.integration_profile is not None
    assert metadata.integration_profile.vector_store is not None
    assert metadata.integration_profile.vector_store.resolved_slug() == QDRANT.slug
