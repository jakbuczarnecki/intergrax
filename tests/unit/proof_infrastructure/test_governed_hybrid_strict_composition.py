# © Artur Czarnecki. All rights reserved.

"""The flagship proof runs on the strict LKW profile and the real indexing authorization of the host."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

import pytest
from intergrax.applications._shared.memory_provider_admission import MemoryTenantScopeError
from intergrax.applications._shared.registry_projection_input_bundle import (
    build_reference_registry_projection_input_bundle,
)
from proof_infrastructure.governed_hybrid_knowledge_proof.fixtures import (
    DEPLOYMENT_POLICY_CONTENT,
    DEPLOYMENT_POLICY_FILENAME,
    PROOF_INDEXED_SOURCE_ID,
    PROOF_NOW,
    PROOF_TENANT_ID,
    PROOF_WORKSPACE_ID,
)
from proof_infrastructure.governed_hybrid_knowledge_proof.indexed_bootstrap import (
    _configure_indexed_environment,
    bootstrap_indexed_proof_stack,
)
from proof_infrastructure.governed_hybrid_knowledge_proof.strict_composition import (
    strict_composition_substitutions,
)

from local_workspace_application.host.agent_builders import LOCAL_WORKSPACE_AGENT_BUILDERS
from local_workspace_application.host.host_runtime_composition import (
    LocalWorkspaceHarnessHostRuntimeComposition,
    build_local_workspace_host_environment,
)
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST

pytestmark = pytest.mark.unit


async def _bootstrap() -> object:
    return await bootstrap_indexed_proof_stack(
        tenant_id=PROOF_TENANT_ID,
        workspace_id=PROOF_WORKSPACE_ID,
        source_id=PROOF_INDEXED_SOURCE_ID,
        policy_filename=DEPLOYMENT_POLICY_FILENAME,
        policy_content=DEPLOYMENT_POLICY_CONTENT,
        proof_now=PROOF_NOW,
    )


@pytest.mark.asyncio
async def test_proof_runs_on_strict_product_profile_with_provisioned_indexing_authorization() -> None:
    stack = await _bootstrap()
    try:
        env = build_local_workspace_host_environment(stack.settings)  # type: ignore[attr-defined]
        assert env.application_profile.value == "product"
        assert env.execution_mode.value == "strict"
        assert stack.indexed_document_id  # type: ignore[attr-defined]
    finally:
        shutil.rmtree(stack.temp_path, ignore_errors=True)  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_proof_refuses_without_the_indexing_authorization(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Without the host's provisioning, rag.ingest_document is refused and nothing is indexed."""
    monkeypatch.setattr(
        LocalWorkspaceHarnessHostRuntimeComposition,
        "provision_workspace_governance",
        lambda self, tenant_id, workspace_id: None,
    )
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="deployment_policy_index_failed"):
        await _bootstrap()
    assert "local_folder_indexing_file_failed" in caplog.text
    assert "governance denied tool 'rag.ingest_document'" in caplog.text
    assert "operation policy profile missing" in caplog.text


def _strict_projection_inputs(**projection_kwargs: object):
    base = Path(tempfile.mkdtemp(prefix="governed-hybrid-negative-"))
    docs_root = base / "docs"
    settings = _configure_indexed_environment(base, docs_root, tenant_id=PROOF_TENANT_ID)
    env = build_local_workspace_host_environment(settings)
    return base, settings, env, projection_kwargs


def test_projection_without_tenant_is_refused() -> None:
    base, settings, env, _ = _strict_projection_inputs()
    try:
        with strict_composition_substitutions(base / "state"), pytest.raises(MemoryTenantScopeError):
            build_reference_registry_projection_input_bundle(
                LOCAL_WORKSPACE_APPLICATION_MANIFEST,
                env,
                builders=LOCAL_WORKSPACE_AGENT_BUILDERS,
                runtime_revision_id="governed-hybrid-proof-negative",
                settings=settings,
            )
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_strict_observability_without_events_path_is_refused() -> None:
    """The refusal the proof's host composition answers by naming the events store explicitly."""
    from intergrax.applications._shared.observability_wiring import (
        RuntimeEventPersistenceNotConfiguredError,
        wire_application_observability,
    )

    base, _settings, env, _ = _strict_projection_inputs()
    try:
        with pytest.raises(RuntimeEventPersistenceNotConfiguredError, match="runtime_events_db_path"):
            wire_application_observability(env)
    finally:
        shutil.rmtree(base, ignore_errors=True)


_ENVIRONMENT_PROBE = "INTERGRAX_PROOF_ENV_ISOLATION_PROBE"


def test_proof_environment_writes_do_not_outlive_the_test_part_one() -> None:
    os.environ.pop("INTERGRAX_MONGODB_URI", None)
    base = Path(tempfile.mkdtemp(prefix="governed-hybrid-env-"))
    try:
        _configure_indexed_environment(base, base / "docs", tenant_id=PROOF_TENANT_ID)
        os.environ[_ENVIRONMENT_PROBE] = "set"
        assert os.environ["LOCAL_WORKSPACE_VECTOR_STORE"] == "qdrant"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_proof_environment_writes_do_not_outlive_the_test_part_two() -> None:
    """Runs after part one (file order): nothing the bootstrap or the probe wrote is still set."""
    assert _ENVIRONMENT_PROBE not in os.environ
    assert os.environ.get("LOCAL_WORKSPACE_VECTOR_STORE") != "qdrant"
    assert (
        "LOCAL_WORKSPACE_HOST_TENANT_ID" not in os.environ
        or os.environ["LOCAL_WORKSPACE_HOST_TENANT_ID"] != PROOF_TENANT_ID
    )
