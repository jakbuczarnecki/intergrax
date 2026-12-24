# © Artur Czarnecki. All rights reserved.

"""SEC-06 (OD-PDC-SCOPE-07): memory store and RAG entry points are refused before import.

The distributions are real and published on ``sys.path``. Only the RAG vector and embedding
backends are replaced by the in-memory laboratory ones, so a fail-closed posture reaches
plugin discovery without a live vendor.
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from intergrax.applications._shared.memory_wiring import resolve_memory_platform_wiring
from intergrax.applications._shared.rag_runtime_bridge import resolve_rag_stack_for_environment
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    ContextProfile,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.core.plugins.discovery import (
    EP_MEMORY_STORES,
    EP_RAG_CHUNKERS,
    EP_RAG_RERANKERS,
    EP_RAG_RETRIEVERS,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from intergrax.integrations.contracts.base import LabSelectorOptIn
from intergrax.integrations.registry.bootstrap import register_default_integrations
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.rag.bootstrap import rag_stack_bootstrap
from intergrax.rag.document_splitters.bootstrap.default_chunking_engine import (
    create_default_document_splitter,
)
from intergrax.rag.document_splitters.registry.strategy_registry import ChunkingStrategyRegistry
from intergrax.rag.embedding.bootstrap.default_embedding_engine import create_default_embedding_manager
from intergrax.rag.embedding.contracts.base_embedding_manager import BaseEmbeddingManager
from intergrax.rag.embedding.registry.provider_authority import lab_embedding_provider_slug
from intergrax.rag.vectorstore.bootstrap.integration_vectorstore import (
    create_vectorstore_manager,
    lab_inmemory_vector_store_slug,
)
from intergrax.rag.vectorstore.contracts.base_vectorstore_manager import BaseVectorstoreManager
from tests.support.entry_point_distribution import publish_entry_point_distribution

pytestmark = [pytest.mark.unit]

_TENANT = "tenant-sec06"
_FAIL_CLOSED = ("strict", "product")
_RAG_GROUPS = (EP_RAG_CHUNKERS, EP_RAG_RETRIEVERS, EP_RAG_RERANKERS)


@dataclass(frozen=True)
class _Published:
    group: str
    module: str


@pytest.fixture
def publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], _Published]]:
    modules: list[str] = []

    def _publish(group: str) -> _Published:
        module = publish_entry_point_distribution(
            tmp_path, group=group, name="sec06", module=f"sec06_target_{uuid.uuid4().hex}"
        )
        modules.append(module)
        reset_entry_point_spec_cache_for_tests()
        return _Published(group=group, module=module)

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("INTERGRAX_DISCOVER_PLUGINS", "1")
    reset_entry_point_spec_cache_for_tests()
    yield _publish
    reset_entry_point_spec_cache_for_tests()
    for module in modules:
        sys.modules.pop(module, None)


@pytest.fixture
def lab_rag_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    register_default_integrations()

    def _vectorstore(**_kwargs: object) -> BaseVectorstoreManager:
        return create_vectorstore_manager(
            tenant_id=_TENANT,
            lab_opt_in=LabSelectorOptIn(selector=lab_inmemory_vector_store_slug(), reason="sec06 test"),
        )

    def _embedding(**_kwargs: object) -> BaseEmbeddingManager:
        return create_default_embedding_manager(
            lab_opt_in=LabSelectorOptIn(selector=lab_embedding_provider_slug(), reason="sec06 test"),
        )

    monkeypatch.setattr(rag_stack_bootstrap, "create_vectorstore_manager", _vectorstore)
    monkeypatch.setattr(rag_stack_bootstrap, "create_default_embedding_manager", _embedding)


def _environment(posture: str) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"sec06-{posture}")
    update: dict[str, object] = {
        "integration_profile": IntegrationProfile(),
        "context_profile": ContextProfile(enable_rag=True),
        "memory_profile": env.memory_profile.model_copy(update={"enable_procedural_memory": True}),
    }
    if posture == "strict":
        update["execution_mode"] = ExecutionMode.STRICT
    elif posture == "product":
        update["application_profile"] = ApplicationProfile.PRODUCT
    return env.model_copy(update=update)


@pytest.mark.parametrize("posture", _FAIL_CLOSED)
def test_sec_06_memory_store_entry_point_refused_before_import(
    publish: Callable[[str], _Published], posture: str
) -> None:
    published = publish(EP_MEMORY_STORES)

    with pytest.raises(SecurityConfigurationError) as refusal:
        resolve_memory_platform_wiring(_environment(posture), tenant_id=_TENANT)

    assert refusal.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert published.module not in sys.modules


def test_sec_06_memory_store_entry_point_loads_on_lab(publish: Callable[[str], _Published]) -> None:
    published = publish(EP_MEMORY_STORES)

    resolve_memory_platform_wiring(_environment("lab"), tenant_id=_TENANT)

    assert published.module in sys.modules


@pytest.mark.usefixtures("lab_rag_backends")
@pytest.mark.parametrize("posture", _FAIL_CLOSED)
@pytest.mark.parametrize("group", _RAG_GROUPS)
def test_sec_06_rag_entry_point_refused_before_import(
    publish: Callable[[str], _Published], group: str, posture: str
) -> None:
    published = publish(group)

    with pytest.raises(SecurityConfigurationError) as refusal:
        resolve_rag_stack_for_environment(_environment(posture), tenant_id=_TENANT)

    assert refusal.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert published.module not in sys.modules


@pytest.mark.usefixtures("lab_rag_backends")
@pytest.mark.parametrize("group", _RAG_GROUPS)
def test_sec_06_rag_entry_point_loads_on_lab(publish: Callable[[str], _Published], group: str) -> None:
    published = publish(group)

    resolve_rag_stack_for_environment(_environment("lab"), tenant_id=_TENANT)

    assert published.module in sys.modules


def test_sec_06_builder_without_posture_does_not_discover_without_admission(
    publish: Callable[[str], _Published],
) -> None:
    published = publish(EP_RAG_CHUNKERS)

    create_default_document_splitter(registry=ChunkingStrategyRegistry())

    assert published.module not in sys.modules


def test_sec_06_builder_without_posture_loads_when_provenance_not_required(
    publish: Callable[[str], _Published],
) -> None:
    published = publish(EP_RAG_CHUNKERS)

    create_default_document_splitter(registry=ChunkingStrategyRegistry(), require_plugin_provenance=False)

    assert published.module in sys.modules
