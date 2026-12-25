# © Artur Czarnecki. All rights reserved.

"""FRZ-DEBT-03 — removed compatibility surfaces stay removed."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]

_REMOVED_MODULES: tuple[str, ...] = (
    "intergrax.applications._shared.conformance",
    "intergrax.applications._shared.context_engine_resolver",
    "intergrax.applications._shared.graph_spec_to_plan",
    "intergrax.applications.contracts.intent_route",
    "intergrax.codecraft.profile",
    "intergrax.integrations.core.binding",
    "intergrax.integrations.core.defaults",
    "intergrax.integrations.registry.catalog_manifests",
    "intergrax.integrations.registry.runtime_binding",
    "intergrax.memory.user_profile_store",
    "intergrax.rag.document_loaders.parsers.docling_converter_factory",
    "intergrax.rag.embedding.registry.execution_config",
    "intergrax.rag.retrievers.engine.retriever_execution",
    "intergrax.rag.vectorstore.providers.chroma_vector_store",
    "intergrax.rag.vectorstore.providers.inmemory_vectorstore",
    "intergrax.rag.vectorstore.providers.pinecone_vector_store",
    "intergrax.rag.vectorstore.providers.qdrant_vector_store",
    "intergrax.runtime.architecture.context_engineering",
    "intergrax.runtime.context_lifecycle.message_sequence_execution_port",
    "intergrax.runtime.diagnostics.functional_diagnostic_identity",
    "intergrax.runtime.events.phase_coverage",
    "intergrax.runtime.modality.modality_profile",
    "intergrax.runtime.nexus.agents.runtime_tool_helpers",
    "intergrax.runtime.nexus.responses.response_schema",
    "intergrax.runtime.nexus.tools.catalog_tool_invocation_port",
    "intergrax.runtime.nexus.tools.meaningful_side_effect_authorization_port",
    "intergrax.runtime.observability.functional_validation_evidence",
    "intergrax.runtime.policy.execution_mode_defaults",
    "intergrax.runtime.sandbox.network_egress",
    "intergrax.runtime.task.task_metadata_keys",
    "intergrax.websearch.providers.bing_provider",
    "intergrax.websearch.providers.google_cse_provider",
    "intergrax.websearch.providers.google_places_provider",
    "intergrax.websearch.providers.reddit_search_provider",
    "intergrax.websearch.schemas.search_hit",
)

_LKW = "applications/local_workspace_application"

_REMOVED_NAMES: tuple[tuple[str, str], ...] = (
    (f"{_LKW}/workspaces/connected_source_ids.py", "connected_workspace_source_id"),
    (f"{_LKW}/workspaces/connected_source_ids.py", "workspace_indexed_source_binding_id"),
    (f"{_LKW}/workspaces/connected_source_ids.py", "tenant_knowledge_source_binding_id"),
    (
        f"{_LKW}/workspaces/connected_source_ids.py",
        "workspace_indexed_source_semantic_identity_hash",
    ),
    (f"{_LKW}/workspaces/connected_source_ids.py", "connected_logical_document_path"),
    (f"{_LKW}/workspaces/sync_service.py", "_extract_ingest_summary"),
    (f"{_LKW}/workspaces/repository.py", "get_connected_source_delivery_sequence_ledger"),
    (f"{_LKW}/serving/workspace_routes.py", "_map_search_hits"),
    ("applications/research_application/host/wiring.py", "build_research_registry_for_host"),
)


def _defined_names(path: Path) -> set[str]:
    """Names bound by a def, class or assignment at module or class level."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    bodies = [tree.body]
    bodies += [node.body for node in tree.body if isinstance(node, ast.ClassDef)]
    names: set[str] = set()
    for body in bodies:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


@pytest.mark.parametrize("module", _REMOVED_MODULES)
def test_removed_compatibility_module_does_not_exist(module: str) -> None:
    base = _REPO_ROOT / module.replace(".", "/")

    assert not base.with_suffix(".py").is_file()
    assert not (base / "__init__.py").is_file()


@pytest.mark.parametrize(("relative_path", "name"), _REMOVED_NAMES)
def test_removed_compatibility_name_does_not_exist(relative_path: str, name: str) -> None:
    assert name not in _defined_names(_REPO_ROOT / relative_path)
