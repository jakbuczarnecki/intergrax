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
    "intergrax.debug.interaction_service",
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
    ("intergrax/marketplace/visibility.py", "hard_marketplace_tenant_isolation"),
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
    ("intergrax/llm_adapters/_shared/openai_tool_call_interop.py", "llm_tool_call_from_openai_shape"),
    ("intergrax/llm_adapters/_shared/conformance.py", "assert_generate_messages_returns_text"),
    ("intergrax/tools/providers/speech/backends.py", "SpeechBackend"),
    ("intergrax/tools/providers/speech/backends.py", "StubSpeechBackend"),
    ("intergrax/tools/providers/speech/backends.py", "ElevenLabsSpeechBackend"),
    ("intergrax/rag/rerankers/bootstrap/reranker_bootstrap.py", "create_default_reranker_registry_only"),
    ("intergrax/agent_distribution/bounded_multi_agent_fanout.py", "FanOutExecutorContractError"),
    ("intergrax/model_inference/bootstrap.py", "build_default_model_inference_registry"),
    ("intergrax/runtime/integrations/registry_v2.py", "build_contract_registry"),
    ("intergrax/runtime/nexus/context/legacy_assembly_runtime_bridge.py", "try_build_runtime_from_legacy_handles"),
    ("intergrax/runtime/nexus/context/context_builder.py", "SessionRagContextBuilder"),
    ("intergrax/runtime/nexus/context/metadata_keys.py", "AGENT_CONTEXT_KEY"),
    ("intergrax/runtime/nexus/context/metadata_keys.py", "PRIOR_AGENT_OUTPUTS_KEY"),
    ("intergrax/runtime/nexus/tools/tool_loop.py", "BoundedToolLoopResult"),
    ("intergrax/runtime/nexus/tools/tool_loop.py", "ToolLoopStopReason"),
    ("intergrax/runtime/nexus/tools/tool_planning_service.py", "_prune_messages_for_openai"),
    ("intergrax/runtime/vendor_knowledge/live/registration.py", "LiveCapabilityHandlerProtocolV1"),
    ("intergrax/scaffold/new_application.py", "_app_slug"),
    ("intergrax/scaffold/new_application.py", "_short_id"),
    ("intergrax/scaffold/new_application.py", "_env_prefix"),
    ("intergrax/scaffold/new_application.py", "_pascal"),
    ("intergrax/tools/invocation_wiring.py", "ToolWiringOverlay"),
    ("intergrax/tools/invocation_wiring.py", "ensure_tool_wiring_overlay"),
    ("intergrax/contracts/context_assembly.py", "CONTEXT_ASSEMBLY_POLICY_KEY"),
    ("intergrax/contracts/context_assembly.py", "CONTEXT_SUMMARY_TIER_KEY"),
    (
        "intergrax/runtime/execution/continuation/durability_policy.py",
        "DURABLE_CONTINUATION_EXPLICIT_STORE_REQUIRED_MSG",
    ),
    ("intergrax/integrations/registry/contract_spec.py", "required_explicit_contract_categories"),
    ("intergrax/runtime/persistence/integration_profile_wiring.py", "sqlite_bundle_for_profile"),
    ("intergrax/agents/authoring/step_loop.py", "execute_next_step"),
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


_REMOVED_REEXPORTS = (
    ("intergrax/capability_catalog/snapshot.py", "CapabilityCatalogFederationCompleteness"),
    ("intergrax/hosting/engine/ports.py", "HostedApplicationInstanceAcquisitionResult"),
)


@pytest.mark.parametrize(("relative_path", "name"), _REMOVED_REEXPORTS)
def test_removed_compatibility_reexport_is_not_exported(relative_path: str, name: str) -> None:
    tree = ast.parse((_REPO_ROOT / relative_path).read_text(encoding="utf-8"))
    exported = {
        element.value
        for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
        for element in ast.walk(node.value)
        if isinstance(element, ast.Constant)
    }
    assert name not in exported
