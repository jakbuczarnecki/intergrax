# © Artur Czarnecki. All rights reserved.

"""STRICT LKW composition for the governed hybrid knowledge proof, with its substitutions named.

The proof composes the real strict LKW host runtime (``build_local_workspace_harness_host_runtime`` with
``own_indexing_governance=True``) and provisions the real indexing authorization of the host
(``provision_lkw_indexing_governance``): membership, authority grant, workspace rule and the
``rag.ingest_document`` operation profile. No allow-all port, no laboratory posture.

Substitutions, the same ones the LKW host tests make (``lkw_test_composition.py``), because the proof has
no server and no operator-provisioned secrets:

* The vector store is in process, not a Qdrant server: the STABLE ``qdrant`` catalog entry opens an
  in-process store. This is not evidence of production storage.
* The runtime document store, the skill execution pin store and the execution continuation file are
  file-backed in the proof's own temporary directory instead of MongoDB.
* Memory providers are admitted on qualification-runner evidence (``apply_strict_product_memory_test_patches``).
* The roster agent contract authority is materialized from the manifest (lab compatible), not from an
  activated production lifecycle.
* The model provider is named ``ollama`` so that strict composition admits the profile; the proof sends no
  model request.
* The OTLP transport is an in-process recording double behind a validated loopback endpoint: no collector.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from secrets import token_bytes, token_hex
from uuid import uuid4

import pytest
from intergrax.applications._shared.production_execution_continuation_store import (
    initialize_production_execution_continuation_state_file,
)
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.integrations.contracts.vector_store import VectorStore
from intergrax.integrations.providers.vector_store.inmemory.bundle import create_inmemory_vector_store
from intergrax.integrations.providers.vector_store.qdrant import opens as qdrant_opens
from intergrax.integrations.providers.vector_store.qdrant.config import QdrantIntegrationConfig
from intergrax.skills import skill_execution_pinning_wiring as skill_pinning
from intergrax.skills.execution_pinning_persistence import DocumentStoreSkillExecutionPinningStore
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore
from testing_support.host_fixture_wiring import install_recording_otlp_transport
from testing_support.mcp_ac3_strict_product_memory_test_wiring import (
    apply_strict_product_memory_test_patches,
)

from local_workspace_application.host import continuation_state, host_runtime_composition

PROOF_STRICT_VECTOR_STORE = "qdrant"
_PROOF_OTLP_ENDPOINT = "http://127.0.0.1:0/v1/logs"


def strict_proof_environment(*, tenant_id: str, sandbox_root: Path) -> dict[str, str]:
    """Environment of the strict LKW profile for the proof (host tenant authority explicit)."""
    return {
        "LOCAL_WORKSPACE_HOST_TENANT_ID": tenant_id,
        "LOCAL_WORKSPACE_VECTOR_STORE": PROOF_STRICT_VECTOR_STORE,
        "INTERGRAX_LLM_PROVIDER": "ollama",
        "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET": token_hex(32),
        "INTERGRAX_SANDBOX_ROOT": str(sandbox_root),
        "LOCAL_WORKSPACE_OBSERVABILITY_OTLP_ENDPOINT": _PROOF_OTLP_ENDPOINT,
    }


def _open_in_process_rag_store(config: QdrantIntegrationConfig, **_kwargs: object) -> VectorStore:
    store = create_inmemory_vector_store(tenant_id=config.require_tenant_id())
    assert isinstance(store, VectorStore)
    return store


@contextmanager
def strict_composition_substitutions(state_dir: Path) -> Iterator[None]:
    """Apply the named substitutions for the duration of one host runtime composition."""
    state_dir.mkdir(parents=True, exist_ok=True)
    pin_store = DocumentStoreSkillExecutionPinningStore(
        SqliteFileDocumentStore(state_dir / "skill-pins.sqlite", cursor_secret=token_bytes(32))
    )
    resolve_pinning = skill_pinning.resolve_skill_execution_pinning_wiring

    def _resolve_pinning(**kwargs: object) -> object:
        if kwargs.get("kv_store") is None and kwargs.get("pinning_store") is None:
            kwargs["pinning_store"] = pin_store
        return resolve_pinning(**kwargs)  # type: ignore[arg-type]

    def _runtime_document_store(settings: object = None) -> DocumentStore:
        return SqliteFileDocumentStore(state_dir / f"runtime-{uuid4().hex}.sqlite", cursor_secret=token_bytes(32))

    def _continuation_file(settings: object, role: object) -> Path:
        path = state_dir / f"continuation-{uuid4().hex}.json"
        initialize_production_execution_continuation_state_file(path)
        return path

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(qdrant_opens, "_open_rag_store", _open_in_process_rag_store)
        apply_strict_product_memory_test_patches(patch)
        install_recording_otlp_transport(patch)
        patch.setattr(skill_pinning, "resolve_skill_execution_pinning_wiring", _resolve_pinning)
        patch.setattr(host_runtime_composition, "resolve_lkw_runtime_document_store", _runtime_document_store)
        patch.setattr(continuation_state, "resolve_local_workspace_continuation_state_file", _continuation_file)
        yield
