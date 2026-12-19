# © Artur Czarnecki. All rights reserved.

"""The proof session resolves its LLM adapter under the proof tenant (AFS-W3-22).

The product environment enables live model routing, which refuses to run without a tenant. The proof
config carries the authoritative tenant, so the real product composition must pass it explicitly.
"""

from __future__ import annotations

from typing import cast

import pytest
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter

from local_workspace_application.model_runtime_proof import runtime as proof_runtime
from local_workspace_application.model_runtime_proof.config import ModelRuntimeProofConfig
from local_workspace_application.model_runtime_proof.runtime import build_proof_runtime_session
from local_workspace_application.tests.lkw_test_composition import use_lkw_strict_composition

pytestmark = pytest.mark.unit


def test_proof_session_with_provider_routes_under_the_proof_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path, otlp_loopback_endpoint: str
) -> None:
    use_lkw_strict_composition(monkeypatch)
    monkeypatch.setenv("LOCAL_WORKSPACE_OBSERVABILITY_OTLP_ENDPOINT", otlp_loopback_endpoint)
    monkeypatch.setenv("LOCAL_WORKSPACE_LOCAL_PRINCIPAL_ID", "lkw-proof-operator")
    config = ModelRuntimeProofConfig(
        ollama_model="fake",
        vllm_model="fake",
        ollama_base_url="http://127.0.0.1:11434",
        vllm_base_url="http://127.0.0.1:8100/v1",
        tenant_id="tenant-proof",
        data_home=str(tmp_path / "proof-data"),
        timeout_seconds=60.0,
        vector_store="qdrant",
        require_live_providers=False,
        vllm_provisioning_classification="committed_compose_sufficient",
    )
    resolved: list[LLMAdapter] = []

    class _HostCompositionReached(Exception):
        pass

    def _stop_at_host_composition(**kwargs: object) -> None:
        # The adapter is resolved before the host is composed: stop here, the host is not under test.
        resolved.append(cast(LLMAdapter, kwargs.get("environment")))
        raise _HostCompositionReached

    monkeypatch.setattr(proof_runtime, "_activate_reference_registry_projection", lambda *_a, **_k: None)
    monkeypatch.setattr(proof_runtime, "build_local_workspace_harness_host_runtime", _stop_at_host_composition)
    with pytest.raises(_HostCompositionReached):
        build_proof_runtime_session(config, provider="vllm")
    assert resolved
