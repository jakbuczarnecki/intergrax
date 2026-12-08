# © Artur Czarnecki. All rights reserved.

"""A strict product host resolves its orchestration LLM under the host tenant (M-002 P33)."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
from intergrax.applications._shared import host_orchestration_backend_spec_builder
from intergrax.applications._shared.llm_resolver import resolve_environment_llm_adapter
from tests.unit.applications import task_control_product_host_test_support as host_support

pytestmark = pytest.mark.unit


def test_strict_product_host_resolves_orchestration_llm_under_host_tenant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved_tenants: list[str | None] = []

    def _recording_resolve(env, *, tenant_id: str | None = None):
        resolved_tenants.append(tenant_id)
        return resolve_environment_llm_adapter(env, tenant_id=tenant_id)

    monkeypatch.setattr(
        host_orchestration_backend_spec_builder,
        "resolve_environment_llm_adapter",
        _recording_resolve,
    )
    # Human decision persistence is outside this proof.
    monkeypatch.setattr(
        host_support,
        "build_harness_host_runtime",
        partial(host_support.build_harness_host_runtime, disable_human_decision_persistence=True),
    )
    monkeypatch.setenv("GOVERNED_CONTRACTOR_OBSERVABILITY_OTLP_ENDPOINT", "http://127.0.0.1:0/v1/logs")
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setenv("INTERGRAX_LLM_PROVIDER", "ollama")

    runtime = host_support.build_task_control_product_harness_host_runtime(tmp_path)

    assert resolved_tenants == [runtime.tenant_id]
