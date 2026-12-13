# © Artur Czarnecki. All rights reserved.

"""Narrow host test fixtures aligned with production wiring contracts (NPSC-3C-BT)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from intergrax.applications._shared.production_platform_persistence import (
    build_reference_production_platform_persistence,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.skills.registry.profile import SkillProfile

from testing_support.builder import MeteringFakeLLMAdapter


def host_wiring_test_environment(
    environment: ApplicationEnvironmentProfile,
) -> ApplicationEnvironmentProfile:
    """Host smoke/wiring tests exercise factory wiring, not full skill-pack composition."""
    return environment.model_copy(update={"skill_profile": SkillProfile()})


def reference_host_document_store() -> DocumentStore:
    """Durable conditional document store backing for strict host profile pinning."""
    return InMemoryDocumentStore()


def reference_host_platform_persistence_kwargs() -> dict[str, object]:
    """Canonical reference-production platform persistence for strict host factories."""
    platform = build_reference_production_platform_persistence()
    return {
        "document_store": platform.document_store,
        "key_value_cache": platform.kv_store,
    }


def patch_factory_manifest_builder(
    monkeypatch: pytest.MonkeyPatch,
    *,
    factory_module: str,
    builder_name: str,
    manifest_builder: Callable[..., object],
) -> None:
    monkeypatch.setattr(f"{factory_module}.{builder_name}", manifest_builder)


def install_host_llm_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = MeteringFakeLLMAdapter()

    def _resolve(
        env: object,
        agent_override: object | None = None,
        **_: object,
    ) -> object:
        del env
        if agent_override is not None:
            return agent_override
        return adapter

    monkeypatch.setattr(
        "intergrax.applications._shared.llm_resolver.resolve_llm_adapter",
        _resolve,
    )


def install_diagnostic_cursor_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET",
        "unit-test-diagnostic-problem-list-cursor-secret",
    )


def install_governed_contractor_otlp_collector_endpoint(monkeypatch: pytest.MonkeyPatch, *, sandbox_root: Path) -> None:
    """Give a strict governed contractor host the OTLP collector endpoint its deployment declares.

    Strict startup fails closed while ``observability_otlp_endpoint`` is empty (P54, #1272); a strict
    host test supplies the same non-empty qualification endpoint the package gate uses.
    """
    from intergrax.applications._shared.package_wiring import PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT

    monkeypatch.setenv("GOVERNED_CONTRACTOR_OBSERVABILITY_OTLP_ENDPOINT", PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT)
    install_recording_otlp_transport(monkeypatch)
    sandbox_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(sandbox_root))


class RecordingOtlpTransport:
    """In-process OTLP transport double: records payloads instead of exporting to a collector."""

    def __init__(self) -> None:
        self.received: list[object] = []

    def export(self, payload: object) -> None:
        self.received.append(payload)

    def flush(self) -> None:
        return

    def close(self) -> None:
        return


def install_recording_otlp_transport(monkeypatch: pytest.MonkeyPatch) -> RecordingOtlpTransport:
    """Replace the OTLP transport factory with a recording double (the seam the strict-host proofs use).

    The endpoint configuration is still validated, so a missing endpoint still fails closed.
    """
    from intergrax.contracts.observability_export import OtlpExportConfiguration
    from intergrax.runtime.observability.exporters.otlp import otlp_transport
    from intergrax.runtime.observability.exporters.otlp.otlp_configuration import (
        validate_otlp_export_configuration,
    )

    recording = RecordingOtlpTransport()

    def _recording_factory(config: OtlpExportConfiguration) -> RecordingOtlpTransport:
        validate_otlp_export_configuration(config)
        return recording

    monkeypatch.setattr(otlp_transport, "OtlpTransport", _recording_factory)
    return recording


def install_manifest_contract_authority(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supply the roster contract authority from the manifest for strict hosts built without a revision."""
    from intergrax.applications._shared import harness_host_runtime
    from intergrax.applications._shared.roster_agent_contract_authority import (
        materialize_manifest_contract_authority_lab_compat,
    )

    original = harness_host_runtime.wire_application_environment

    def _wire(manifest: object, *args: object, **kwargs: object) -> object:
        if kwargs.get("agent_contract_authority") is None:
            kwargs["agent_contract_authority"] = materialize_manifest_contract_authority_lab_compat(manifest)  # type: ignore[arg-type]
        return original(manifest, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(harness_host_runtime, "wire_application_environment", _wire)


def install_strict_slack_inbound_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict hosts refuse an unset inbound verifier mode: select the Slack verifier with a synthetic secret."""
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", "eqo-p2c-synthetic-qualification-secret")
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")
