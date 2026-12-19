# © Artur Czarnecki. All rights reserved.

"""AFS-W3-13 / NT-RW-SUP-08: a production host factory composes the D6 strict security controls (G-09).

``build_harness_host_runtime`` must call ``assert_product_host_security_configuration`` for a PRODUCT
profile, so a missing or weak signing secret refuses the host instead of being validated only in
isolation (EX-D6-02, F-D6-04). Secrets are generated at run time and never printed.
"""

from __future__ import annotations

import secrets
from pathlib import Path

import pytest
from intergrax.agent_distribution.trust import AgentPackageTrustPolicy
from intergrax.applications._shared import harness_host_runtime
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime, build_harness_host_runtime
from intergrax.applications._shared.harness_registry_authority import RegistryAssemblyMode
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.core.plugin_env import INTERGRAX_DISCOVER_PLUGINS_ENV
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.core.security.security_configuration import (
    AUDIT_SINK_MISSING,
    PLUGIN_TRUST_POLICY_MISSING,
    SIGNING_SECRET_MISSING,
    SecurityConfigurationError,
)
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.runtime.registry.agent_registry import AgentRegistry

from echo.echo_agent import EchoAgent
from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = [pytest.mark.unit]

_SECRET_ENV = "INTERGRAX_CRITICAL_ACTION_SIGNING_KEY"


def _product_env() -> ApplicationEnvironmentProfile:
    return ApplicationEnvironmentProfile.product_defaults(profile_id="afs.w3.13.host")


def _build_product_host() -> object:
    settings = LabApplicationSettings(include_echo=True, include_mock_agents=False)
    return build_harness_host_runtime(
        build_lab_manifest(settings),
        _product_env(),
        settings=settings,
        use_in_memory_trace=True,
    )


def test_sup_08a_product_host_without_signing_secret_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_SECRET_ENV, raising=False)
    with pytest.raises(SecurityConfigurationError) as excinfo:
        _build_product_host()
    assert excinfo.value.reason_code == SIGNING_SECRET_MISSING


def test_sup_08b_non_strict_lab_host_is_not_gated() -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="afs.w3.13.lab")
    assert env.execution_mode is not ExecutionMode.STRICT
    settings = LabApplicationSettings(include_echo=True, include_mock_agents=False)
    runtime = build_harness_host_runtime(build_lab_manifest(settings), env, settings=settings, use_in_memory_trace=True)
    assert runtime.execution is not None


def test_sup_08c_weak_secret_value_is_never_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    weak = secrets.token_hex(4)
    monkeypatch.setenv(_SECRET_ENV, weak)
    with pytest.raises(SecurityConfigurationError) as excinfo:
        _build_product_host()
    assert weak not in str(excinfo.value)


# --- configured host builds, audit-sink refusal, discovery / trust policy ---------------------


class _StopAfterFirstCheck(Exception):
    """Raised by a spy to stop the host build right after the early security call."""


def _configured_product_manifest(profile_id: str) -> ApplicationManifest:
    environment = ApplicationEnvironmentProfile.product_defaults(profile_id=profile_id)
    environment.execution_mode = ExecutionMode.BALANCED
    environment.observability_profile = environment.observability_profile.model_copy(
        update={"otel_enabled": False, "otlp_export_endpoint": "http://127.0.0.1:0/v1/logs"},
    )
    return ApplicationManifest.lab(
        app_id="afs_w3_13_product",
        name="AFS W3 13 Product",
        route_prefix="/v1/afs_w3_13",
        env_prefix="AFS_W3_13_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
        environment=environment,
    )


@pytest.fixture
def _stub_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    from testing_support.builder import MeteringFakeLLMAdapter

    adapter = MeteringFakeLLMAdapter()

    def _resolve(env: object, agent_override: object | None = None, **_: object) -> object:
        del env
        return agent_override or adapter

    monkeypatch.setattr("intergrax.applications._shared.llm_resolver.resolve_llm_adapter", _resolve)


def _build_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra: object) -> HarnessHostRuntime:
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    manifest = _configured_product_manifest("afs.w3.13.configured")
    registry = AgentRegistry()
    registry.register(EchoAgent())
    return build_harness_host_runtime(
        manifest,
        manifest.environment,
        registry=registry,
        registry_assembly_mode=RegistryAssemblyMode.MANIFEST_DEVELOPMENT,
        document_store=InMemoryDocumentStore(),
        trace_db_path=tmp_path / "trace.db",
        runtime_events_db_path=tmp_path / "events.db",
        tenant_id="afs-w3-13",
        **extra,
    )


def test_sup_08d_correctly_configured_product_host_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _stub_llm: None
) -> None:
    runtime = _build_configured(tmp_path, monkeypatch)
    assert runtime.execution is not None


def test_sup_08e_missing_audit_sink_refuses_at_the_second_composition_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _stub_llm: None
) -> None:
    # No store is an instance of this class, so the evidence plane resolved by the host is not an audit sink.
    class _NoSink:
        pass

    monkeypatch.setattr(harness_host_runtime, "EvidencePersistencePort", _NoSink)
    with pytest.raises(SecurityConfigurationError) as excinfo:
        _build_configured(tmp_path, monkeypatch)
    assert excinfo.value.reason_code == AUDIT_SINK_MISSING


def test_sup_08f_discovery_without_trust_policy_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _stub_llm: None
) -> None:
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    with pytest.raises(SecurityConfigurationError) as excinfo:
        _build_configured(tmp_path, monkeypatch)
    assert excinfo.value.reason_code == PLUGIN_TRUST_POLICY_MISSING


def test_sup_08g_discovery_with_provenance_passes_its_trust_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _stub_llm: None
) -> None:
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    policy = AgentPackageTrustPolicy()
    provenance = PluginProvenanceAdmission(trust_policy=policy, attestation_verifier=object())  # type: ignore[arg-type]
    seen: list[object] = []
    real = harness_host_runtime.assert_product_host_security_configuration

    def _spy(env: object, **kwargs: object) -> None:
        real(env, **kwargs)  # the real control must accept the supplied trust policy
        seen.append(kwargs["plugin_trust_policy"])
        raise _StopAfterFirstCheck

    monkeypatch.setattr(harness_host_runtime, "assert_product_host_security_configuration", _spy)
    with pytest.raises(_StopAfterFirstCheck):
        _build_configured(tmp_path, monkeypatch, plugin_provenance=provenance)
    assert seen == [policy]


# --- AFS-W2-03-P13: the declared durable security audit trail is composed by the host (EDER-D-0135) ---

_AUDIT_TENANT = "afs-w3-13"


def test_p13a_product_host_composes_durable_trail_and_sink_receives_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _stub_llm: None
) -> None:
    runtime = _build_configured(tmp_path, monkeypatch)
    try:
        wiring = runtime.security_audit_trail
        assert wiring is not None and wiring.enabled and wiring.trail is not None
        assert wiring.report is not None and wiring.report.replicated
        wiring.trail.append(
            tenant_id=_AUDIT_TENANT,
            action="p13.sink_probe",
            actor_id="test",
            resource="p13",
        )
        actions = [e.action for e in wiring.trail.list_entries(tenant_id=_AUDIT_TENANT)]
        assert actions[:2] == ["audit_trail.bootstrap", "audit_trail.ready"]
        assert "p13.sink_probe" in actions
    finally:
        runtime.close()


def test_p13b_trail_survives_restart_and_keeps_chain_and_tenant_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _stub_llm: None
) -> None:
    first = _build_configured(tmp_path, monkeypatch)
    try:
        assert first.security_audit_trail is not None and first.security_audit_trail.trail is not None
        first.security_audit_trail.trail.append(
            tenant_id=_AUDIT_TENANT, action="p13.before_restart", actor_id="test", resource="p13"
        )
    finally:
        first.close()
    second = _build_configured(tmp_path, monkeypatch)
    try:
        assert second.security_audit_trail is not None and second.security_audit_trail.trail is not None
        trail = second.security_audit_trail.trail
        actions = [e.action for e in trail.list_entries(tenant_id=_AUDIT_TENANT)]
        assert "p13.before_restart" in actions
        assert actions.count("audit_trail.bootstrap") == 2
        assert trail.list_entries(tenant_id="some-other-tenant") == ()
        durable = trail._primary  # type: ignore[attr-defined]
        assert durable.verify_chain(_AUDIT_TENANT).fully_chained
    finally:
        second.close()


def test_p13c_lab_host_composes_no_trail() -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="afs.p13.lab")
    settings = LabApplicationSettings(include_echo=True, include_mock_agents=False)
    runtime = build_harness_host_runtime(build_lab_manifest(settings), env, settings=settings, use_in_memory_trace=True)
    assert runtime.security_audit_trail is None
