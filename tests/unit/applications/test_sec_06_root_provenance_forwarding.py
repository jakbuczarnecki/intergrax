# © Artur Czarnecki. All rights reserved.

"""SEC-06: every application root hands the composed plugin admission to the loaders it calls."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.agent_distribution.ed25519_package_attestation_verifier import Ed25519PackageAttestationVerifier
from intergrax.agent_distribution.package_attestation import StaticPublisherVerificationKeyProvider
from intergrax.agent_distribution.trust import AgentPackageTrustPolicy
from intergrax.agents.reference_harness import LabHarnessContext
from intergrax.applications._shared import (
    environment_wiring,
    harness_host_runtime,
    memory_wiring,
    runtime_config_bridge,
)
from intergrax.applications._shared.application_composition_context import composition_for_factory_context
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from testing_support.application_environment_test_support import stub_environment_llm_adapter
from testing_support.builder import FakeLLMAdapter, build_runtime_request_for_tests

from echo.echo_agent import EchoAgent
from governed_contractor_application.host import (
    strict_external_work_authoritative_factory_injection as contractor_injection,
)
from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TENANT = "tenant-sec06"


def _admission() -> PluginProvenanceAdmission:
    return PluginProvenanceAdmission(
        trust_policy=AgentPackageTrustPolicy(forbid_unsigned_or_unqualified=False),
        attestation_verifier=Ed25519PackageAttestationVerifier(
            key_provider=StaticPublisherVerificationKeyProvider({}),
        ),
    )


def _spy(
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    seen: dict[str, list[object]],
) -> None:
    original: Callable[..., object] = getattr(owner, name)

    def _recording(*args: object, **kwargs: object) -> object:
        seen.setdefault(name, []).append(kwargs.get("plugin_provenance"))
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, _recording)


def _env(mode: str) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"sec06.forwarding.{mode}")
    update: dict[str, object] = {
        "context_profile": env.context_profile.model_copy(
            update={"enable_rag": False, "enable_websearch": False},
        ),
    }
    if mode == "strict":
        update["meta"] = env.meta.model_copy(update={"execution_mode": ExecutionMode.STRICT})
        update["memory_profile"] = env.memory_profile.model_copy(
            update={
                "enable_user_memory": False,
                "enable_org_memory": False,
                "enable_long_term_memory": False,
            },
        )
    return env.model_copy(update=update)


@pytest.mark.parametrize("mode", ["lab", "strict"])
def test_environment_root_forwards_the_composed_admission(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path))
    stub_environment_llm_adapter(monkeypatch)
    seen: dict[str, list[object]] = {}
    _spy(monkeypatch, environment_wiring, "resolve_rag_stack_for_memory_wiring", seen)
    _spy(monkeypatch, environment_wiring, "resolve_memory_platform_wiring", seen)
    _spy(monkeypatch, memory_wiring, "build_session_manager_from_environment", seen)
    _spy(monkeypatch, environment_wiring, "wire_policy_bundle", seen)
    supplied = _admission()

    wiring = environment_wiring.wire_application_environment(
        build_lab_manifest(LabApplicationSettings.from_env()),
        _env(mode),
        tenant_id=_TENANT,
        conformance_check=False,
        plugin_provenance=supplied,
    )

    composed = wiring.composition.plugin_provenance
    assert composed is not None
    if mode == "strict":
        assert composed.installed_digest_resolver is not None
    else:
        assert composed is supplied
    assert set(seen) == {
        "resolve_rag_stack_for_memory_wiring",
        "resolve_memory_platform_wiring",
        "build_session_manager_from_environment",
        "wire_policy_bundle",
    }
    for name, values in seen.items():
        assert all(value is composed for value in values), name


def test_runtime_config_root_forwards_the_composition_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[object]] = {}
    names = (
        "apply_rag_for_environment",
        "resolve_memory_platform_wiring",
        "resolve_rag_stack_for_memory_wiring",
        "build_session_manager_from_environment",
    )
    for name in names:
        _spy(monkeypatch, runtime_config_bridge, name, seen)
    admission = _admission()

    context = runtime_config_bridge.build_runtime_context_from_environment(
        build_runtime_request_for_tests(seed="sec06-bridge", tenant_id=_TENANT, agent_id="echo"),
        LabHarnessContext(policy_bundle=RuntimePolicyBundle()),
        _env("lab"),
        llm_adapter=FakeLLMAdapter(),
        composition=composition_for_factory_context(MagicMock(), plugin_provenance=admission),
    )

    assert context.config.plugin_provenance is admission
    assert set(seen) == set(names)
    for name, values in seen.items():
        assert all(value is admission for value in values), name


def test_host_runtime_root_forwards_the_admission_to_decision_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[object]] = {}
    _spy(monkeypatch, harness_host_runtime, "wire_application_decision", seen)
    manifest = ApplicationManifest.lab(
        app_id="sec06_forwarding",
        name="SEC-06 forwarding",
        route_prefix="/v1/sec06_forwarding",
        env_prefix="SEC06_FORWARDING_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    admission = _admission()

    harness_host_runtime.build_harness_host_runtime(
        manifest,
        ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06.forwarding.host"),
        use_in_memory_trace=True,
        plugin_provenance=admission,
    )

    assert seen["wire_application_decision"] == [admission]


def test_contractor_root_forwards_the_composition_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def _recording(name: str, result: object) -> Callable[..., object]:
        def _call(*args: object, **kwargs: object) -> object:
            seen[name] = kwargs.get("plugin_provenance")
            return result

        return _call

    config = MagicMock()
    config.tool_wiring_context = None
    monkeypatch.setattr(contractor_injection, "materialize_runtime_config", lambda *a, **k: config)
    for name in (
        "resolve_memory_platform_wiring",
        "resolve_rag_stack_for_memory_wiring",
        "build_session_manager_from_environment",
    ):
        monkeypatch.setattr(contractor_injection, name, _recording(name, MagicMock()))
    monkeypatch.setattr(contractor_injection, "assert_memory_vector_backend_available", lambda *a: None)
    monkeypatch.setattr(contractor_injection, "resolve_prompt_registry", lambda *a: None)
    monkeypatch.setattr(contractor_injection, "RuntimeContext", MagicMock())
    admission = _admission()

    materialize = contractor_injection._build_strict_runtime_materializer(
        build_context=MagicMock(),
        environment=_env("lab"),
        composition=composition_for_factory_context(MagicMock(), plugin_provenance=admission),
        authorization_boundary=MagicMock(),
        governance_service=None,
        trace_db_path=None,
    )
    materialize(MagicMock(), None)

    assert seen == {
        "resolve_memory_platform_wiring": admission,
        "resolve_rag_stack_for_memory_wiring": admission,
        "build_session_manager_from_environment": admission,
    }


def test_contractor_serving_rebind_keeps_the_composition_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _materialization(ctx: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(contractor_injection, "_build_strict_host_runtime_materialization", _materialization)
    build_context = MagicMock()
    build_context.environment = _env("lab")
    injection = MagicMock()
    injection.environment = build_context.environment
    registry = MagicMock()
    registry.list_agent_ids.return_value = []
    admission = _admission()

    contractor_injection.rebind_strict_external_work_serving_runtime_materialization(
        agent_registry=registry,
        build_context=build_context,
        injection=injection,
        composition=composition_for_factory_context(build_context, plugin_provenance=admission),
    )

    assert captured["composition"].plugin_provenance is admission
