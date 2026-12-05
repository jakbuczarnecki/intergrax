# © Artur Czarnecki. All rights reserved.

"""Strict GCA host authority binding for external contractor adapter (EC04 R05–R09)."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.runtime_policy_bundle import (
    PolicyBundleRule,
    build_immutable_runtime_policy_bundle,
)
from intergrax.integrations.contracts.external_work import ExternalWorkIntegration
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from testing_support.builder import build_runtime_request_for_tests
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)

from external_contractor_adapter.external_contractor_adapter_agent import (
    ExternalContractorAdapterAgent,
)
from external_contractor_adapter.strict_host_dependency_injection import (
    StrictExternalWorkHostAgentInjectionError,
    StrictExternalWorkHostRuntimeMaterialization,
    validate_strict_external_work_host_runtime_authority,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_T0 = datetime(2026, 7, 20, 12, 0, 0, tzinfo=UTC)


def _policy_bundle(*, digest_mismatch: bool = False) -> object:
    bundle = build_immutable_runtime_policy_bundle(
        bundle_id="gca-strict-host",
        version="1.0.0",
        rules=(PolicyBundleRule(rule_id="r1", description="allow", effect="allow"),),
        issued_at=_T0,
    )
    if digest_mismatch:
        return bundle.model_copy(update={"canonical_digest": "sha256:deadbeef"})
    return bundle


def test_validate_authority_requires_tool_admission() -> None:
    with pytest.raises(StrictExternalWorkHostAgentInjectionError, match="dependency_concurrency_admission"):
        validate_strict_external_work_host_runtime_authority(
            dependency_concurrency_admission=None,
            immutable_policy_bundle=_policy_bundle(),
        )


def test_validate_authority_rejects_missing_policy_bundle() -> None:
    admission = tool_dependency_concurrency_admission_configuration("probe.tool")
    with pytest.raises(StrictExternalWorkHostAgentInjectionError, match="ImmutableRuntimePolicyBundle"):
        validate_strict_external_work_host_runtime_authority(
            dependency_concurrency_admission=admission,
            immutable_policy_bundle=None,
        )


def test_validate_authority_rejects_policy_digest_mismatch() -> None:
    admission = tool_dependency_concurrency_admission_configuration("probe.tool")
    with pytest.raises(StrictExternalWorkHostAgentInjectionError, match="canonical_digest"):
        validate_strict_external_work_host_runtime_authority(
            dependency_concurrency_admission=admission,
            immutable_policy_bundle=_policy_bundle(digest_mismatch=True),
        )


def test_validate_authority_accepts_host_exact_bindings() -> None:
    admission = tool_dependency_concurrency_admission_configuration(
        "probe.tool",
        max_concurrent_calls=8,
    )
    authority = validate_strict_external_work_host_runtime_authority(
        dependency_concurrency_admission=admission,
        immutable_policy_bundle=_policy_bundle(),
    )
    assert authority.dependency_concurrency_admission is admission
    assert authority.immutable_policy_bundle.bundle_id == "gca-strict-host"


def test_two_host_authorities_remain_isolated() -> None:
    admission_a = tool_dependency_concurrency_admission_configuration("tool.a", max_concurrent_calls=2)
    admission_b = tool_dependency_concurrency_admission_configuration("tool.b", max_concurrent_calls=4)
    bundle_a = build_immutable_runtime_policy_bundle(
        bundle_id="bundle-a",
        version="1",
        rules=(),
        issued_at=_T0,
    )
    bundle_b = build_immutable_runtime_policy_bundle(
        bundle_id="bundle-b",
        version="1",
        rules=(),
        issued_at=_T0,
    )
    auth_a = validate_strict_external_work_host_runtime_authority(
        dependency_concurrency_admission=admission_a,
        immutable_policy_bundle=bundle_a,
    )
    auth_b = validate_strict_external_work_host_runtime_authority(
        dependency_concurrency_admission=admission_b,
        immutable_policy_bundle=bundle_b,
    )
    assert auth_a is not auth_b
    assert auth_a.dependency_concurrency_admission != auth_b.dependency_concurrency_admission


def test_strict_build_context_fail_closed_without_binding() -> None:
    agent = ExternalContractorAdapterAgent(
        external_work=MagicMock(spec=ExternalWorkIntegration),
        sanctioned_operation_port=MagicMock(),
        require_sanctioned_external_work_mutations=True,
    )
    with pytest.raises(StrictExternalWorkHostAgentInjectionError, match="runtime materialization binding"):
        agent.build_context(build_runtime_request_for_tests())


def test_strict_build_context_uses_host_materializer() -> None:
    call_log: list[str] = []

    def _materialize(request: RuntimeRequest, llm: object | None):
        call_log.append("host_materialize")
        assert llm is not None
        _ = request
        return MagicMock()

    admission = tool_dependency_concurrency_admission_configuration("probe.tool")
    authority = validate_strict_external_work_host_runtime_authority(
        dependency_concurrency_admission=admission,
        immutable_policy_bundle=_policy_bundle(),
    )
    materialization = StrictExternalWorkHostRuntimeMaterialization(
        authority=authority,
        materialize_runtime_context=_materialize,
    )
    agent = ExternalContractorAdapterAgent(require_sanctioned_external_work_mutations=True)
    agent.inject_strict_external_work_host_runtime_materialization(materialization)
    agent.build_context(build_runtime_request_for_tests())
    assert call_log == ["host_materialize"]


def _strict_injection(
    boundary: object | None,
    *,
    governance_service: object | None = None,
) -> object:
    from governed_contractor_application.host.strict_external_work_authoritative_factory_injection import (
        StrictExternalWorkHostAgentInjection,
    )

    return StrictExternalWorkHostAgentInjection(
        external_work=MagicMock(spec=ExternalWorkIntegration),
        authorization_boundary=boundary,
        sanctioned_operation_port=MagicMock(),
        immutable_policy_bundle=_policy_bundle(),
        governance_service=governance_service,
    )


def _strict_build_context() -> MagicMock:
    env = MagicMock()
    env.reliability_profile.dependency_concurrency_admission = tool_dependency_concurrency_admission_configuration(
        "probe.tool"
    )
    ctx = MagicMock()
    ctx.environment = env
    ctx.settings = None
    return ctx


def test_strict_materialization_fails_closed_without_authorization_boundary() -> None:
    from governed_contractor_application.host import (
        strict_external_work_authoritative_factory_injection as mod,
    )

    with pytest.raises(StrictExternalWorkHostAgentInjectionError, match="authorization boundary"):
        mod._build_strict_host_runtime_materialization(
            _strict_build_context(),
            injection=_strict_injection(None),
            composition=None,
        )


def _materialize_with_stubbed_runtime(
    monkeypatch: pytest.MonkeyPatch,
    injection: object,
) -> dict[str, object]:
    from types import SimpleNamespace

    from governed_contractor_application.host import (
        strict_external_work_authoritative_factory_injection as mod,
    )

    config = SimpleNamespace(
        meaningful_side_effect_authorization=None,
        integration_profile=None,
        tenant_id="t1",
        llm_adapter=None,
        tool_wiring_context=None,
    )
    built: dict[str, object] = {}

    class _RuntimeContextStub:
        @staticmethod
        def build(**kwargs: object) -> object:
            built.update(kwargs)
            return MagicMock()

    monkeypatch.setattr(mod, "materialize_runtime_config", lambda *a, **k: config)
    monkeypatch.setattr(mod, "resolve_memory_platform_wiring", lambda *a, **k: MagicMock())
    monkeypatch.setattr(mod, "resolve_rag_stack_for_memory_wiring", lambda *a, **k: MagicMock())
    monkeypatch.setattr(mod, "assert_memory_vector_backend_available", lambda *a, **k: None)
    monkeypatch.setattr(mod, "build_session_manager_from_environment", lambda *a, **k: MagicMock())
    monkeypatch.setattr(mod, "resolve_prompt_registry", lambda *a, **k: MagicMock())
    monkeypatch.setattr(mod, "RuntimeContext", _RuntimeContextStub)

    materialization = mod._build_strict_host_runtime_materialization(
        _strict_build_context(),
        injection=injection,
        composition=None,
    )
    materialization.materialize_runtime_context(build_runtime_request_for_tests(), None)
    return built


def test_strict_materializer_attaches_host_authorization_boundary_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary = MagicMock()
    built = _materialize_with_stubbed_runtime(monkeypatch, _strict_injection(boundary))
    assert built["config"].meaningful_side_effect_authorization is boundary


def test_strict_materializer_passes_host_governance_service_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    governance_service = MagicMock()
    built = _materialize_with_stubbed_runtime(
        monkeypatch,
        _strict_injection(MagicMock(), governance_service=governance_service),
    )
    assert built["governance_service"] is governance_service


def test_strict_materializer_never_fabricates_governance_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = _materialize_with_stubbed_runtime(monkeypatch, _strict_injection(MagicMock()))
    assert built["governance_service"] is None


def test_strict_materialization_binds_host_admission_and_policy_bundle() -> None:
    from governed_contractor_application.host import (
        strict_external_work_authoritative_factory_injection as mod,
    )

    ctx = _strict_build_context()
    injection = _strict_injection(MagicMock())
    materialization = mod._build_strict_host_runtime_materialization(
        ctx,
        injection=injection,
        composition=None,
    )
    authority = materialization.authority
    assert authority.dependency_concurrency_admission is (
        ctx.environment.reliability_profile.dependency_concurrency_admission
    )
    assert authority.immutable_policy_bundle is injection.immutable_policy_bundle
    assert authority.immutable_policy_bundle.bundle_id == "gca-strict-host"
    assert authority.immutable_policy_bundle.version == "1.0.0"


def test_strict_materialization_rejects_contradictory_build_context_admission() -> None:
    from dataclasses import replace

    from governed_contractor_application.host import (
        strict_external_work_authoritative_factory_injection as mod,
    )

    host_env = MagicMock()
    host_env.reliability_profile.dependency_concurrency_admission = tool_dependency_concurrency_admission_configuration(
        "probe.tool", max_concurrent_calls=4
    )
    with pytest.raises(StrictExternalWorkHostAgentInjectionError, match="contradicts host authority"):
        mod._build_strict_host_runtime_materialization(
            _strict_build_context(),
            injection=replace(_strict_injection(MagicMock()), environment=host_env),
            composition=None,
        )
