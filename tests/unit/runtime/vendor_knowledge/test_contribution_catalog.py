from __future__ import annotations

import importlib.metadata
import sys
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.agent_distribution.ed25519_package_attestation_verifier import Ed25519PackageAttestationVerifier
from intergrax.agent_distribution.package_attestation import StaticPublisherVerificationKeyProvider
from intergrax.agent_distribution.trust import AgentPackageTrustPolicy
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.core.plugins.admission import PluginAdmissionReasonCode, PluginProvenanceAdmission
from intergrax.core.plugins.discovery import reset_entry_point_spec_cache_for_tests
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.runtime.vendor_knowledge.contribution import (
    VendorKnowledgeProviderContribution,
)
from intergrax.runtime.vendor_knowledge.contribution_catalog import (
    VENDOR_KNOWLEDGE_PROVIDER_ENTRY_POINT_GROUP,
    VendorKnowledgeContributionCatalog,
    VendorKnowledgePluginConflict,
    VendorKnowledgePluginLoadError,
    build_default_vendor_knowledge_contribution_catalog,
    build_vendor_knowledge_adapter_registry,
    build_vendor_knowledge_source_plugin_registry,
)
from intergrax.runtime.vendor_knowledge.slack_contribution import (
    build_slack_vendor_knowledge_contribution,
)
from tests.support.entry_point_distribution import publish_entry_point_distribution


class _EntryPoint:
    def __init__(self, name: str, target: object) -> None:
        self.name = name
        self.value = "fixture:target"
        self._target = target

    def load(self) -> object:
        return self._target


class _EntryPoints:
    def __init__(self, entries: tuple[_EntryPoint, ...]) -> None:
        self._entries = entries

    def select(self, *, group: str) -> tuple[_EntryPoint, ...]:
        assert group == VENDOR_KNOWLEDGE_PROVIDER_ENTRY_POINT_GROUP
        return self._entries


def _empty_contribution(
    provider_id: str = "fixture",
) -> VendorKnowledgeProviderContribution:
    return VendorKnowledgeProviderContribution(
        provider_id=provider_id,
        integration_category=IntegrationCategory.ISSUE_TRACKER,
    )


def test_builtin_catalog_is_deterministic_and_databricks_has_connection_only() -> None:
    first = build_default_vendor_knowledge_contribution_catalog()
    second = build_default_vendor_knowledge_contribution_catalog()

    assert [item.provider_key for item in first.list_contributions()] == [
        item.provider_key for item in second.list_contributions()
    ]
    databricks = next(item for item in first.list_contributions() if item.provider_id == "databricks")
    assert not databricks.adapters
    assert not databricks.source_plugins
    assert not databricks.indexed_materializers
    assert not databricks.live_contributions


def test_catalog_identical_registration_is_idempotent_and_conflicts_fail_closed() -> None:
    contribution = _empty_contribution()
    catalog = VendorKnowledgeContributionCatalog((contribution,))
    catalog.register(contribution)
    assert catalog.list_contributions() == (contribution,)

    with pytest.raises(VendorKnowledgePluginConflict, match="conflicting_provider"):
        catalog.register(replace(contribution, contract_version="fixture.v2"))


def test_opt_in_entry_point_contribution_reaches_both_registries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contribution = build_slack_vendor_knowledge_contribution()
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda: _EntryPoints((_EntryPoint("fixture-slack", contribution),)),
    )

    catalog = build_default_vendor_knowledge_contribution_catalog(
        discover_entry_points=True,
        require_plugin_provenance=False,
        built_in_builders=(),
    )

    assert catalog.list_contributions() == (contribution,)
    assert len(build_vendor_knowledge_adapter_registry(catalog).registered_keys()) == 1
    assert len(build_vendor_knowledge_source_plugin_registry(catalog).list_plugins()) == 1


def test_external_builtin_identity_conflict_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda: _EntryPoints((_EntryPoint("fixture-slack", build_slack_vendor_knowledge_contribution()),)),
    )

    with pytest.raises(VendorKnowledgePluginConflict, match="conflicting_provider"):
        build_default_vendor_knowledge_contribution_catalog(discover_entry_points=True, require_plugin_provenance=False)


@pytest.mark.parametrize(
    "target",
    [object(), lambda: object(), lambda: (_ for _ in ()).throw(RuntimeError("secret"))],
)
def test_malformed_external_plugin_fails_without_raw_exception(
    monkeypatch: pytest.MonkeyPatch,
    target: object,
) -> None:
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda: _EntryPoints((_EntryPoint("fixture-invalid", target),)),
    )

    with pytest.raises(VendorKnowledgePluginLoadError) as error:
        build_default_vendor_knowledge_contribution_catalog(
            discover_entry_points=True,
            require_plugin_provenance=False,
            built_in_builders=(),
        )
    assert "secret" not in str(error.value)


_SEC06_PROVIDER_ID = "sec06-fixture"
_SEC06_SOURCE = f"""from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.runtime.vendor_knowledge.contribution import VendorKnowledgeProviderContribution


def Plugin():
    return VendorKnowledgeProviderContribution(
        provider_id="{_SEC06_PROVIDER_ID}",
        integration_category=IntegrationCategory.ISSUE_TRACKER,
    )
"""


@pytest.fixture
def unattested_provider_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    module = f"sec06_vk_{uuid.uuid4().hex}"
    publish_entry_point_distribution(
        tmp_path,
        group=VENDOR_KNOWLEDGE_PROVIDER_ENTRY_POINT_GROUP,
        name="sec06",
        module=module,
        source=_SEC06_SOURCE,
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    reset_entry_point_spec_cache_for_tests()
    yield module
    reset_entry_point_spec_cache_for_tests()
    sys.modules.pop(module, None)


def _posture(
    execution_mode: ExecutionMode,
    application_profile: ApplicationProfile,
) -> ApplicationEnvironmentProfile:
    lab = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06-vk")
    return lab.model_copy(update={"execution_mode": execution_mode, "application_profile": application_profile})


@pytest.mark.parametrize(
    ("execution_mode", "application_profile"),
    [
        (ExecutionMode.STRICT, ApplicationProfile.LAB),
        (ExecutionMode.BALANCED, ApplicationProfile.PRODUCT),
    ],
    ids=["strict", "product"],
)
def test_sec_06_fail_closed_posture_refuses_unattested_provider_before_import(
    unattested_provider_module: str,
    execution_mode: ExecutionMode,
    application_profile: ApplicationProfile,
) -> None:
    env = _posture(execution_mode, application_profile)

    with pytest.raises(SecurityConfigurationError) as error:
        build_default_vendor_knowledge_contribution_catalog(
            discover_entry_points=True,
            require_plugin_provenance=wiring_fails_closed(env),
        )

    assert error.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert unattested_provider_module not in sys.modules


def test_sec_06_default_call_refuses_unattested_provider_before_import(
    unattested_provider_module: str,
) -> None:
    with pytest.raises(SecurityConfigurationError) as error:
        build_default_vendor_knowledge_contribution_catalog(discover_entry_points=True)

    assert error.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert unattested_provider_module not in sys.modules


def test_sec_06_supplied_admission_rejection_keeps_provider_unloaded(
    unattested_provider_module: str,
) -> None:
    provenance = PluginProvenanceAdmission(
        trust_policy=AgentPackageTrustPolicy(),
        attestation_verifier=Ed25519PackageAttestationVerifier(key_provider=StaticPublisherVerificationKeyProvider({})),
        attestations={},
    )

    with pytest.raises(SecurityConfigurationError) as error:
        build_default_vendor_knowledge_contribution_catalog(
            discover_entry_points=True,
            plugin_provenance=provenance,
            require_plugin_provenance=False,
        )

    assert error.value.reason_code == PluginAdmissionReasonCode.PLUGIN_PROVENANCE_MISSING.value
    assert unattested_provider_module not in sys.modules


def test_sec_06_lab_control_loads_unattested_provider(
    unattested_provider_module: str,
) -> None:
    lab = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06-vk")

    catalog = build_default_vendor_knowledge_contribution_catalog(
        discover_entry_points=True,
        require_plugin_provenance=wiring_fails_closed(lab),
    )

    assert unattested_provider_module in sys.modules
    assert _SEC06_PROVIDER_ID in {item.provider_id for item in catalog.list_contributions()}
