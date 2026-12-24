# © Artur Czarnecki. All rights reserved.

"""SEC-06 (OD-PDC-SCOPE-07): the shared entry-point admission step and its RuntimeConfig carriers.

The distributions are real and published on ``sys.path``; the publisher key is generated at run time.
"""

from __future__ import annotations

import base64
import sys
import uuid
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from intergrax.agent_distribution.ed25519_package_attestation_verifier import Ed25519PackageAttestationVerifier
from intergrax.agent_distribution.identity import AgentPackageIdentity
from intergrax.agent_distribution.package_attestation import (
    AgentPackageAttestationStatement,
    StaticPublisherVerificationKeyProvider,
)
from intergrax.agent_distribution.trust import AgentPackageTrustPolicy
from intergrax.agents.reference_harness import LabHarnessContext
from intergrax.applications._shared.application_composition_context import composition_for_factory_context
from intergrax.applications._shared.runtime_config_bridge import materialize_runtime_config
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.core.plugins.admission import (
    PluginAdmissionReasonCode,
    PluginProvenanceAdmission,
    PluginProvenanceAttestation,
    admit_entry_point_specs,
    installed_tree_digest,
    require_entry_point_admitted,
)
from intergrax.core.plugins.discovery import (
    EP_CONTEXT,
    EP_TOOLS,
    EntryPointSpec,
    iter_entry_point_specs,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from testing_support.builder import FakeLLMAdapter, build_runtime_request_for_tests
from tests.support.entry_point_distribution import (
    DISTRIBUTION_VERSION,
    UNATTESTED_DISTRIBUTION,
    publish_entry_point_distribution,
)

pytestmark = [pytest.mark.unit]

_PUBLISHER = "sec06-publisher"
_KEY_ID = "sec06-key-1"
_NOW = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)


@pytest.fixture
def specs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, EntryPointSpec]]:
    suffix = uuid.uuid4().hex
    third = publish_entry_point_distribution(tmp_path, group=EP_TOOLS, name="third", module=f"sec06_third_{suffix}")
    monkeypatch.syspath_prepend(str(tmp_path))
    reset_entry_point_spec_cache_for_tests()
    (third_spec,) = (spec for spec in iter_entry_point_specs(EP_TOOLS) if spec.name == "third")
    # A genuine platform entry point (the installed builtin context plugin), listed here as a tool.
    (builtin,) = (spec for spec in iter_entry_point_specs(EP_CONTEXT) if spec.name == "builtin")
    first = builtin.value.partition(":")[0]
    imported_before = first in sys.modules
    yield {"third": third_spec, "first": replace(builtin, group=EP_TOOLS, name="first")}
    reset_entry_point_spec_cache_for_tests()
    assert third not in sys.modules
    assert (first in sys.modules) is imported_before


def _admission(site: Path, *, attest: bool) -> PluginProvenanceAdmission:
    private_key = Ed25519PrivateKey.generate()
    provider = StaticPublisherVerificationKeyProvider(
        {(_PUBLISHER, _KEY_ID): private_key.public_key().public_bytes_raw()}
    )
    attestations: dict[str, PluginProvenanceAttestation] = {}
    if attest:
        digest = installed_tree_digest(UNATTESTED_DISTRIBUTION, search_path=[str(site)])
        assert digest is not None
        identity = AgentPackageIdentity(
            distribution_package_id=UNATTESTED_DISTRIBUTION,
            package_version=DISTRIBUTION_VERSION,
            package_digest=digest,
        )
        statement = AgentPackageAttestationStatement.from_package_identity(
            package_identity=identity, publisher_id=_PUBLISHER, key_id=_KEY_ID
        )
        attestations[UNATTESTED_DISTRIBUTION] = PluginProvenanceAttestation(
            distribution=UNATTESTED_DISTRIBUTION,
            package_version=DISTRIBUTION_VERSION,
            package_digest=digest,
            publisher_id=_PUBLISHER,
            attestation_id="att-sec06",
            key_id=_KEY_ID,
            signature_b64=base64.b64encode(private_key.sign(statement.canonical_bytes())).decode(),
        )
    return PluginProvenanceAdmission(
        trust_policy=AgentPackageTrustPolicy(),
        attestation_verifier=Ed25519PackageAttestationVerifier(key_provider=provider),
        attestations=attestations,
        installed_version_resolver=lambda _name: DISTRIBUTION_VERSION,
        installed_digest_resolver=lambda name: installed_tree_digest(name, search_path=[str(site)]),
        clock=lambda: _NOW,
    )


@pytest.mark.parametrize("require", [True, False])
@pytest.mark.parametrize("with_admission", [True, False])
def test_first_party_admitted_on_every_posture(
    specs: dict[str, EntryPointSpec], tmp_path: Path, with_admission: bool, require: bool
) -> None:
    provenance = _admission(tmp_path, attest=False) if with_admission else None
    admitted, rejected = admit_entry_point_specs(
        (specs["first"],), group=EP_TOOLS, provenance=provenance, require_provenance=require
    )
    assert admitted == (specs["first"],)
    assert rejected == ()


def test_third_party_without_admission_is_refused_when_required(specs: dict[str, EntryPointSpec]) -> None:
    with pytest.raises(SecurityConfigurationError) as refused:
        admit_entry_point_specs(
            (specs["first"], specs["third"]), group=EP_TOOLS, provenance=None, require_provenance=True
        )
    assert refused.value.reason_code == PLUGIN_TRUST_POLICY_MISSING


def test_third_party_without_admission_is_admitted_when_not_required(specs: dict[str, EntryPointSpec]) -> None:
    admitted, rejected = admit_entry_point_specs(
        (specs["first"], specs["third"]), group=EP_TOOLS, provenance=None, require_provenance=False
    )
    assert admitted == (specs["first"], specs["third"])
    assert rejected == ()


@pytest.mark.parametrize("require", [True, False])
def test_third_party_rejected_by_supplied_admission(
    specs: dict[str, EntryPointSpec], tmp_path: Path, require: bool
) -> None:
    admitted, rejected = admit_entry_point_specs(
        (specs["first"], specs["third"]),
        group=EP_TOOLS,
        provenance=_admission(tmp_path, attest=False),
        require_provenance=require,
    )
    assert admitted == (specs["first"],)
    assert [item.spec for item in rejected] == [specs["third"]]
    assert rejected[0].reason_code is PluginAdmissionReasonCode.PLUGIN_PROVENANCE_MISSING


@pytest.mark.parametrize("require", [True, False])
def test_third_party_admitted_by_supplied_admission(
    specs: dict[str, EntryPointSpec], tmp_path: Path, require: bool
) -> None:
    admitted, rejected = admit_entry_point_specs(
        (specs["third"],),
        group=EP_TOOLS,
        provenance=_admission(tmp_path, attest=True),
        require_provenance=require,
    )
    assert admitted == (specs["third"],)
    assert rejected == ()


def test_single_id_step_raises_on_missing_admission_and_on_rejection(
    specs: dict[str, EntryPointSpec], tmp_path: Path
) -> None:
    with pytest.raises(SecurityConfigurationError) as missing:
        require_entry_point_admitted(specs["third"], provenance=None, require_provenance=True)
    assert missing.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    with pytest.raises(SecurityConfigurationError) as rejected:
        require_entry_point_admitted(
            specs["third"], provenance=_admission(tmp_path, attest=False), require_provenance=False
        )
    assert rejected.value.reason_code == PluginAdmissionReasonCode.PLUGIN_PROVENANCE_MISSING.value
    require_entry_point_admitted(specs["first"], provenance=None, require_provenance=True)


@pytest.mark.parametrize(
    ("execution_mode", "application_profile", "required"),
    [
        (ExecutionMode.STRICT, None, True),
        (None, ApplicationProfile.PRODUCT, True),
        (None, None, False),
    ],
    ids=["strict", "product", "lab"],
)
def test_materialize_runtime_config_carries_plugin_provenance(
    execution_mode: ExecutionMode | None,
    application_profile: ApplicationProfile | None,
    required: bool,
) -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06.bridge")
    env = env.model_copy(update={"context_profile": env.context_profile.model_copy(update={"enable_rag": False})})
    if execution_mode is not None:
        env = env.model_copy(update={"execution_mode": execution_mode})
    if application_profile is not None:
        env = env.model_copy(update={"meta": env.meta.model_copy(update={"application_profile": application_profile})})
    request = build_runtime_request_for_tests(
        seed="sec06-bridge",
        tenant_id="tenant-sec06",
        agent_id="echo",
        user_id="user-sec06",
        session_id="session-sec06",
        message="hello",
    )
    harness = LabHarnessContext(policy_bundle=RuntimePolicyBundle())
    provenance = MagicMock(spec=PluginProvenanceAdmission)
    composition = composition_for_factory_context(MagicMock(), plugin_provenance=provenance)

    composed = materialize_runtime_config(request, harness, env, llm_adapter=FakeLLMAdapter(), composition=composition)
    bare = materialize_runtime_config(request, harness, env, llm_adapter=FakeLLMAdapter())

    assert composed.plugin_provenance is provenance
    assert bare.plugin_provenance is None
    assert composed.require_plugin_provenance is required
    assert bare.require_plugin_provenance is required
