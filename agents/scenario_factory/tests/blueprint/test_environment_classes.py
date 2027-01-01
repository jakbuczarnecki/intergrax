# © Artur Czarnecki. All rights reserved.

"""SFP-S7-01: the customer classes compose, unattested egress is refused and ``LAB`` takes no customer data."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.sandbox_network_egress import canonicalize_network_egress_allowlist
from intergrax.runtime.sandbox.contracts import SandboxSecurityCapabilities
from pydantic import ValidationError

from agents.scenario_factory.blueprint import (
    BlueprintError,
    SandboxL2Profile,
    TenantEgressAllowlist,
    compose_sandbox_profile,
)
from agents.scenario_factory.contracts import NetworkEgress
from agents.scenario_factory.intake.environment import DecisionId, DecisionReference
from agents.scenario_factory.safety import EgressDenied, platform_egress_requirement, require_egress
from agents.scenario_factory.safety.egress import egress_findings
from agents.scenario_factory.tests.safety.support import reference_files, snapshot

from .test_sfx_blueprint import budgets, composed

pytestmark = pytest.mark.unit

_CLASSES = ("CUSTOMER_SANDBOX", "SHADOW")


def _decision(decision_id: DecisionId) -> DecisionReference:
    return DecisionReference(decision_id=decision_id, reference=f"decisions/{decision_id}", signed_by="operator-1")


def _attests(*hosts: str) -> SandboxSecurityCapabilities:
    return SandboxSecurityCapabilities(
        isolation_tier="container",
        provider_id="test-double",
        network_egress_allowlist_enforced=True,
        enforced_network_hosts=canonicalize_network_egress_allowlist(hosts),
    )


def _compose(**options: object) -> SandboxL2Profile:
    blueprint = composed().blueprint
    return compose_sandbox_profile(blueprint, budgets(), authority_level="L2", **options)  # type: ignore[arg-type]


def _allowlist(*hosts: str, tenant_id: str | None = None) -> TenantEgressAllowlist:
    return TenantEgressAllowlist(tenant_id=tenant_id or composed().blueprint.tenant_id, hosts=hosts)


def _listed(environment: str = "SHADOW") -> SandboxL2Profile:
    return _compose(
        environment_profile=environment,
        tenant_allowlist=_allowlist("api.tenant.example.com"),
        provider=_attests("api.tenant.example.com"),
    )


@pytest.mark.parametrize("environment", _CLASSES)
def test_a_customer_class_composes_with_denied_egress_and_carries_its_class(environment: str) -> None:
    profile = _compose(environment_profile=environment)

    assert (profile.environment_profile, profile.data_origin) == (environment, "SYNTHETIC")
    assert profile.network_egress.mode == "DENY_ALL"
    assert profile.digest != _compose().digest


@pytest.mark.parametrize("environment", _CLASSES)
@pytest.mark.parametrize("given", [(), ("OD-P-01",), ("OD-P-03",), ("OD-P-02",)])
def test_a_class_is_switched_off_for_customer_data_without_the_signed_references(
    environment: str, given: tuple[DecisionId, ...]
) -> None:
    with pytest.raises(BlueprintError) as refused:
        _compose(
            environment_profile=environment,
            data_origin="CUSTOMER",
            decisions=tuple(_decision(item) for item in given),
        )

    assert refused.value.code == "sfx.profile.class_not_enabled"


def test_the_signed_references_switch_a_class_on() -> None:
    profile = _compose(
        environment_profile="CUSTOMER_SANDBOX",
        data_origin="CUSTOMER",
        decisions=(_decision("OD-P-01"), _decision("OD-P-03")),
    )

    assert profile.data_origin == "CUSTOMER"
    assert [item.decision_id for item in profile.decisions] == ["OD-P-01", "OD-P-03"]


def test_lab_refuses_customer_data_even_with_every_reference() -> None:
    with pytest.raises(BlueprintError) as refused:
        _compose(data_origin="CUSTOMER", decisions=(_decision("OD-P-01"), _decision("OD-P-03")))
    assert refused.value.code == "sfx.profile.lab_customer_data"

    with pytest.raises(ValidationError):
        SandboxL2Profile.model_validate({**_compose().model_dump(), "data_origin": "CUSTOMER"})


def test_lab_takes_no_allowlist_and_no_class_takes_a_network_setting() -> None:
    with pytest.raises(BlueprintError) as lab:
        _compose(tenant_allowlist=_allowlist("api.tenant.example.com"), provider=_attests("api.tenant.example.com"))
    with pytest.raises(BlueprintError) as raw:
        _compose(
            environment_profile="SHADOW",
            network_egress=NetworkEgress(mode="ALLOWLIST", allowlist=("api.tenant.example.com",)),
        )

    assert (lab.value.code, raw.value.code) == ("sfx.profile.open_egress", "sfx.profile.open_egress")


@pytest.mark.parametrize(
    "provider",
    [
        None,
        SandboxSecurityCapabilities(
            isolation_tier="container", provider_id="deny-only", network_egress_deny_enforced=True
        ),
        _attests(),
        _attests("api.tenant.example.com", "evil.example.org"),
        _attests("other.example.com"),
    ],
    ids=["no-provider", "deny-only", "empty", "wider", "other"],
)
def test_an_allowlist_the_provider_does_not_attest_is_refused(provider: SandboxSecurityCapabilities | None) -> None:
    with pytest.raises(BlueprintError) as refused:
        _compose(
            environment_profile="SHADOW",
            tenant_allowlist=_allowlist("api.tenant.example.com"),
            provider=provider,
        )

    assert refused.value.code == "sfx.profile.egress_unattested"


@pytest.mark.parametrize("host", ["*.example.com", "localhost", "10.0.0.1", "https://a.example.com/path"])
def test_an_allowlist_entry_that_is_not_an_exact_public_host_is_refused(host: str) -> None:
    with pytest.raises(BlueprintError) as refused:
        _compose(environment_profile="SHADOW", tenant_allowlist=_allowlist(host))

    assert refused.value.code == "sfx.profile.egress_host"


def test_the_allowlist_of_another_tenant_is_refused() -> None:
    with pytest.raises(BlueprintError) as refused:
        _compose(environment_profile="SHADOW", tenant_allowlist=_allowlist("api.example.com", tenant_id="tenant-z"))

    assert refused.value.code == "sfx.profile.egress_tenant"


def test_only_the_listed_origin_of_the_tenant_is_allowed() -> None:
    profile = _listed()
    tenant = composed().blueprint.tenant_id

    require_egress(profile, tenant_id=tenant, destination="https://api.tenant.example.com/v1/orders?x=1")
    assert platform_egress_requirement(profile, isolation_tier="container").network_egress == "allowlist"


@pytest.mark.parametrize(
    "destination",
    [
        "https://evil.example.org/",
        "http://api.tenant.example.com/",
        "https://api.tenant.example.com:8443/",
        "https://api.tenant.example.com.evil.example.org/",
        "https://api.tenant.example.com@evil.example.org/",
        "https://user:x@api.tenant.example.com/",
        "https://evil.example.org\\@api.tenant.example.com/",
        "https://api.tenant.example.com\n@evil.example.org/",
        "api.tenant.example.com",
        "https://[::1/",
        "",
    ],
)
def test_egress_outside_the_tenant_allowlist_is_denied(destination: str) -> None:
    with pytest.raises(EgressDenied) as denied:
        require_egress(_listed(), tenant_id=composed().blueprint.tenant_id, destination=destination)

    assert denied.value.code == "sfx.safety.egress.denied"


def test_another_tenant_and_a_denying_profile_reach_nothing() -> None:
    url = "https://api.tenant.example.com/"
    with pytest.raises(EgressDenied) as other:
        require_egress(_listed(), tenant_id="tenant-z", destination=url)
    with pytest.raises(EgressDenied) as closed:
        require_egress(_compose(environment_profile="SHADOW"), tenant_id="tenant-z", destination=url)

    assert (other.value.code, closed.value.code) == ("sfx.safety.egress.tenant", "sfx.safety.egress.denied")


def test_the_static_gate_accepts_the_attested_allowlist_and_rejects_a_forged_one(tmp_path: Path) -> None:
    tree = snapshot(tmp_path, reference_files())
    forged = _compose().model_copy(update={"network_egress": _listed().network_egress})

    assert egress_findings(tree, _listed()) == egress_findings(tree, _compose())
    assert [item.code for item in egress_findings(tree, forged)] == ["sfx.safety.egress.profile_open"]
    with pytest.raises(EgressDenied):
        require_egress(forged, tenant_id="tenant-z", destination="https://api.tenant.example.com/")
