# © Artur Czarnecki. All rights reserved.

"""The L2 sandbox profile: environment class, fixture adapters, egress, explicit budgets.

The class says what data a run may process. Egress is denied unless a tenant allowlist is asked for and
the sandbox provider attests that it enforces it; ``LAB`` never has one and never holds customer data.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.sandbox_network_egress import (
    NetworkEgressScopeError,
    allowlist_enforcement_satisfies_request,
    canonicalize_network_egress_allowlist,
)
from intergrax.runtime.sandbox.contracts import SandboxSecurityCapabilities
from pydantic import model_validator

from ..canonical import canonical_digest
from ..contracts import (
    ArrayOf,
    ArtifactVersionRef,
    CurrencyCode,
    Identifier,
    NetworkEgress,
    PositiveInt,
    ScenarioBlueprint,
    SfxContractModel,
)
from ..contracts.base import NonEmptyArrayOf, sorted_set
from ..intake.environment import DataOrigin, DecisionReference, EnvironmentClass, missing_decisions
from .errors import BlueprintError

SandboxAdapterKind = Literal["FIXTURE_ADAPTER", "STUB_HTTP", "LOCAL_VECTOR_STORE"]
SANDBOX_ADAPTER_KINDS: tuple[SandboxAdapterKind, ...] = (
    "FIXTURE_ADAPTER",
    "LOCAL_VECTOR_STORE",
    "STUB_HTTP",
)
DENY_ALL_EGRESS = NetworkEgress(mode="DENY_ALL", allowlist=())
_CLASS_DECISIONS = ("OD-P-01", "OD-P-03")


class SandboxBudgets(SfxContractModel):
    """Every limit is required: no unbounded and no silently defaulted budget."""

    max_llm_calls: PositiveInt
    max_tool_calls: PositiveInt
    max_total_tokens: PositiveInt
    max_wall_time_seconds: PositiveInt
    max_cost_minor_units: PositiveInt
    currency: CurrencyCode


class TenantEgressAllowlist(SfxContractModel):
    """The exact hosts one tenant may be reached at; no wildcard, no path."""

    tenant_id: Identifier
    hosts: NonEmptyArrayOf[str]


class SandboxL2Profile(SfxContractModel):
    """Profile composition of one blueprint version; ``digest`` identifies it."""

    blueprint_ref: ArtifactVersionRef
    environment_profile: EnvironmentClass
    authority_level: Literal["L1", "L2"]
    adapter_kinds: Annotated[ArrayOf[SandboxAdapterKind], sorted_set()]
    network_egress: NetworkEgress
    budgets: SandboxBudgets
    data_origin: DataOrigin = "SYNTHETIC"
    decisions: Annotated[ArrayOf[DecisionReference], sorted_set("decision_id")] = ()
    #: The tenant whose allowlist ``network_egress`` holds; ``None`` with egress denied.
    egress_tenant_id: Identifier | None = None

    @model_validator(mode="after")
    def _class_rules(self) -> Self:
        open_egress = self.network_egress.mode != "DENY_ALL"
        if self.environment_profile == "LAB" and (self.data_origin != "SYNTHETIC" or open_egress):
            raise ValueError("LAB holds synthetic data only and denies all egress")
        if self.data_origin == "CUSTOMER" and missing_decisions(self.decisions, _CLASS_DECISIONS):
            raise ValueError("customer data needs the signed references of OD-P-01 and OD-P-03")
        if open_egress != (self.egress_tenant_id is not None) or (open_egress and not self.network_egress.allowlist):
            raise ValueError("an allowlist names its tenant and at least one host; denied egress names neither")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self)

    def to_run_budget(self) -> RunBudget:
        """Platform run budget. Cost caps have no field there and stay SFX-enforced."""
        return RunBudget(
            max_llm_calls=self.budgets.max_llm_calls,
            max_tool_calls=self.budgets.max_tool_calls,
            max_total_tokens=self.budgets.max_total_tokens,
            max_wall_time_seconds=self.budgets.max_wall_time_seconds,
        )


def _attested_allowlist(
    allowlist: TenantEgressAllowlist, tenant_id: str, provider: SandboxSecurityCapabilities | None
) -> NetworkEgress:
    """The canonical allowlist, only when the provider proves it enforces no more than these hosts."""
    if allowlist.tenant_id != tenant_id:
        raise BlueprintError("the egress allowlist is of another tenant", code="sfx.profile.egress_tenant")
    try:
        requested = canonicalize_network_egress_allowlist(allowlist.hosts)
    except NetworkEgressScopeError as error:
        raise BlueprintError(
            f"an allowlist entry is not an exact public host: {error}", code="sfx.profile.egress_host"
        ) from error
    if (
        provider is None
        or provider.network_egress_allowlist_enforced is not True
        or provider.enforced_network_hosts is None
        or not allowlist_enforcement_satisfies_request(requested, provider.enforced_network_hosts)
    ):
        raise BlueprintError(
            "the sandbox provider does not attest this allowlist; compose without one (egress denied) "
            "or use a provider that proves exact-host enforcement",
            code="sfx.profile.egress_unattested",
        )
    return NetworkEgress(mode="ALLOWLIST", allowlist=tuple(host.canonical_form() for host in requested.hosts))


def compose_sandbox_profile(
    blueprint: ScenarioBlueprint,
    budgets: SandboxBudgets,
    *,
    authority_level: str,
    network_egress: NetworkEgress = DENY_ALL_EGRESS,
    environment_profile: EnvironmentClass = "LAB",
    data_origin: DataOrigin = "SYNTHETIC",
    decisions: tuple[DecisionReference, ...] = (),
    tenant_allowlist: TenantEgressAllowlist | None = None,
    provider: SandboxSecurityCapabilities | None = None,
) -> SandboxL2Profile:
    """Compose the profile; L3, elevation above the blueprint and unattested egress are refused."""
    blueprint.verify_digest()
    if authority_level not in ("L1", "L2"):
        raise BlueprintError("a sandbox profile is L1 or L2; L3 is never granted", code="sfx.profile.authority")
    if authority_level > blueprint.authority_level:
        raise BlueprintError("a profile never elevates the blueprint authority", code="sfx.profile.elevation")
    if network_egress.mode != "DENY_ALL" or network_egress.allowlist:
        raise BlueprintError(
            "egress is opened only by a tenant allowlist, never by a network setting", code="sfx.profile.open_egress"
        )
    if environment_profile == "LAB":
        if data_origin != "SYNTHETIC":
            raise BlueprintError(
                "LAB refuses customer data; compose CUSTOMER_SANDBOX or SHADOW", code="sfx.profile.lab_customer_data"
            )
        if tenant_allowlist is not None:
            raise BlueprintError("LAB denies all egress", code="sfx.profile.open_egress")
    missing = missing_decisions(decisions, _CLASS_DECISIONS) if data_origin == "CUSTOMER" else ()
    if missing:
        raise BlueprintError(
            f"{environment_profile} is switched off for customer data: hand in the signed {', '.join(missing)}",
            code="sfx.profile.class_not_enabled",
        )
    egress = DENY_ALL_EGRESS
    if tenant_allowlist is not None:
        egress = _attested_allowlist(tenant_allowlist, blueprint.tenant_id, provider)
    return SandboxL2Profile(
        blueprint_ref=blueprint.artifact_ref(),
        environment_profile=environment_profile,
        authority_level=authority_level,
        adapter_kinds=SANDBOX_ADAPTER_KINDS,
        network_egress=egress,
        budgets=budgets,
        data_origin=data_origin,
        decisions=decisions,
        egress_tenant_id=None if tenant_allowlist is None else tenant_allowlist.tenant_id,
    )
