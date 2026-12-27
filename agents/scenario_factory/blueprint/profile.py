# © Artur Czarnecki. All rights reserved.

"""The L2 sandbox profile: LAB, fixture adapters, egress deny, explicit budgets."""

from __future__ import annotations

from typing import Annotated, Literal

from intergrax.contracts.run_budget import RunBudget

from ..canonical import canonical_digest
from ..contracts import (
    ArrayOf,
    ArtifactVersionRef,
    CurrencyCode,
    NetworkEgress,
    PositiveInt,
    ScenarioBlueprint,
    SfxContractModel,
)
from ..contracts.base import sorted_set
from .errors import BlueprintError

SandboxAdapterKind = Literal["FIXTURE_ADAPTER", "STUB_HTTP", "LOCAL_VECTOR_STORE"]
SANDBOX_ADAPTER_KINDS: tuple[SandboxAdapterKind, ...] = (
    "FIXTURE_ADAPTER",
    "LOCAL_VECTOR_STORE",
    "STUB_HTTP",
)
DENY_ALL_EGRESS = NetworkEgress(mode="DENY_ALL", allowlist=())


class SandboxBudgets(SfxContractModel):
    """Every limit is required: no unbounded and no silently defaulted budget."""

    max_llm_calls: PositiveInt
    max_tool_calls: PositiveInt
    max_total_tokens: PositiveInt
    max_wall_time_seconds: PositiveInt
    max_cost_minor_units: PositiveInt
    currency: CurrencyCode


class SandboxL2Profile(SfxContractModel):
    """Profile composition of one blueprint version; ``digest`` identifies it."""

    blueprint_ref: ArtifactVersionRef
    environment_profile: Literal["LAB"]
    authority_level: Literal["L1", "L2"]
    adapter_kinds: Annotated[ArrayOf[SandboxAdapterKind], sorted_set()]
    network_egress: NetworkEgress
    budgets: SandboxBudgets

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


def compose_sandbox_profile(
    blueprint: ScenarioBlueprint,
    budgets: SandboxBudgets,
    *,
    authority_level: str,
    network_egress: NetworkEgress = DENY_ALL_EGRESS,
) -> SandboxL2Profile:
    """Compose the profile; L3, elevation above the blueprint and open egress are refused."""
    blueprint.verify_digest()
    if authority_level not in ("L1", "L2"):
        raise BlueprintError("a sandbox profile is L1 or L2; L3 is never granted", code="sfx.profile.authority")
    if authority_level > blueprint.authority_level:
        raise BlueprintError("a profile never elevates the blueprint authority", code="sfx.profile.elevation")
    if network_egress.mode != "DENY_ALL" or network_egress.allowlist:
        raise BlueprintError("the sandbox denies all egress", code="sfx.profile.open_egress")
    return SandboxL2Profile(
        blueprint_ref=blueprint.artifact_ref(),
        environment_profile="LAB",
        authority_level=authority_level,
        adapter_kinds=SANDBOX_ADAPTER_KINDS,
        network_egress=DENY_ALL_EGRESS,
        budgets=budgets,
    )
