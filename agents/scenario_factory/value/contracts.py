# © Artur Czarnecki. All rights reserved.

"""Inputs of the value model and the commercial handoff report (SFS-W4-04).

The value report itself is CON-10 (``ScenarioValueReport``). These records are the request
payloads of the two operations and the derived briefing; none of them is a second CON-10.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import AfterValidator

from ..contracts import ArrayOf, SfxContractModel, SfxRecord
from ..contracts.base import (
    ArtifactVersionRef,
    BasisPoints,
    CurrencyCode,
    Identifier,
    NonEmptyArrayOf,
    NonNegativeInt,
    PackageIdentity,
    Timestamp,
    bounded,
    matching,
)

InputSource = Literal["MEASURED", "OPERATOR_PROVIDED", "ESTIMATED"]

PRODUCTION_STATEMENT = (
    "Production is not part of this delivery. It is separate work that needs its own order, its own "
    "production qualification and its own security, data and operational approvals. Nothing described "
    "here runs in production, and no production date, capability or result is promised."
)


def _not_an_endpoint(value: str) -> str:
    if "://" in value:
        raise ValueError("a source reference is not an address")
    return value


#: Where a declared number comes from: a document or record id, never free text or an address.
SourceReference = Annotated[
    str,
    bounded(256),
    matching(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$"),
    AfterValidator(_not_an_endpoint),
]


class DeclaredNumber(SfxContractModel):
    value: NonNegativeInt
    source: InputSource
    reference: SourceReference


class DeclaredShare(SfxContractModel):
    value: BasisPoints
    source: InputSource
    reference: SourceReference


class DeclaredMoney(SfxContractModel):
    """Money in integer minor units of ``currency``."""

    value: NonNegativeInt
    currency: CurrencyCode
    source: InputSource
    reference: SourceReference


class RunInput(SfxContractModel):
    """One recorded run report and the identifiers of its recorded business verdict."""

    run_report_ref: ArtifactVersionRef
    mission_id: Identifier
    candidate_id: Identifier


class ValueRequest(SfxRecord):
    """A missing input stays ``None``: the model never supplies one."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_value_request.v1"

    schema_version: Literal["sfx.scenario_value_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    # What the caller states; the report carries the time of the server.
    requested_at: Timestamp
    runs: NonEmptyArrayOf[RunInput]
    manual_minutes_per_case: DeclaredNumber | None = None
    cases_per_month: DeclaredNumber | None = None
    cost_per_hour: DeclaredMoney | None = None
    automated_share_bp: DeclaredShare | None = None
    #: Only when the run reports record no cost, or to state a different expected cost.
    run_cost_per_case: DeclaredMoney | None = None
    one_off_cost: DeclaredMoney | None = None


class PilotTerms(SfxContractModel):
    """What a proposed commercial pilot would do; checked against the pilot limits."""

    environment: Literal["LAB", "PRODUCTION"]
    authority_level: Literal["L0", "L1", "L2", "L3"]
    data_origins: NonEmptyArrayOf[Literal["REFERENCE", "SYNTHETIC", "SANITIZED", "CLIENT", "SEALED"]]
    writes_to_client_systems: bool
    uses_production_credentials: bool
    human_submit: bool
    self_service: bool
    states_a_price: bool


class HandoffRequest(SfxRecord):
    """The runs to show, the recorded value report (if any) and the proposed pilot terms."""

    SCHEMA_ID: ClassVar[str] = "sfx.commercial_handoff_request.v1"

    schema_version: Literal["sfx.commercial_handoff_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    runs: NonEmptyArrayOf[RunInput]
    value_report_ref: ArtifactVersionRef | None = None
    pilot_terms: PilotTerms


class SourcedNumber(SfxContractModel):
    """One number with what it was computed from."""

    name: str
    value: str
    unit: str
    formula: str
    inputs: ArrayOf[str]
    sources: NonEmptyArrayOf[str]


class ShownRun(SfxContractModel):
    package: PackageIdentity
    run_id: Identifier
    technical_outcome: Literal["SUCCEEDED", "FAILED", "PARTIAL", "ABORTED"]
    business_verdict: str
    numbers: ArrayOf[SourcedNumber]


class CommercialHandoff(SfxRecord):
    """Delivery briefing. It states no price, credential, address or production commitment."""

    SCHEMA_ID: ClassVar[str] = "sfx.commercial_handoff.v1"

    schema_version: Literal["sfx.commercial_handoff.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    authority_level: Literal["L2"]
    environment_profile: Literal["LAB"]
    shown: NonEmptyArrayOf[ShownRun]
    value_report_ref: ArtifactVersionRef | None
    value_statement: str
    value_numbers: ArrayOf[SourcedNumber]
    open_conditions: NonEmptyArrayOf[str]
    production_statement: str
    is_production_commitment: Literal[False]
