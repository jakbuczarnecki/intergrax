# © Artur Czarnecki. All rights reserved.

"""The Reconciliation family (SFP-S12-02): two scenarios on one domain model and one rule pack.

A definition pins the model and the pack by version and content digest; a member runs only while the
content it would run is the pinned one. The shared part is counted, not declared. Which scenario of
the family is the first production reference is an open Operator decision (OD-P-09): the definition
names none.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final

from agents.scenario_factory.catalog.family_assets import AssetSubmission
from agents.scenario_factory.catalog.family_records import AssetProvenance
from agents.scenario_factory.contracts import NonEmptyArrayOf, PrincipalRef, SfxContractModel, Slug
from agents.scenario_factory.contracts.base import Digest, SemVer, bounded

from .case import CaseKind, load_case
from .errors import refused
from .model import DOMAIN_MODEL_VERSION, domain_model_digest, fields_of
from .outcome import Outcome
from .pack import (
    RULE_MODULES,
    RULE_PACK_ID,
    RULE_PACK_VERSION,
    evaluate,
    module_text,
    rule_pack_digest,
)
from .shared_part import METHOD, reached

FAMILY_ID: Final = "reconciliation"
FAMILY_VERSION: Final = "1.0.1"


class FamilyMember(SfxContractModel):
    member_id: Slug
    #: The scenario of the member; REF-1 for the first one.
    scenario_ref: Annotated[str, bounded(100)]
    case_kind: CaseKind


MEMBERS: Final = (
    FamilyMember(member_id="ref_1", scenario_ref="REF-1", case_kind="INVOICE_TO_ORDER"),
    FamilyMember(member_id="time_and_contract", scenario_ref="time-against-contract", case_kind="TIME_TO_CONTRACT"),
)
_ENTRIES: Final[Mapping[CaseKind, tuple[str, str]]] = MappingProxyType(
    {
        "INVOICE_TO_ORDER": ("invoice_to_order.py", "evaluate_invoices"),
        "TIME_TO_CONTRACT": ("time_to_contract.py", "evaluate_time"),
    }
)


class SharedPart(SfxContractModel):
    method: Annotated[str, bounded(500)]
    shared_fields: tuple[str, ...]
    all_fields: int
    shared_code_lines: int
    all_code_lines: int

    @property
    def field_share(self) -> Decimal:
        return (Decimal(len(self.shared_fields)) / Decimal(self.all_fields)).quantize(Decimal("0.0001"))

    @property
    def code_share(self) -> Decimal:
        return (Decimal(self.shared_code_lines) / Decimal(self.all_code_lines)).quantize(Decimal("0.0001"))


class FamilyDefinition(SfxContractModel):
    family_id: Slug
    family_version: SemVer
    domain_model_version: SemVer
    domain_model_digest: Digest
    rule_pack_id: Slug
    rule_pack_version: SemVer
    rule_pack_digest: Digest
    members: NonEmptyArrayOf[FamilyMember]
    shared: SharedPart


def measure_shared_part() -> SharedPart:
    code = [reached((("case.py", "load_case"), _ENTRIES[member.case_kind])) for member in MEMBERS]
    fields = [fields_of(member.case_kind) for member in MEMBERS]
    lines = {**code[0], **code[1]}
    both = code[0].keys() & code[1].keys()
    return SharedPart(
        method=METHOD,
        shared_fields=tuple(sorted(fields[0] & fields[1])),
        all_fields=len(fields[0] | fields[1]),
        shared_code_lines=sum(lines[item] for item in both),
        all_code_lines=sum(lines.values()),
    )


def reconciliation_family() -> FamilyDefinition:
    """The definition of the content that is installed now."""
    return FamilyDefinition(
        family_id=FAMILY_ID,
        family_version=FAMILY_VERSION,
        domain_model_version=DOMAIN_MODEL_VERSION,
        domain_model_digest=domain_model_digest(),
        rule_pack_id=RULE_PACK_ID,
        rule_pack_version=RULE_PACK_VERSION,
        rule_pack_digest=rule_pack_digest(),
        members=MEMBERS,
        shared=measure_shared_part(),
    )


@dataclass(frozen=True, slots=True)
class MemberRun:
    member_id: str
    domain_model_version: str
    domain_model_digest: str
    rule_pack_version: str
    rule_pack_digest: str
    outcome: Outcome


def run_member(definition: FamilyDefinition, member_id: str, case_directory: Path) -> MemberRun:
    """Run one member on one case, on the versions the definition pins and no others."""
    member = next((item for item in definition.members if item.member_id == member_id), None)
    if member is None:
        raise refused("no_member", f"the family has no member {member_id!r}; name one of its members")
    pinned = (
        (definition.rule_pack_id, definition.rule_pack_version, definition.rule_pack_digest),
        (definition.domain_model_version, definition.domain_model_digest),
    )
    installed = (
        (RULE_PACK_ID, RULE_PACK_VERSION, rule_pack_digest()),
        (DOMAIN_MODEL_VERSION, domain_model_digest()),
    )
    if pinned != installed:
        raise refused("pin_changed", "the installed model or rule pack is not the pinned one; define the family anew")
    case = load_case(case_directory)
    if case.kind != member.case_kind:
        raise refused("wrong_case", f"{member_id} runs cases of kind {member.case_kind}, not {case.kind}")
    return MemberRun(
        member_id,
        definition.domain_model_version,
        definition.domain_model_digest,
        definition.rule_pack_version,
        definition.rule_pack_digest,
        evaluate(case),
    )


def rule_pack_asset(*, provenance: AssetProvenance, attested_by: PrincipalRef) -> AssetSubmission:
    """The rule pack as a family asset for the catalog (SFP-S12-01); the person attesting is the caller's."""
    content = {"rule_pack_id": RULE_PACK_ID, "modules": {name: module_text(name) for name in RULE_MODULES}}
    return AssetSubmission(
        family_id=FAMILY_ID,
        asset_id=RULE_PACK_ID,
        asset_kind="RULE_PACK",
        title="Reconciliation rule pack",
        summary=f"Version {RULE_PACK_VERSION}: invoice to order, and time entry to contract to invoice line",
        content=json.dumps(content, sort_keys=True, ensure_ascii=False).encode("utf-8"),
        content_ref=f"scenario_factory/reconciliation@{RULE_PACK_VERSION}",
        provenance=provenance,
        attested_by=attested_by,
    )
