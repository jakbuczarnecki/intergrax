# © Artur Czarnecki. All rights reserved.

"""``DiagnosticFinding`` (CON-P-05, SFP-S8-02): a stated loss and what the customer can check it with.

A record reference names the source the diagnostic run received, the key of the record in it and
the digest of the record's content. A fact states an amount and how it follows from the records; a
hypothesis has no calculation and therefore cannot carry an amount. The factory recomputes every
amount (:mod:`.finding_check`); nothing here is taken on the word of the scenario.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Final, Literal, Self

from pydantic import model_validator

from agents.scenario_factory.contracts.base import (
    ArrayOf,
    CurrencyCode,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    SfxArtifactRecord,
    SfxContractModel,
    bounded,
    matching,
    sorted_set,
)
from agents.scenario_factory.intake.environment import EnvironmentClass

DIAGNOSTIC_FINDING_SCHEMA_ID: Final = "sfx.diagnostic_finding.v1"
MAX_FACTORS: Final = 3

SourceFormat = Literal["CSV", "XLSX", "INVOICE_XML"]
Standing = Literal["FACT", "HYPOTHESIS"]
Confidence = Literal["LOW", "MEDIUM", "HIGH"]
Sign = Literal["PLUS", "MINUS"]
Name = Annotated[str, bounded(200)]
RecordKey = Annotated[str, bounded(200)]
#: An exact decimal written as text; a float never enters a record.
AmountText = Annotated[str, matching(r"^(0|[1-9][0-9]{0,29})(\.[0-9]{1,20})?$")]


class SourceLayout(SfxContractModel):
    """How the records of one source are found and recognised."""

    source: Identifier
    format: SourceFormat
    key_column: Name
    #: Further columns of a key made of several (for example a line number); the values are joined with ":".
    extra_key_columns: ArrayOf[Name] = ()
    #: The business identity of a record, the same in every system (for example the invoice number).
    identity_columns: NonEmptyArrayOf[Name]
    #: Column stating the currency of each row; ``None`` when a column header states the unit.
    currency_column: Name | None
    decimal_separator: Literal[".", ","] = "."
    delimiter: Annotated[str, bounded(1)] | None = None


class RecordRef(SfxContractModel):
    source: Identifier
    record_key: RecordKey
    content_digest: Digest


class FactorRef(SfxContractModel):
    """One column of another referenced record, multiplied into a term."""

    source: Identifier
    record_key: RecordKey
    column: Name


class LossTerm(SfxContractModel):
    """``sign`` times the factor columns of one referenced record, times columns of other records."""

    source: Identifier
    record_key: RecordKey
    sign: Sign
    factors: Annotated[NonEmptyArrayOf[Name], sorted_set()]
    times: ArrayOf[FactorRef] = ()
    #: The record takes part in the calculation and is not itself part of the loss.
    context: bool = False

    @model_validator(mode="after")
    def _bounded_product(self) -> Self:
        if len(self.factors) + len(self.times) > MAX_FACTORS:
            raise ValueError(f"a term multiplies at most {MAX_FACTORS} columns")
        return self


class LossLine(SfxContractModel):
    """One loss that is counted as a whole; the records added (``PLUS``) say which loss it is."""

    line_id: Identifier
    terms: NonEmptyArrayOf[LossTerm]
    #: The added terms count at most this much (for example a monthly cap of hours times the rate).
    ceiling: LossTerm | None = None

    @model_validator(mode="after")
    def _something_is_lost(self) -> Self:
        if not any(term.sign == "PLUS" and not term.context for term in self.terms):
            raise ValueError("a loss line adds at least one record; a line of subtractions states no loss")
        return self


class Loss(SfxContractModel):
    amount: AmountText
    currency: CurrencyCode
    #: The declared calculation: the amount is the sum of the lines.
    lines: Annotated[NonEmptyArrayOf[LossLine], sorted_set("line_id")]


class DiagnosticFinding(SfxArtifactRecord):
    """SFX-CON-P-05. One finding of one diagnostic run."""

    SCHEMA_ID: ClassVar[str] = DIAGNOSTIC_FINDING_SCHEMA_ID

    schema_version: Literal["sfx.diagnostic_finding.v1"]
    finding_id: Identifier
    run_id: Identifier
    run_digest: Digest
    environment_class: EnvironmentClass
    standing: Standing
    #: Masked before it is stored.
    statement: Annotated[str, bounded(2000)]
    confidence: Confidence
    #: Who at the customer owns the process the loss arises in.
    owner: Identifier
    layouts: Annotated[ArrayOf[SourceLayout], sorted_set("source")]
    record_refs: Annotated[ArrayOf[RecordRef], sorted_set("source", "record_key")]
    loss: Loss | None

    @model_validator(mode="after")
    def _only_a_fact_has_an_amount(self) -> Self:
        if self.standing == "HYPOTHESIS" and self.loss is not None:
            raise ValueError("a hypothesis carries no amount; remove the loss or state the records and a FACT")
        if self.standing == "FACT" and self.loss is None:
            raise ValueError("a fact states its amount and calculation; without evidence state a HYPOTHESIS")
        refs = {(ref.source, ref.record_key) for ref in self.record_refs}
        described = {layout.source for layout in self.layouts}
        if missing := sorted({source for source, _ in refs} - described):
            raise ValueError(f"source {missing[0]} is referenced without a layout")
        if self.loss is not None:
            for line in self.loss.lines:
                for term in (*line.terms, *((line.ceiling,) if line.ceiling else ())):
                    used = {(term.source, term.record_key), *((f.source, f.record_key) for f in term.times)}
                    if used - refs:
                        raise ValueError(f"line {line.line_id} counts a record that is not among the record references")
        return self
