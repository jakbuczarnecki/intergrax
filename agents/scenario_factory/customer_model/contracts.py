# © Artur Czarnecki. All rights reserved.

"""``CustomerDomainModel`` (CON-P-23): the terms and keys the scenarios of one customer share.

A term exists only while a scenario needs it. A term with more than one definition and no
decision of a person is an open conflict: neither definition is used.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..canonical import canonical_digest
from ..contracts import PrincipalRef
from ..contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    SfxArtifactRecord,
    SfxContractModel,
    Slug,
    bounded,
    sorted_set,
)
from ..specification.domain_model import FieldType

Unit = Annotated[str, bounded(12)]


class TermDefinition(SfxContractModel):
    """What a scenario means by a term: the words, the type and the unit of its values."""

    meaning: Annotated[str, bounded(500)]
    field_type: FieldType
    units: Annotated[ArrayOf[Unit], sorted_set()]

    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class TermNeed(SfxContractModel):
    """One scenario that needs a term, the approved mapping that shows it and what it means by it."""

    scenario_id: Identifier
    mapping_ref: ArtifactVersionRef
    definition_digest: Digest


class TermDecision(SfxContractModel):
    """A person's choice between the definitions of one term, backed by a decision binding."""

    definition_digest: Digest
    reason: Annotated[str, bounded(2000)]
    decided_by: PrincipalRef
    binding_id: Identifier
    #: The model version the person reviewed.
    model_ref: ArtifactVersionRef


class CustomerTerm(SfxContractModel):
    #: ``entity.field``.
    term_id: Identifier
    entity_id: Slug
    field_id: Slug
    definitions: NonEmptyArrayOf[TermDefinition]
    needs: Annotated[NonEmptyArrayOf[TermNeed], sorted_set("scenario_id")]
    decision: TermDecision | None

    @model_validator(mode="after")
    def _every_definition_is_needed(self) -> Self:
        digests = [item.digest() for item in self.definitions]
        if len(set(digests)) != len(digests) or set(digests) != {need.definition_digest for need in self.needs}:
            raise ValueError("each definition of a term is listed once and is the one of a scenario that needs it")
        if self.decision is not None and (len(digests) < 2 or self.decision.definition_digest not in digests):
            raise ValueError("a decision chooses one of two or more definitions")
        return self

    @property
    def open_conflict(self) -> bool:
        return len(self.definitions) > 1 and self.decision is None

    @property
    def is_key(self) -> bool:
        return any(item.field_type == "IDENTIFIER" for item in self.definitions)


class CustomerDomainModel(SfxArtifactRecord):
    """One per customer; an older version stays a readable artifact version."""

    SCHEMA_ID: ClassVar[str] = "sfx.customer_domain_model.v1"

    schema_version: Literal["sfx.customer_domain_model.v1"]
    terms: Annotated[ArrayOf[CustomerTerm], sorted_set("term_id")]
    #: Authors of the mappings and of the versions; none of them decides a conflict.
    contributors: Annotated[ArrayOf[Identifier], sorted_set()]
