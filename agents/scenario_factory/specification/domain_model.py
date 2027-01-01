# © Artur Czarnecki. All rights reserved.

"""CON-P-02 ``FamilyDomainModel`` (SFP-S7-05): what the fields of one scenario family mean."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from agents.scenario_factory.contracts import NonEmptyArrayOf, SfxContractModel
from agents.scenario_factory.contracts.base import ArrayOf, SfxArtifactRecord, Slug, bounded

FieldType = Literal["TEXT", "IDENTIFIER", "DECIMAL", "QUANTITY", "MONEY", "DATE", "BOOLEAN"]
Meaning = Annotated[str, bounded(500)]
Alias = Annotated[str, bounded(100)]

DOMAIN_MODEL_KIND = "domain-model"


class DomainField(SfxContractModel):
    field_id: Slug
    meaning: Meaning
    field_type: FieldType
    required: bool
    #: Column names by which source systems call this field.
    aliases: ArrayOf[Alias] = ()


class DomainEntity(SfxContractModel):
    entity_id: Slug
    meaning: Meaning
    fields: NonEmptyArrayOf[DomainField]

    @model_validator(mode="after")
    def _unique_fields(self) -> Self:
        if len({item.field_id for item in self.fields}) != len(self.fields):
            raise ValueError("field_id values of an entity must be unique")
        return self


class FamilyDomainModel(SfxArtifactRecord):
    """Versioned model of one family; an older version stays a readable artifact version."""

    SCHEMA_ID: ClassVar[str] = "sfx.family_domain_model.v1"

    schema_version: Literal["sfx.family_domain_model.v1"]
    family_id: Slug
    entities: NonEmptyArrayOf[DomainEntity]

    @model_validator(mode="after")
    def _unique_entities(self) -> Self:
        if len({item.entity_id for item in self.entities}) != len(self.entities):
            raise ValueError("entity_id values must be unique")
        return self
