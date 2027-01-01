# © Artur Czarnecki. All rights reserved.

"""Which imported fields are personal (SFP-S7-04).

The detector can only say "personal" or "unclassified"; only a person can say "not personal".
A field that is not classified as not personal is treated as personal. Detection is a help with
known misses, measured by :func:`measure_detection`; it is never the guarantee.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import StringConstraints

from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.contracts.base import (
    ArrayOf,
    Digest,
    Identifier,
    SfxContractModel,
    SfxRecord,
    sorted_set,
)

from .dataset import DataSet
from .errors import IntakeRefusalCode, IntakeRefused
from .patterns import holds_personal_pattern

FIELD_CLASSIFICATION_SCHEMA_ID = "sfx.field_classification.v1"

FieldClass = Literal["PERSONAL", "NOT_PERSONAL", "UNCLASSIFIED"]
ClassificationBasis = Literal["DETECTED_VALUE", "DETECTED_NAME", "DECLARED", "NONE"]
Name = Annotated[str, StringConstraints(max_length=500)]

_PERSONAL_WORDS = frozenset(
    {
        "address",
        "birth",
        "birthdate",
        "email",
        "firstname",
        "fullname",
        "iban",
        "lastname",
        "mail",
        "mobile",
        "name",
        "passport",
        "pesel",
        "phone",
        "surname",
        "telephone",
    }
)
_WORDS = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")


class FieldClassification(SfxContractModel):
    table: Name
    column: Name
    field_class: FieldClass
    basis: ClassificationBasis


class FieldClassificationRecord(SfxRecord):
    """The classification of one imported data set, bound to it by its digest."""

    SCHEMA_ID = FIELD_CLASSIFICATION_SCHEMA_ID

    schema_version: Literal["sfx.field_classification.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    mission_id: Identifier
    dataset_digest: Digest
    fields: Annotated[ArrayOf[FieldClassification], sorted_set("table", "column")]

    def is_personal(self, table: str, column: str) -> bool:
        """A field this record does not name is personal."""
        return not any(
            item.table == table and item.column == column and item.field_class == "NOT_PERSONAL" for item in self.fields
        )


@dataclass(frozen=True, slots=True)
class FieldDeclaration:
    """A person's statement about one field."""

    table: str
    column: str
    field_class: Literal["PERSONAL", "NOT_PERSONAL"]
    declared_by: PrincipalRef


def detect_field(column: str, values: Sequence[str]) -> ClassificationBasis:
    """``DETECTED_VALUE`` or ``DETECTED_NAME`` for a personal field, ``NONE`` when nothing was found."""
    if any(holds_personal_pattern(value) for value in values):
        return "DETECTED_VALUE"
    if any(word.lower() in _PERSONAL_WORDS for word in _WORDS.findall(column)):
        return "DETECTED_NAME"
    return "NONE"


def classify(data: DataSet, declared: Sequence[FieldDeclaration] = ()) -> FieldClassificationRecord:
    """Classify every column; a detected personal field stays personal whatever is declared."""
    stated: dict[tuple[str, str], FieldDeclaration] = {(item.table, item.column): item for item in declared}
    known = {(table.name, column.name) for table in data.tables for column in table.columns}
    if len(stated) != len(declared) or not set(stated) <= known:
        raise IntakeRefused(
            IntakeRefusalCode.CLASSIFICATION,
            "a field declaration names an unknown field or one field twice; declare each imported column once",
        )
    if any(item.declared_by.actor_kind != "HUMAN" for item in declared):
        raise IntakeRefused(
            IntakeRefusalCode.CLASSIFICATION, "only a person declares whether a field is personal; ask one"
        )

    fields: list[FieldClassification] = []
    for table in data.tables:
        for index, column in enumerate(table.columns):
            basis = detect_field(column.name, [record.values[index].text for record in table.records])
            field_class: FieldClass = "PERSONAL" if basis != "NONE" else "UNCLASSIFIED"
            statement = stated.get((table.name, column.name))
            if statement is not None and (basis == "NONE" or statement.field_class == "PERSONAL"):
                field_class, basis = statement.field_class, "DECLARED"
            fields.append(
                FieldClassification(table=table.name, column=column.name, field_class=field_class, basis=basis)
            )
    return FieldClassificationRecord.sealed(
        tenant_id=data.tenant_id,
        workspace_id=data.workspace_id,
        mission_id=data.mission_id,
        dataset_digest=data.digest,
        fields=tuple(fields),
    )


@dataclass(frozen=True, slots=True)
class LabelledField:
    column: str
    values: tuple[str, ...]
    personal: bool


@dataclass(frozen=True, slots=True)
class DetectionQuality:
    """Counts on one labelled set; it says nothing about data unlike that set."""

    fields: int
    personal: int
    detected: int
    missed: tuple[str, ...]
    false_alarms: tuple[str, ...]


def measure_detection(labelled: Sequence[LabelledField]) -> DetectionQuality:
    if not any(item.personal for item in labelled):
        raise IntakeRefused(
            IntakeRefusalCode.CLASSIFICATION,
            "the labelled set has no personal field, so detection is not measured; add labelled personal fields",
        )
    found = [(item, detect_field(item.column, item.values) != "NONE") for item in labelled]
    return DetectionQuality(
        fields=len(labelled),
        personal=sum(item.personal for item in labelled),
        detected=sum(item.personal and hit for item, hit in found),
        missed=tuple(item.column for item, hit in found if item.personal and not hit),
        false_alarms=tuple(item.column for item, hit in found if hit and not item.personal),
    )
