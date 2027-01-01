# © Artur Czarnecki. All rights reserved.

"""CON-P-03 ``SemanticMapping`` (SFP-S7-05): source columns to domain fields, and its proposal.

A proposal is deterministic and decides nothing: a column is taken only when exactly one matches
a field by name or alias, and money only with a stated currency. A person approves the exact
version (``ScenarioApprovalRef``) before :mod:`.mapping_use` applies it.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from agents.scenario_factory.contracts import NonEmptyArrayOf, PrincipalRef, SfxContractModel
from agents.scenario_factory.contracts.base import ArrayOf, ArtifactVersionRef, SfxArtifactRecord, Slug, bounded
from agents.scenario_factory.intake.dataset import DataSet, DataTable
from agents.scenario_factory.persistence import sfx_artifact_id

from .domain_model import DomainField, FamilyDomainModel
from .mapping_errors import MappingRefusalCode, MappingRefused

SEMANTIC_MAPPING_KIND = "semantic-mapping"
_CURRENCY_COLUMNS = frozenset({"currency", "currencycode", "cur", "waluta", "kodwaluty"})

Name = Annotated[str, bounded(10_000)]
Unit = Annotated[str, bounded(12)]


class SourceColumn(SfxContractModel):
    name: Name
    column_type: Literal["TEXT", "DECIMAL", "DATE", "BOOLEAN", "FORMULA", "EMPTY"]
    units: ArrayOf[Unit]


class SourceTable(SfxContractModel):
    name: Name
    columns: NonEmptyArrayOf[SourceColumn]


class FieldMapping(SfxContractModel):
    entity_id: Slug
    field_id: Slug
    table: Name
    column: Name
    #: The unit or currency of every value, or ``None`` when a column states it or there is none.
    unit: Unit | None = None
    unit_column: Name | None = None
    #: The units ``unit_column`` may state; a value outside them is drift.
    accepted_units: ArrayOf[Unit] = ()

    @model_validator(mode="after")
    def _one_unit_source(self) -> Self:
        if self.unit is not None and self.unit_column is not None:
            raise ValueError("a unit is fixed or read from a column, not both")
        if (self.unit_column is None) != (not self.accepted_units):
            raise ValueError("accepted_units are given exactly with unit_column")
        return self


class SemanticMapping(SfxArtifactRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.semantic_mapping.v1"

    schema_version: Literal["sfx.semantic_mapping.v1"]
    domain_model_ref: ArtifactVersionRef
    source_tables: NonEmptyArrayOf[SourceTable]
    field_mappings: ArrayOf[FieldMapping]
    #: ``entity.field`` the proposal could not map; a required one stops the use.
    unmapped_fields: ArrayOf[Name]

    @model_validator(mode="after")
    def _references_are_consistent(self) -> Self:
        columns = {table.name: {column.name for column in table.columns} for table in self.source_tables}
        if len(columns) != len(self.source_tables):
            raise ValueError("table names must be unique")
        targets: set[tuple[str, str]] = set()
        entity_table: dict[str, str] = {}
        for item in self.field_mappings:
            known = columns.get(item.table, set())
            if item.column not in known or (item.unit_column is not None and item.unit_column not in known):
                raise ValueError("a mapping names a column the source schema does not have")
            if (item.entity_id, item.field_id) in targets:
                raise ValueError("a domain field is mapped once")
            targets.add((item.entity_id, item.field_id))
            if entity_table.setdefault(item.entity_id, item.table) != item.table:
                raise ValueError("the fields of one entity come from one table")
        return self


def observed_tables(data: DataSet) -> tuple[SourceTable, ...]:
    """The schema of the data set as it is: names, types and stated units."""
    return tuple(
        SourceTable(
            name=table.name,
            columns=tuple(
                SourceColumn(name=column.name, column_type=column.column_type, units=column.units)
                for column in table.columns
            ),
        )
        for table in data.tables
    )


def _plain(name: str) -> str:
    return "".join(char for char in name.casefold() if char.isalnum())


def _is_currency(code: str) -> bool:
    return len(code) == 3 and code.isascii() and code.isalpha() and code.isupper()


def _field_mapping(entity_id: str, field: DomainField, table: DataTable) -> FieldMapping | None:
    names = {_plain(field.field_id), *(_plain(alias) for alias in field.aliases)}
    matches = [column for column in table.columns if _plain(column.name) in names]
    if len(matches) != 1:
        return None
    column = matches[0]
    unit = column.units[0] if len(column.units) == 1 else None
    if field.field_type == "QUANTITY":
        return FieldMapping(
            entity_id=entity_id, field_id=field.field_id, table=table.name, column=column.name, unit=unit
        )
    if field.field_type != "MONEY":
        return FieldMapping(entity_id=entity_id, field_id=field.field_id, table=table.name, column=column.name)
    if unit is not None and _is_currency(unit):
        return FieldMapping(
            entity_id=entity_id, field_id=field.field_id, table=table.name, column=column.name, unit=unit
        )
    stated = [item for item in table.columns if _plain(item.name) in _CURRENCY_COLUMNS]
    if len(stated) != 1:
        return None
    index = table.column_index(stated[0].name)
    assert index is not None
    codes = sorted({record.values[index].text.strip() for record in table.records} - {""})
    if not codes or not all(_is_currency(code) for code in codes):
        return None
    return FieldMapping(
        entity_id=entity_id,
        field_id=field.field_id,
        table=table.name,
        column=column.name,
        unit_column=stated[0].name,
        accepted_units=tuple(codes),
    )


def propose_mapping(
    model: FamilyDomainModel,
    data: DataSet,
    *,
    version: int,
    created_at: str,
    created_by: PrincipalRef,
) -> SemanticMapping:
    """The factory's proposal for ``data``; an entity is mapped from the table that matches it best."""
    model.verify_digest()
    if (model.tenant_id, model.workspace_id) != (data.tenant_id, data.workspace_id):
        raise MappingRefused(
            MappingRefusalCode.MODEL_MISMATCH,
            "the domain model and the data set belong to different scopes; import the data in the model's workspace",
        )
    mappings: list[FieldMapping] = []
    unmapped: list[str] = []
    for entity in model.entities:
        candidates = [
            [found for field in entity.fields if (found := _field_mapping(entity.entity_id, field, table))]
            for table in data.tables
        ]
        best = max((len(found) for found in candidates), default=0)
        winners = [found for found in candidates if len(found) == best] if best else []
        chosen = winners[0] if len(winners) == 1 else []
        mappings += chosen
        done = {item.field_id for item in chosen}
        unmapped += [f"{entity.entity_id}.{field.field_id}" for field in entity.fields if field.field_id not in done]
    return SemanticMapping.sealed(
        tenant_id=model.tenant_id,
        workspace_id=model.workspace_id,
        work_item_id=model.work_item_id,
        scenario_id=model.scenario_id,
        artifact_id=sfx_artifact_id(model.scenario_id, SEMANTIC_MAPPING_KIND),
        version=version,
        created_at=created_at,
        created_by=created_by,
        domain_model_ref=model.artifact_ref(),
        source_tables=observed_tables(data),
        field_mappings=tuple(mappings),
        unmapped_fields=tuple(unmapped),
    )
