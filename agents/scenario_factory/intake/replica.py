# © Artur Czarnecki. All rights reserved.

"""SFP-S7-07: a structure-preserving synthetic replica of a data set, with its generation record.

Too small or too rare a source is refused; there is no weaker replica. The same source, declarations
and seed give the same replica.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from agents.scenario_factory.canonical import canonical_digest

from .classification import FieldClassificationRecord
from .dataset import DataSet
from .errors import ExportRefused, IntakeRefusalCode
from .replica_check import check_replica
from .replica_contracts import (
    COMBINATION_SIZE,
    MIN_ROWS,
    RARE_BELOW,
    TOLERANCE_BP,
    ReplicaClass,
    ReplicaColumn,
    ReplicaTable,
    SyntheticReplicaRecord,
    Treatment,
)
from .replica_generate import generate_tables, totals_of
from .replica_profile import EMPTY, OTHER, Profile, TableProfile, profile_source

LIMITATIONS = (
    "Table names, column names, column types and units are the source schema and are kept.",
    "Relations between columns and keys between tables are not reproduced.",
    "Values of personal and unclassified columns, and of constant numbers or dates, are placeholders.",
    "Booleans and empty cells can equal the source.",
    "Dates are moved by date_shift_years, so that no source date can occur.",
)


@dataclass(frozen=True, slots=True)
class Replica:
    data: DataSet
    record: SyntheticReplicaRecord


def make_replica(source: DataSet, classification: FieldClassificationRecord, *, seed: int) -> Replica:
    _require_source(source, classification)
    profile = profile_source(source, classification)
    made = generate_tables(profile, source.digest, seed)
    if isinstance(made, str):
        raise ExportRefused(
            IntakeRefusalCode.REPLICA_SOURCE_TOO_RARE,
            what="no rows without a rare combination could be built",
            place=f"table {made!r}",
            action="provide more rows of the same kind or export fewer columns",
        )
    data = DataSet.sealed(
        tenant_id=source.tenant_id,
        workspace_id=source.workspace_id,
        mission_id=source.mission_id,
        tables=made.tables,
        totals=totals_of(made.tables),
    )
    violations = check_replica(source, classification, data)
    if violations:
        raise ExportRefused(
            IntakeRefusalCode.REPLICA_DISCLOSURE,
            what=f"the disclosure check refused the replica ({len(violations)} findings)",
            place=violations[0],
            action="provide more rows of the same kind or export fewer columns",
        )
    return Replica(data, _record(source, data, profile, made.counts, seed))


def _require_source(source: DataSet, classification: FieldClassificationRecord) -> None:
    sealed = DataSet.sealed(
        tenant_id=source.tenant_id,
        workspace_id=source.workspace_id,
        mission_id=source.mission_id,
        tables=source.tables,
        totals=source.totals,
    )
    bound = (classification.tenant_id, classification.workspace_id, classification.mission_id)
    if (
        not source.tables
        or sealed.digest != source.digest
        or classification.dataset_digest != source.digest
        or bound != (source.tenant_id, source.workspace_id, source.mission_id)
    ):
        raise ExportRefused(
            IntakeRefusalCode.REPLICA_SOURCE_INVALID,
            what="the data set is empty, changed, or the classification belongs to other data",
            place="data set",
            action="import the source again and use the classification of that import",
        )


def _record(
    source: DataSet, data: DataSet, profile: Profile, counts: tuple[tuple[Counter[int], ...], ...], seed: int
) -> SyntheticReplicaRecord:
    schema = [
        {"table": table.name, "columns": [[item.name, item.column_type, list(item.units)] for item in table.columns]}
        for table in source.tables
    ]
    return SyntheticReplicaRecord.sealed(
        data_label="SYNTHETIC",
        tenant_id=source.tenant_id,
        workspace_id=source.workspace_id,
        mission_id=source.mission_id,
        source_dataset_digest=source.digest,
        schema_digest=canonical_digest(schema),
        replica_dataset_digest=data.digest,
        seed=seed,
        min_rows=MIN_ROWS,
        rare_below=RARE_BELOW,
        combination_size=COMBINATION_SIZE,
        tolerance_bp=TOLERANCE_BP,
        date_shift_years=profile.date_shift_years,
        disclosure_check="PASSED",
        tables=tuple(
            _table_record(table.name, table, made) for table, made in zip(profile.tables, counts, strict=True)
        ),
        limitations=LIMITATIONS,
    )


def _table_record(name: str, profile: TableProfile, counts: tuple[Counter[int], ...]) -> ReplicaTable:
    columns = tuple(
        ReplicaColumn(
            name=item.column.name,
            column_type=item.column.column_type,
            treatment=item.treatment,
            classes=tuple(
                ReplicaClass(
                    label=_class_label(item.treatment, symbol),
                    source_share_bp=count * 10_000 // profile.rows,
                    replica_share_bp=made[symbol] * 10_000 // profile.rows,
                )
                for symbol, count in sorted(item.declared.items())
            ),
        )
        for item, made in zip(profile.columns, counts, strict=True)
    )
    return ReplicaTable(name=name, rows=profile.rows, columns=columns)


def _class_label(treatment: Treatment, symbol: int) -> str:
    if symbol == EMPTY:
        return "empty"
    if treatment == "CATEGORY":
        return "other" if symbol == OTHER else f"class-{symbol}"
    return "filled" if treatment == "TOKEN" else f"band-{symbol}"
