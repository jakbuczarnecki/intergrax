# © Artur Czarnecki. All rights reserved.

"""SFP-S7-07: the generation record of a synthetic replica and the limits it states.

The record names the source by digests only. It carries shares per synthetic class label, never a
value of the source and never a band edge.
"""

from __future__ import annotations

from typing import Annotated, Final, Literal

from agents.scenario_factory.contracts import BasisPoints, Identifier, SfxContractModel
from agents.scenario_factory.contracts.base import ArrayOf, Digest, NonNegativeInt, PositiveInt, SfxRecord, bounded

from .dataset import ColumnType

REPLICA_SCHEMA_ID: Final = "sfx.synthetic_replica_record.v1"

#: A table with fewer rows is refused.
MIN_ROWS: Final = 30
#: A value, class or combination found in fewer source rows than this is rare.
RARE_BELOW: Final = 5
#: Columns taken together when rare combinations are excluded.
COMBINATION_SIZE: Final = 3
#: Largest difference between a class share in the replica and in the source.
TOLERANCE_BP: Final = 500
MAX_ROWS: Final = 10_000
MAX_KEPT_COLUMNS: Final = 12
MAX_BANDS: Final = 4

#: ``CATEGORY`` frequent values under synthetic labels; ``TOKEN`` free text, only the share of empty
#: cells is kept; ``NUMBER`` and ``DATE`` value bands; ``PLACEHOLDER`` nothing of the source is kept.
Treatment = Literal["CATEGORY", "TOKEN", "NUMBER", "DATE", "PLACEHOLDER", "EMPTY"]

_Text = Annotated[str, bounded(500)]


class ReplicaClass(SfxContractModel):
    """One class of a column that is not rare; ``label`` is synthetic."""

    label: _Text
    source_share_bp: BasisPoints
    replica_share_bp: BasisPoints


class ReplicaColumn(SfxContractModel):
    name: _Text
    column_type: ColumnType
    treatment: Treatment
    classes: ArrayOf[ReplicaClass]


class ReplicaTable(SfxContractModel):
    name: _Text
    rows: PositiveInt
    columns: ArrayOf[ReplicaColumn]


class SyntheticReplicaRecord(SfxRecord):
    """States that the named data set is synthetic, from what it was made and what was checked."""

    SCHEMA_ID = REPLICA_SCHEMA_ID

    schema_version: Literal["sfx.synthetic_replica_record.v1"]
    data_label: Literal["SYNTHETIC"]
    tenant_id: Identifier
    workspace_id: Identifier
    mission_id: Identifier
    source_dataset_digest: Digest
    schema_digest: Digest
    replica_dataset_digest: Digest
    seed: NonNegativeInt
    min_rows: PositiveInt
    rare_below: PositiveInt
    combination_size: PositiveInt
    tolerance_bp: BasisPoints
    date_shift_years: NonNegativeInt
    disclosure_check: Literal["PASSED"]
    tables: ArrayOf[ReplicaTable]
    limitations: ArrayOf[_Text]
