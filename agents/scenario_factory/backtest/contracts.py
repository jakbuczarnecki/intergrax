# © Artur Czarnecki. All rights reserved.

"""The history a back-test replays and the record it leaves.

A history record states when something happened (``occurred_at``) and when it became known
(``known_at``). The record of a run states no proof level: a replay of data supports none.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import JsonValue

from ..contracts import ArtifactVersionRef, SfxArtifactRecord, SfxContractModel
from ..contracts.base import ArrayOf, Digest, GitSha, Identifier, NonNegativeInt, bounded

MAX_RECORDS = 10_000
MAX_MOMENTS = 100

#: Read as text on purpose: an unusable time excludes the record and is counted, it is not a parse error.
TimeText = Annotated[str, bounded(64, min_length=0)]


class HistoryRecord(SfxContractModel):
    """One statement about the past; a correction is another record with the same ``record_id``."""

    record_id: Identifier
    occurred_at: TimeText | None = None
    known_at: TimeText | None = None
    content: dict[str, JsonValue]


class HistoryDataset(SfxContractModel):
    dataset_id: Identifier
    data_origin: Literal["SYNTHETIC", "CUSTOMER"]
    records: ArrayOf[HistoryRecord]


class BackTestStep(SfxContractModel):
    """One replayed moment. Counts describe what the scenario was not shown."""

    moment: Annotated[str, bounded(64)]
    view_digest: Digest
    visible_count: NonNegativeInt
    withheld_later_count: NonNegativeInt
    excluded_untimed_count: NonNegativeInt
    #: The platform task state, or ``TIMEOUT``; only ``completed`` has an output.
    state: Identifier
    output_digest: Digest | None = None


Reproducibility = Literal["NOT_MEASURED", "REPRODUCED", "NOT_REPRODUCIBLE"]


class BackTestRecord(SfxArtifactRecord):
    """One run. Runs of the same revision, data, package and moments are versions of one artifact."""

    SCHEMA_ID: ClassVar[str] = "sfx.back_test_run_record.v1"

    schema_version: Literal["sfx.back_test_run_record.v1"]

    run_id: Identifier
    blueprint_ref: ArtifactVersionRef
    package_tree_digest: Digest
    sandbox_profile_digest: Digest
    result_label: Identifier | None = None
    measurement_sha: GitSha
    dataset_id: Identifier
    data_digest: Digest
    data_origin: Literal["SYNTHETIC"]
    replay_key: Digest
    steps: ArrayOf[BackTestStep]
    reproducibility: Reproducibility
    #: The latest earlier run of the same replay; ``None`` on the first.
    compared_with: ArtifactVersionRef | None = None
    #: Moments whose view, state or output differs from any earlier run.
    differing_moments: ArrayOf[str] = ()
