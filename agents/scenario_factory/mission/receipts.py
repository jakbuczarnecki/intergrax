# © Artur Czarnecki. All rights reserved.

"""Receipt of the one sandbox run of a candidate, an SFX artifact version.

The runner keeps no record of its result, so the driver records it at once: a repeated step
then evaluates the recorded run instead of running again.
"""

from __future__ import annotations

from typing import ClassVar, Final, Literal

from ..canonical import canonical_digest
from ..contracts import Identifier, SfxArtifactRecord
from ..contracts.base import NonNegativeInt
from ..execution.models import SandboxRunResult
from ..persistence import sfx_artifact_id

RUN_KIND: Final = "mission-run"


class MissionRunReceipt(SfxArtifactRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.mission_run_receipt.v1"

    schema_version: Literal["sfx.mission_run_receipt.v1"]
    mission_id: Identifier
    candidate_id: Identifier
    use_id: Identifier
    result: SandboxRunResult
    runtime_ms_p50: NonNegativeInt | None
    cost_minor: NonNegativeInt | None


def run_receipt_id(scenario_id: str, mission_id: str, candidate_id: str) -> str:
    key = canonical_digest([mission_id, candidate_id]).removeprefix("sha256:")
    return sfx_artifact_id(scenario_id, RUN_KIND, key)
