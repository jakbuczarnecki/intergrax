# © Artur Czarnecki. All rights reserved.

"""Identifiers, reads and writes of the hand-over records, in the caller's tenant and workspace only."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from intergrax.contracts.validation import compute_sha256_content_digest

from ..canonical import canonical_json_bytes
from ..contracts import BusinessScenarioSpecification, PrincipalRef
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from ..persistence.scope import RESULT_RECEIPT_KIND, SCENARIO_RESULT_KIND
from .contracts import ResultReceipt, ScenarioResult
from .errors import HandoverRefused


def key_digest(*parts: str) -> str:
    return compute_sha256_content_digest(canonical_json_bytes(list(parts))).removeprefix("sha256:")


def result_id(source: str, output_id: str, result_key: str) -> str:
    return sfx_artifact_id(source, SCENARIO_RESULT_KIND, key_digest(output_id, result_key))


def receipt_id(receiver: str, source: str, output_id: str, result_key: str) -> str:
    return sfx_artifact_id(receiver, RESULT_RECEIPT_KIND, key_digest(source, output_id, result_key))


def specification(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> BusinessScenarioSpecification:
    found = records.current(scope, sfx_artifact_id(scenario_id, "specification"), BusinessScenarioSpecification)
    if found is None:
        raise HandoverRefused("sfx.handover.no_specification", f"{scenario_id} has no specification; record it first")
    return found


def read_result(
    records: SfxArtifactStore, scope: SfxScope, source: str, output_id: str, result_key: str
) -> ScenarioResult | None:
    return records.current(scope, result_id(source, output_id, result_key), ScenarioResult)


def read_receipt(
    records: SfxArtifactStore, scope: SfxScope, receiver: str, source: str, output_id: str, result_key: str
) -> ResultReceipt | None:
    return records.current(scope, receipt_id(receiver, source, output_id, result_key), ResultReceipt)


def _all_of(records: SfxArtifactStore, scope: SfxScope, kind: str) -> list[str]:
    return [key for key in records.workspace_artifact_ids(scope) if key.split(":")[2:3] == [kind]]


def all_receipts(records: SfxArtifactStore, scope: SfxScope) -> list[ResultReceipt]:
    found = (records.current(scope, key, ResultReceipt) for key in _all_of(records, scope, RESULT_RECEIPT_KIND))
    return [receipt for receipt in found if receipt is not None]


def all_results(records: SfxArtifactStore, scope: SfxScope) -> list[ScenarioResult]:
    """Every version of every result: a result made from an old version still depends on it."""
    found: list[ScenarioResult] = []
    for key in _all_of(records, scope, SCENARIO_RESULT_KIND):
        for version in range(1, records.current_version_number(scope, key) + 1):
            record = records.get(scope, key, version, ScenarioResult)
            if record is not None:
                found.append(record)
    return found


def envelope(
    records: SfxArtifactStore,
    scope: SfxScope,
    *,
    work_item_id: str,
    scenario_id: str,
    artifact_id: str,
    by: PrincipalRef,
    at: datetime,
) -> dict[str, Any]:
    return {
        "tenant_id": scope.tenant_id,
        "workspace_id": scope.workspace_id,
        "work_item_id": work_item_id,
        "scenario_id": scenario_id,
        "artifact_id": artifact_id,
        "version": records.current_version_number(scope, artifact_id) + 1,
        "created_at": at.isoformat(),
        "created_by": by,
    }


def append(records: SfxArtifactStore, scope: SfxScope, record: ScenarioResult | ResultReceipt) -> None:
    """Compare-and-set on the version: of two writers at once one is refused and asks again."""
    try:
        records.append_envelope(scope, record)
    except SfxConflict as error:
        raise HandoverRefused("sfx.handover.concurrent", "another call wrote first; ask again") from error
