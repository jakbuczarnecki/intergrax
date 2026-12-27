# © Artur Czarnecki. All rights reserved.

"""Mission state as a projection in the mission record; the record owner keeps the history.

The state is written into ``MissionRecord.state_projection`` of the next mission revision
with the owner's compare-and-swap. A state never touches the champion.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Final, get_args

from ..canonical import canonical_json_bytes, parse_json_strict
from ..persistence import MissionRecord, MissionStore, SfxConflict, SfxNotFound, SfxScope
from .errors import MissionRefused
from .stops import MissionState

_KEY: Final = "sfx_mission_state"
_CREATED: Final = "CREATED"
#: Lost compare-and-swap rounds before a change is refused.
_MAX_ATTEMPTS: Final = 16
_STATES: Final[dict[str, MissionState]] = {name: name for name in get_args(MissionState)}


@dataclass(frozen=True, slots=True)
class MissionStatus:
    state: MissionState
    code: str | None = None
    reason: str | None = None


def decode_status(projection: str | None) -> MissionStatus | None:
    """``None`` means unreadable. A mission without a projection was never stopped."""
    if projection is None or projection == _CREATED:
        return MissionStatus("ACTIVE")
    try:
        value = parse_json_strict(projection.encode("utf-8"))
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    state, code, reason = value.get(_KEY), value.get("stop_code"), value.get("reason")
    matched = _STATES.get(state) if isinstance(state, str) else None
    if matched is None:
        return None
    if not all(item is None or isinstance(item, str) for item in (code, reason)):
        return None
    return MissionStatus(matched, code, reason)


def change_status(
    missions: MissionStore,
    scope: SfxScope,
    scenario_id: str,
    mission_id: str,
    *,
    work_item_id: str,
    decide: Callable[[MissionStatus | None, MissionRecord], tuple[MissionStatus, str] | None],
    by: str,
    now: datetime,
) -> MissionStatus | None:
    """Apply ``decide`` to the current revision; it returns ``(status, phase)`` or ``None``.

    A lost race decides again on the new revision, so no stop, pause or champion written by
    another writer is overwritten.
    """
    for _ in range(_MAX_ATTEMPTS):
        version = missions.mission_version(scope, scenario_id, mission_id)
        history = missions.mission_history(scope, scenario_id, mission_id)
        if version == 0 or len(history) < version:
            raise SfxNotFound("mission does not exist in the caller scope")
        record = history[version - 1]
        current = decode_status(record.state_projection)
        decided = decide(current, record)
        if decided is None:
            return current
        status, phase = decided
        projection = {_KEY: status.state, "stop_code": status.code, "reason": status.reason, "actor": by}
        fields = record.model_dump(exclude={"canonical_digest"})
        fields.update(
            lifecycle_phase=phase,
            state_projection=canonical_json_bytes(projection).decode("utf-8"),
            created_at=max(now, datetime.fromisoformat(record.created_at)),
            created_by=by,
        )
        try:
            missions.append_mission(
                scope, MissionRecord.sealed(**fields), work_item_id=work_item_id, expected_version=version
            )
        except SfxConflict:
            continue
        return status
    raise MissionRefused("contended", "the mission changes too fast; nothing was written")
