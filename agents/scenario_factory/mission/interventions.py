# © Artur Czarnecki. All rights reserved.

"""The escalations and interventions of one mission, derived from its append-only revisions.

The mission record is the only store: every pause, stop and escalation is a revision with its
author and time. This reads them as typed entries and writes nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Annotated, Final

from ..contracts import Identifier, PositiveInt, Timestamp
from ..contracts.base import SfxContractModel, bounded
from ..persistence import MissionRecord
from .errors import MissionRefused
from .state import decode_status
from .stops import MissionState

_INTERVENED: Final = frozenset({"PAUSED", "STOPPED", "ESCALATED"})


class MissionIntervention(SfxContractModel):
    #: Version of the mission revision that entered the state.
    mission_version: PositiveInt
    state: MissionState
    #: Author of that revision: the human who paused or stopped, or the driver's principal.
    requested_by: Identifier
    #: The stop code, or the state name where a human gave no code.
    reason_code: Annotated[str, bounded(128)]
    raised_at: Timestamp
    #: Author and time of the next revision in another state; both None while unresolved.
    resolved_by: Identifier | None
    resolved_at: Timestamp | None


def mission_interventions(history: Sequence[MissionRecord]) -> tuple[MissionIntervention, ...]:
    """``history`` is every revision in version order; an unreadable state is refused."""
    states = []
    for record in history:
        status = decode_status(record.state_projection)
        if status is None:
            raise MissionRefused("state_unreadable", "a mission revision cannot be read")
        states.append(status)
    # Consecutive revisions in the same state and code are one intervention.
    starts = [0] if states else []
    starts += [
        index
        for index, (before, after) in enumerate(pairwise(states), start=1)
        if (before.state, before.code) != (after.state, after.code)
    ]
    found = []
    for position, index in enumerate(starts):
        status = states[index]
        if status.state not in _INTERVENED:
            continue
        ended = history[starts[position + 1]] if position + 1 < len(starts) else None
        found.append(
            MissionIntervention(
                mission_version=index + 1,
                state=status.state,
                requested_by=history[index].created_by,
                reason_code=status.code or status.state,
                raised_at=history[index].created_at,
                resolved_by=None if ended is None else ended.created_by,
                resolved_at=None if ended is None else ended.created_at,
            )
        )
    return tuple(found)
