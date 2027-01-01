# © Artur Czarnecki. All rights reserved.

"""Port by which the governed write path asks, directly before a write, whether writes are stopped (SFP-S11-05)."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from ..persistence.scope import SfxScope


class WriteEnd(StrEnum):
    """How an attempt that had begun ended; ``OUTCOME_UNKNOWN`` is to be reconciled, never repeated blind."""

    DONE = "DONE"
    REFUSED = "REFUSED"
    OUTCOME_UNKNOWN = "OUTCOME_UNKNOWN"


class WriteStop(Protocol):
    def begin_write(self, scope: SfxScope, scenario_id: str, *, key: str) -> str:
        """Register an attempt and return its ticket.

        Raises ``ActionRefused`` when the scenario is suspended or the state cannot be read.
        """
        ...

    def end_write(self, scope: SfxScope, scenario_id: str, ticket: str, end: WriteEnd) -> None: ...
