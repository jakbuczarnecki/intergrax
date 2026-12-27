# © Artur Czarnecki. All rights reserved.

"""What the design lets a door leave out, and the expected authorization of every cell.

The oracle restates SFX_CANONICALIZATION.md section 4 and OD-SFX-17 on purpose: it must not
call the product policy.
"""

from __future__ import annotations

from typing import Final

from agents.scenario_factory.services import SfxOperation

CLI_NOT_OFFERED: Final = (
    "SFX_CANONICALIZATION.md section 4 PC-3: the offline CLI is L0/L1 on local files only; "
    "this operation reads or writes a shared store"
)

_RANK: Final = {"L0": 0, "L1": 1, "L2": 2}


def offline_allowed(operation: SfxOperation) -> bool:
    return operation.offline and not operation.writes_shared_state


def denial(door: str, caller: str, operation: SfxOperation, requested: str | None) -> str | None:
    """Expected ``sfx.error`` code, or ``None`` when the cell is allowed.

    ``caller`` is ``none`` (offline CLI), ``human``, ``service`` or ``api_key``.
    """
    if door == "CLI" and not offline_allowed(operation):
        return "sfx.policy.offline_forbidden"
    if requested == "L3":
        return "sfx.policy.l3_forbidden"
    wanted = operation.level if requested is None else requested
    if wanted not in _RANK:
        return "sfx.policy.level_unknown"
    ceiling = 2 if caller == "human" and door != "CLI" else 1
    if _RANK[operation.level] > _RANK[wanted]:
        return "sfx.policy.level_insufficient"
    if _RANK[wanted] > ceiling:
        return "sfx.policy.authority_exceeded"
    return None
