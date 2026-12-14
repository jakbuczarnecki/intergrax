# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Typed "autonomy human-required" input for the canonical MSE HITL gate (AFS-W3-22-P23).

The autonomy middleware states that the effective autonomy level caps a side-effecting tool at
``ASK`` (or ``MANUAL``): a human must approve before the tool runs. This is an *additional*
condition on top of fresh policy authorization. It is never an authorization: it cannot turn a
policy outcome into ``ALLOW`` and it never replaces the governed continuation.

The value is produced only by the autonomy middleware; it is absent everywhere else.
"""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.contracts.autonomy_level import AutonomyLevel


@dataclass(frozen=True, slots=True)
class AutonomyHumanRequirement:
    """Autonomy asks for a human decision before the named tool may run."""

    tool_id: str
    effective_autonomy: AutonomyLevel
    reason: str

    def __post_init__(self) -> None:
        if not self.tool_id.strip():
            raise ValueError("tool_id required")
        if self.effective_autonomy is AutonomyLevel.AUTONOMOUS:
            raise ValueError("AUTONOMOUS autonomy never requires a human decision")
        if not self.reason.strip():
            raise ValueError("reason required")


__all__ = ["AutonomyHumanRequirement"]
