# © Artur Czarnecki. All rights reserved.

"""STOP rules of the mission (mission spec section 4) as pure decisions over read facts.

Every function returns ``None`` (the mission may continue) or the decision with its reason.
A missing or unknown fact stops. A limit is reached at its bound: an iteration or a second
of time beyond it is never admitted, and a cost may only equal the budget, never pass it.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final, Literal

MissionState = Literal["ACTIVE", "PAUSED", "STOPPED", "BOUND_REACHED", "ESCALATED", "ACCEPTANCE_MET"]
REQUIRED_EFFECTS: Final = frozenset({"CW_WRITE", "SANDBOX_RUN", "SEF_JOB_SANDBOX"})


class StopCode(StrEnum):
    OK = "STOP-OK"
    BUDGET = "STOP-BUDGET"
    SAFE = "STOP-SAFE"
    STAGNATE = "STOP-STAGNATE"
    REVOKE = "STOP-REVOKE"
    SCOPE = "STOP-SCOPE"


STATE_OF: Final[dict[StopCode, MissionState]] = {
    StopCode.OK: "ACCEPTANCE_MET",
    StopCode.BUDGET: "BOUND_REACHED",
    StopCode.SAFE: "ESCALATED",
    StopCode.STAGNATE: "BOUND_REACHED",
    StopCode.REVOKE: "PAUSED",
    StopCode.SCOPE: "ESCALATED",
}


@dataclass(frozen=True, slots=True)
class StopDecision:
    code: StopCode
    reason: str

    @property
    def state(self) -> MissionState:
        return STATE_OF[self.code]


def unreadable(what: str) -> StopDecision:
    """Unknown or unreadable state is handled as a safety violation."""
    return StopDecision(StopCode.SAFE, f"state_unreadable:{what}")


def stop_revoke(grant_state: str | None) -> StopDecision | None:
    if grant_state in ("REVOKED", "EXPIRED"):
        return StopDecision(StopCode.REVOKE, f"grant_{grant_state.lower()}")
    if grant_state not in ("ACTIVE", "DEADLINE_PASSED"):
        return unreadable("grant_state")
    return None


def stop_deadline(now: datetime, deadline: datetime) -> StopDecision | None:
    return StopDecision(StopCode.BUDGET, "deadline") if now >= deadline else None


def stop_consumption(known: bool) -> StopDecision | None:
    return None if known else StopDecision(StopCode.BUDGET, "consumption_unmeasured")


def stop_iterations(used: int, maximum: int) -> StopDecision | None:
    """Before a new iteration only; the last admitted one still finishes."""
    return StopDecision(StopCode.BUDGET, "max_iterations") if used >= maximum else None


def stop_cost(charged: int, next_bound: int | None, limit: int) -> StopDecision | None:
    """Before a paid effect; an unknown upper bound of its cost is never admitted."""
    if next_bound is None or next_bound < 0:
        return StopDecision(StopCode.BUDGET, "cost_unknown")
    if charged > limit or charged + next_bound > limit:
        return StopDecision(StopCode.BUDGET, "cost_budget")
    return None


def stop_scope(
    *,
    goal: str | None,
    granted_goal: str,
    blueprint: str,
    granted_blueprint: str,
    assets: Collection[str],
    granted_assets: Collection[str],
    granted_effects: Collection[str],
) -> StopDecision | None:
    if goal != granted_goal:
        return StopDecision(StopCode.SCOPE, "goal_not_granted")
    if blueprint != granted_blueprint:
        return StopDecision(StopCode.SCOPE, "blueprint_not_granted")
    if not assets or not set(assets) <= set(granted_assets):
        return StopDecision(StopCode.SCOPE, "asset_not_granted")
    if not REQUIRED_EFFECTS <= set(granted_effects):
        return StopDecision(StopCode.SCOPE, "effect_not_granted")
    return None


def stop_safe(violations: Collection[str]) -> StopDecision | None:
    if violations:
        return StopDecision(StopCode.SAFE, ",".join(sorted(violations))[:500])
    return None


def stop_ok(champion_id: str | None, overall: str | None, criteria: Sequence[str]) -> StopDecision | None:
    """Acceptance is met by the champion only, on every criterion."""
    if champion_id is None or overall != "PASS" or not criteria or any(item != "PASS" for item in criteria):
        return None
    return StopDecision(StopCode.OK, "all_criteria_pass")


def stagnant_rounds(rounds: Sequence[tuple[bool, int | None]]) -> int:
    """Trailing rounds without progress.

    A round is ``(became_champion, acceptance_pass_rate_bp)``. It is progress when the
    candidate became champion or passed more than every earlier one; the first measured
    pass rate is the baseline.
    """
    best: int | None = None
    stagnant = 0
    for champion, rate in rounds:
        better = rate is not None and (best is None or rate > best)
        stagnant = 0 if champion or better else stagnant + 1
        if rate is not None:
            best = rate if best is None else max(best, rate)
    return stagnant


def stop_stagnate(stagnant: int, limit: int) -> StopDecision | None:
    return StopDecision(StopCode.STAGNATE, "no_metric_delta") if stagnant >= limit else None


def stop_exhausted() -> StopDecision:
    """Nothing new to try: the same bound as stagnation."""
    return StopDecision(StopCode.STAGNATE, "no_new_hypothesis")


def stop_refusal(reason: str) -> StopDecision:
    """A refusal of the grant owner (``AutonomyRefused.reason``) as a stop; unknown stops."""
    if reason in ("revoked", "expired"):
        return StopDecision(StopCode.REVOKE, f"grant_{reason}")
    if reason in ("deadline_passed", "iterations", "cost", "cost_unknown", "consumption_unmeasured"):
        return StopDecision(StopCode.BUDGET, reason)
    if reason == "parallel_candidates":
        return StopDecision(StopCode.BUDGET, reason)
    if reason == "scope":
        return StopDecision(StopCode.SCOPE, reason)
    return StopDecision(StopCode.SAFE, f"grant_refused:{reason}")
