# © Artur Czarnecki. All rights reserved.

"""The one check before every submit or run under a grant. It only refuses.

``BOUNDED_AUTONOMOUS`` is not activatable: OD-SFX-R2-01 is not signed. Activation is an
explicit configuration that is off by default. Turning it on needs that signed decision
(and OD-SEF-R2 with SEF-X acceptance); this module neither makes nor simulates it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .contracts import SfxGrantRecord, UseRequest
from .errors import AutonomyRefused


@dataclass(frozen=True, slots=True)
class AutonomyActivation:
    """Explicit composition setting; off unless the deployment turns it on."""

    bounded_autonomous_enabled: bool = False


def time_state(record: SfxGrantRecord, now: datetime) -> str:
    """``ACTIVE``, ``REVOKED``, ``EXPIRED`` or ``DEADLINE_PASSED``; the bound itself is past."""
    if record.state == "REVOKED":
        return "REVOKED"
    if now >= datetime.fromisoformat(record.expires_at):
        return "EXPIRED"
    if now >= datetime.fromisoformat(record.envelope.mission_deadline):
        return "DEADLINE_PASSED"
    return "ACTIVE"


def consumption_known(record: SfxGrantRecord) -> bool:
    return all(use.state != "UNMEASURED" for use in record.uses)


def charged_cost(record: SfxGrantRecord) -> int:
    return sum(use.charged for use in record.uses)


def iterations_used(record: SfxGrantRecord) -> int:
    return len({use.iteration_id for use in record.uses})


def open_candidates(record: SfxGrantRecord) -> frozenset[str]:
    return frozenset(use.candidate_id for use in record.uses if use.state == "OPEN")


def check_use(
    record: SfxGrantRecord,
    request: UseRequest,
    *,
    now: datetime,
    activation: AutonomyActivation,
) -> int:
    """Refuse the use or return the cost it must reserve."""
    if not activation.bounded_autonomous_enabled:
        raise AutonomyRefused("not_activated", "BOUNDED_AUTONOMOUS is not activated")
    state = time_state(record, now)
    if state != "ACTIVE":
        raise AutonomyRefused(state.lower(), f"the grant is {state}")
    envelope = record.envelope
    if request.mission_id != record.mission_id or request.scenario_id != record.scenario_id:
        raise AutonomyRefused("mission", "the grant belongs to another mission")
    if request.goal_digest != envelope.goal_digest:
        raise AutonomyRefused("scope", "the goal is not the granted one")
    if request.blueprint_digest != envelope.blueprint_digest_pin:
        raise AutonomyRefused("scope", "the blueprint is not the granted one")
    if request.effect_class not in envelope.allowed_effect_classes:
        raise AutonomyRefused("scope", "the effect class is not granted")
    if not request.asset_refs or not set(request.asset_refs) <= set(envelope.allowed_asset_refs):
        raise AutonomyRefused("scope", "the assets are not named or not granted")
    if request.needs_egress:
        raise AutonomyRefused("scope", "egress is denied under a grant")

    if any(use.use_id == request.use_id for use in record.uses):
        raise AutonomyRefused("use_replayed", "this use was already admitted")
    if not consumption_known(record):
        raise AutonomyRefused("consumption_unmeasured", "a previous use has no measured consumption")
    for use in record.uses:
        if use.iteration_id != request.iteration_id:
            continue
        if use.candidate_id != request.candidate_id:
            raise AutonomyRefused("iterations", "an iteration belongs to one candidate")
        if use.effect_class == request.effect_class:
            raise AutonomyRefused("iterations", "one use of each effect class per iteration")
    known_iterations = {use.iteration_id for use in record.uses}
    if len(known_iterations | {request.iteration_id}) > envelope.max_iterations:
        raise AutonomyRefused("iterations", "the iteration budget is spent")
    if len(open_candidates(record) | {request.candidate_id}) > envelope.max_parallel_candidates:
        raise AutonomyRefused("parallel_candidates", "too many candidates are open")

    if request.estimated_cost is None:
        raise AutonomyRefused("cost_unknown", "the cost of this use is unknown")
    if request.currency != envelope.cost_budget.currency:
        raise AutonomyRefused("cost_unknown", "the cost is not in the budget currency")
    charged = charged_cost(record)
    limit = envelope.cost_budget.max_amount
    # An overrun already recorded also blocks a free use.
    if charged > limit or charged + request.estimated_cost > limit:
        raise AutonomyRefused("cost", "the cost budget is spent")
    return request.estimated_cost
