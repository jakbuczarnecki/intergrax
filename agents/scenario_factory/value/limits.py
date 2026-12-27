# © Artur Czarnecki. All rights reserved.

"""Commercial pilot limits (R2-W8-05) as data, and the one check against them.

They restate the sandbox boundary of the commercialization roadmap. No volume, duration or
price limit is stated by the design, so none is invented here. Self-service is documented
only: there is no code that offers it.
"""

from __future__ import annotations

from typing import Final, Literal

from ..contracts import ArrayOf, SfxContractModel
from ..services.errors import SfxError
from .contracts import PilotTerms


class PilotLimits(SfxContractModel):
    environment: Literal["LAB"] = "LAB"
    highest_authority_level: Literal["L2"] = "L2"
    data_origins: ArrayOf[str] = ("REFERENCE", "SYNTHETIC")
    writes_to_client_systems: Literal[False] = False
    uses_production_credentials: Literal[False] = False
    human_submit_required: Literal[True] = True
    self_service: Literal[False] = False
    states_a_price: Literal[False] = False


PILOT_LIMITS: Final = PilotLimits()


def pilot_violations(terms: PilotTerms) -> tuple[str, ...]:
    limits = PILOT_LIMITS
    broken: list[str] = []
    if terms.environment != limits.environment:
        broken.append("environment")
    if terms.authority_level == "L3":
        broken.append("authority_level")
    if not set(terms.data_origins) <= set(limits.data_origins):
        broken.append("data_origins")
    if terms.writes_to_client_systems:
        broken.append("writes_to_client_systems")
    if terms.uses_production_credentials:
        broken.append("uses_production_credentials")
    if not terms.human_submit:
        broken.append("human_submit")
    if terms.self_service:
        broken.append("self_service")
    if terms.states_a_price:
        broken.append("states_a_price")
    return tuple(broken)


def require_within_pilot_limits(terms: PilotTerms) -> None:
    broken = pilot_violations(terms)
    if broken:
        raise SfxError("sfx.value.pilot_limit", f"outside the commercial pilot limits: {', '.join(broken)}")
