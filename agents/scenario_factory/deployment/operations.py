# © Artur Czarnecki. All rights reserved.

"""The door of the kill switch (SFP-S11-05, SFP-S16-02).

Anyone who may write can suspend, also an automatic actor, and nothing is asked in advance: the
returned incident record names the dependent scenarios that the stop hits.
"""

from __future__ import annotations

from typing import Final

from ..contracts.base import Identifier
from ..services import commands as c
from ..services.layer import SfxResult
from ..services.policy import SfxRequestContext
from ..services.ports import SfxPorts, bound
from ..services.support import actor_of, command_operation, record_result, scope_of


class SuspendCommand(c.ScenarioCommand):
    deployment_id: Identifier
    cause_code: Identifier


def _suspend(ports: SfxPorts, command: SuspendCommand, context: SfxRequestContext) -> SfxResult:
    incident = bound(ports.incidents, "incidents").suspend(
        scope_of(context, command.workspace_id),
        command.scenario_id,
        command.deployment_id,
        cause_code=command.cause_code,
        suspended_by=actor_of(context),
    )
    return record_result("sfx.deployment_suspend", incident)


DEPLOYMENT_OPERATIONS: Final = (command_operation("sfx.deployment_suspend", "L1", SuspendCommand, _suspend),)
