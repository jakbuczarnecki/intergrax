# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Hook context and results (architecture §42.3).

``HookContext`` satisfies :class:`~intergrax.contracts.middleware_hook_semantics.MiddlewareHookInvocationContext`
for cross-layer middleware. ``runtime_state`` remains a runtime-internal compatibility carrier for
hook-registry mutation and is not part of the Tier-0 middleware ABI.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from intergrax.contracts.autonomy_human_requirement import AutonomyHumanRequirement
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.middleware_hook_action import HookAction
from intergrax.contracts.middleware_hook_point import HookPoint
from intergrax.contracts.middleware_hook_semantics import (
    EmptyMiddlewareHookPayload,
    MiddlewareExecutionSubjectFacet,
    MiddlewareHookPayload,
)
from intergrax.runtime.events.runtime_event import RuntimeEvent


class HookContext(BaseModel):
    task_id: str
    run_id: str
    node_id: str | None = None
    agent_id: str | None = None
    step_id: str | None = None
    phase: ExecutionPhase = ExecutionPhase.STEP_EXECUTION
    hook_point: HookPoint = HookPoint.BEFORE_TASK_INTAKE
    payload: MiddlewareHookPayload = Field(default_factory=EmptyMiddlewareHookPayload)
    subject: MiddlewareExecutionSubjectFacet = Field(
        default_factory=MiddlewareExecutionSubjectFacet,
    )
    runtime_state: dict[str, Any] = Field(default_factory=dict)
    event: RuntimeEvent | None = None

    model_config = {"arbitrary_types_allowed": True}


class HookResult(BaseModel):
    action: HookAction = HookAction.ALLOW
    modified_payload: dict[str, Any] | None = None
    reason: str | None = None
    # Set only by the autonomy middleware, always together with ``BLOCK``: the block stays the
    # fail-closed default and only a consumer that composes the canonical MSE HITL pause may
    # turn it into a governed pause (AFS-W3-22-P23).
    autonomy_human_required: AutonomyHumanRequirement | None = None

    model_config = {"arbitrary_types_allowed": True}
