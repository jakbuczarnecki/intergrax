# © Artur Czarnecki. All rights reserved.

"""The read-only policy of a ``diagnostic`` scenario (SFP-S8-01).

The policy is a platform side-effect authorization port that answers DENY to every request. The
platform asks that port before any side-effecting tool, and the governed write path before any
write or compensation, so the refusal does not depend on what the scenario's code does.
"""

from __future__ import annotations

from intergrax.contracts.collaborative_work import (
    CollaborativeWorkEnforcementRequest,
    CollaborativeWorkEnforcementResult,
    PolicyCompositionResult,
)
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationPort,
    MeaningfulSideEffectAuthorizationResult,
)
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision

from ..contracts import ScenarioType

READ_ONLY_RULE_ID = "sfx.diagnostic.read_only"


class ReadOnlyScenarioPolicy:
    """Authorizes no side effect at all; there is no inner port it could defer to."""

    def authorize(
        self,
        request: CollaborativeWorkEnforcementRequest,
        *,
        source_agent_id: str = "platform.orchestration.tool_invocation",
        source_step_id: str | None = None,
    ) -> MeaningfulSideEffectAuthorizationResult:
        decision = PolicyDecision(
            action=PolicyAction.DENY,
            reason="a diagnostic scenario examines and changes nothing",
            policy_rule_id=READ_ONLY_RULE_ID,
        )
        composition = PolicyCompositionResult(decision=decision, collaborative_authority=decision)
        return MeaningfulSideEffectAuthorizationResult(
            permitted=False,
            decision=decision,
            enforcement_result=CollaborativeWorkEnforcementResult(
                operation_id=request.operation_id, composition=composition
            ),
            requires_governed_continuation=False,
        )


def scenario_authorization(
    scenario_type: ScenarioType | None, authorization: MeaningfulSideEffectAuthorizationPort
) -> MeaningfulSideEffectAuthorizationPort:
    """The port a runtime of this scenario composes its write channels with."""
    if scenario_type == "diagnostic":
        return ReadOnlyScenarioPolicy()
    return authorization
