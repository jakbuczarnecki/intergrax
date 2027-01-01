# © Artur Czarnecki. All rights reserved.

"""The read-only policy of the read-only scenario types (SFP-S8-01 ``diagnostic``, SFP-S10-04 ``measuring``).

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

from ..contracts import ScenarioType, is_read_only_type

READ_ONLY_RULE_ID = "sfx.diagnostic.read_only"


class ReadOnlyScenarioPolicy:
    """Authorizes no side effect at all; there is no inner port it could defer to."""

    def __init__(self, scenario_type: ScenarioType = "diagnostic") -> None:
        self._scenario_type = scenario_type

    def authorize(
        self,
        request: CollaborativeWorkEnforcementRequest,
        *,
        source_agent_id: str = "platform.orchestration.tool_invocation",
        source_step_id: str | None = None,
    ) -> MeaningfulSideEffectAuthorizationResult:
        decision = PolicyDecision(
            action=PolicyAction.DENY,
            reason=f"a {self._scenario_type} scenario examines and changes nothing",
            policy_rule_id=f"sfx.{self._scenario_type}.read_only",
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
    if scenario_type is not None and is_read_only_type(scenario_type):
        return ReadOnlyScenarioPolicy(scenario_type)
    return authorization
