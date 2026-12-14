# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""ECS-S5-42-P29 R-POLICY-BUNDLE: meaningful side-effect decisions carry the admitted bundle."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.meaningful_side_effect import MeaningfulSideEffectKind, MeaningfulSideEffectRequest
from intergrax.contracts.meaningful_side_effect_policy import MeaningfulSideEffectPolicyRule
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.contracts.runtime_policy_bundle import build_immutable_runtime_policy_bundle
from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_RULES = (MeaningfulSideEffectPolicyRule(rule_id="allow.pay", decision=PolicyAction.ALLOW, action="pay"),)


def _bundle():  # noqa: ANN202
    return build_immutable_runtime_policy_bundle(
        bundle_id="bundle.side-effect",
        version="7",
        rules=(),
        issued_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _request(action: str = "pay", *, principal_id: str | None = "u1") -> MeaningfulSideEffectRequest:
    return MeaningfulSideEffectRequest(
        action=action,
        kinds=(MeaningfulSideEffectKind.COMMITMENT,),
        side_effect_scope_id="scope-1",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        principal_id=principal_id,
    )


def _stamp(decision) -> tuple[str, str, str]:  # noqa: ANN001
    return (decision.policy_bundle_id, decision.policy_bundle_version, decision.policy_bundle_digest)


@pytest.mark.parametrize(
    ("action", "principal", "expected"),
    [
        ("pay", "u1", PolicyAction.ALLOW),
        ("other", "u1", PolicyAction.DENY),  # indeterminate: no matching rule
        ("pay", None, PolicyAction.DENY),  # principal missing
    ],
)
def test_bound_engine_stamps_every_side_effect_decision_and_keeps_the_verdict(
    action: str, principal: str | None, expected: PolicyAction
) -> None:
    bundle = _bundle()
    request = _request(action, principal_id=principal)
    bound = RuntimePolicyEngine(meaningful_side_effect_rules=_RULES, admitted_policy_bundle=bundle)
    unbound = RuntimePolicyEngine(meaningful_side_effect_rules=_RULES)

    decision = bound.evaluate_meaningful_side_effect(request)
    plain = unbound.evaluate_meaningful_side_effect(request)

    assert decision.action is expected
    assert _stamp(decision) == (bundle.bundle_id, bundle.version, bundle.canonical_digest)
    assert (decision.action, decision.reason, decision.policy_rule_id) == (
        plain.action,
        plain.reason,
        plain.policy_rule_id,
    )


def test_unbound_engine_invents_no_bundle() -> None:
    decision = RuntimePolicyEngine(meaningful_side_effect_rules=_RULES).evaluate_meaningful_side_effect(_request())
    assert _stamp(decision) == ("", "", "")
