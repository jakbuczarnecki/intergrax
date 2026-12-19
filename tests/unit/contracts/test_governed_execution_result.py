# © Artur Czarnecki. All rights reserved.

"""PC-4: atomic GovernedExecutionResult consistency."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.contracts.evaluated_policy_decision import EvaluatedPolicyDecision
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.governed_execution_result import (
    GovernedExecutionResult,
    GovernedExecutionResultV2,
)
from intergrax.contracts.governed_proof import GovernedProofProfile
from intergrax.contracts.provider_invocation import (
    ProviderInvocation,
    ProviderInvocationOutcome,
    ProviderInvocationStatus,
)
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from pydantic import ValidationError

from external_contractor_adapter.side_effect_actions import (
    ACTION_ACCEPT_QUOTE,
    ACTION_CANCEL_EXTERNAL_WORK,
    ACTION_CREATE_EXTERNAL_WORK,
)

_T0 = datetime(2026, 7, 21, 10, 0, 0, tzinfo=UTC)
_DIGEST = "sha256:" + ("ab" * 32)


def _decision(*, action: str = "external_work.create") -> EvaluatedPolicyDecision:
    d = PolicyDecision(
        action=PolicyAction.ALLOW,
        policy_rule_id="r.create",
        policy_bundle_id="b1",
        policy_bundle_version="1",
        policy_bundle_digest=_DIGEST,
        decision_id="d1",
    )
    return EvaluatedPolicyDecision(
        decision=d,
        bundle_id="b1",
        bundle_version="1",
        bundle_digest=_DIGEST,
        matched_rule_id="r.create",
        evaluated_at=_T0,
        request_digest=_DIGEST,
    )


def _proof(**overrides) -> GovernedProofProfile:
    base = dict(
        principal_id="u1",
        tenant_id="ten1",
        task_id="t1",
        run_id="r1",
        action="external_work.create",
        resource="scope",
        provider_id="prov",
        policy_action=PolicyAction.ALLOW,
        policy_rule_id="r.create",
        policy_reason="ok",
        correlation_id="c1",
        idempotency_key="i1",
    )
    base.update(overrides)
    return GovernedProofProfile.model_validate(base)


def _invocation(**overrides) -> ProviderInvocation:
    base = dict(
        invocation_id="inv-1",
        tenant_id="ten1",
        provider_id="prov",
        operation="create_work",
        task_id="t1",
        run_id="r1",
        correlation_id="c1",
        idempotency_key="i1",
        request_digest=_DIGEST,
        started_at=_T0,
    )
    base.update(overrides)
    return ProviderInvocation.model_validate(base)


def _outcome(**overrides) -> ProviderInvocationOutcome:
    base = dict(
        invocation_id="inv-1",
        tenant_id="ten1",
        status=ProviderInvocationStatus.SUCCEEDED,
        completed_at=_T0,
    )
    base.update(overrides)
    return ProviderInvocationOutcome.model_validate(base)


def _ger(**overrides) -> GovernedExecutionResult:
    base = dict(
        execution_id="exec-1",
        task_id="t1",
        run_id="r1",
        principal_id="u1",
        tenant_id="ten1",
        correlation_id="c1",
        idempotency_key="i1",
        action="external_work.create",
        evaluated_policy_decision=_decision(),
        provider_invocation=_invocation(),
        provider_outcome=_outcome(),
        proof=_proof(),
        execution_started_at=_T0,
        execution_completed_at=_T0,
    )
    base.update(overrides)
    return GovernedExecutionResult.model_validate(base)


def test_consistent_result_ok() -> None:
    assert _ger().execution_id == "exec-1"


@pytest.mark.parametrize("record", ["provider_invocation", "provider_outcome"])
def test_rejects_provider_record_of_another_tenant(record: str) -> None:
    foreign = _invocation() if record == "provider_invocation" else _outcome()
    with pytest.raises(ValueError, match="tenant_id_inconsistent"):
        _ger(**{record: foreign.model_copy(update={"tenant_id": "other"})})


def test_external_work_create_action_operation_binding_ok() -> None:
    result = _ger(
        action=ACTION_CREATE_EXTERNAL_WORK,
        proof=_proof(action=ACTION_CREATE_EXTERNAL_WORK),
        provider_invocation=_invocation(operation="create_work"),
    )
    assert result.action == ACTION_CREATE_EXTERNAL_WORK
    assert result.provider_invocation.operation == "create_work"


def test_external_work_accept_quote_action_operation_binding_ok() -> None:
    result = _ger(
        action=ACTION_ACCEPT_QUOTE,
        proof=_proof(action=ACTION_ACCEPT_QUOTE),
        provider_invocation=_invocation(operation="submit_quote_acceptance"),
    )
    assert result.action == ACTION_ACCEPT_QUOTE


def test_external_work_cancel_action_operation_binding_ok() -> None:
    result = _ger(
        action=ACTION_CANCEL_EXTERNAL_WORK,
        proof=_proof(action=ACTION_CANCEL_EXTERNAL_WORK),
        provider_invocation=_invocation(operation="cancel_work"),
    )
    assert result.action == ACTION_CANCEL_EXTERNAL_WORK


def test_external_work_effect_contract_matches_provider_invocation_operation() -> None:
    from intergrax.contracts.governed_execution_result import (
        external_work_invocation_operation_matches_effect_contract,
    )

    assert external_work_invocation_operation_matches_effect_contract(
        contract_operation_key="external_work.create_work",
        invocation_operation="create_work",
    )
    assert not external_work_invocation_operation_matches_effect_contract(
        contract_operation_key="external_work.accept_quote",
        invocation_operation="create_work",
    )


def test_external_work_action_operation_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="action_operation_mismatch"):
        _ger(
            action=ACTION_ACCEPT_QUOTE,
            proof=_proof(action=ACTION_ACCEPT_QUOTE),
            provider_invocation=_invocation(operation="create_work"),
        )


def test_legacy_uppercase_action_not_in_binding_map() -> None:
    """GR-6 canonical identity only — legacy CREATE_EXTERNAL_WORK is not validated."""
    legacy = "CREATE_EXTERNAL_WORK"
    result = _ger(
        action=legacy,
        proof=_proof(action=legacy),
        provider_invocation=_invocation(operation="create_work"),
    )
    assert result.action == legacy


def test_reject_mismatched_task() -> None:
    with pytest.raises(ValueError, match="task_id_inconsistent"):
        _ger(proof=_proof(task_id="other"))


def test_reject_mismatched_invocation() -> None:
    with pytest.raises(ValueError, match="invocation_id_outcome_mismatch"):
        _ger(provider_outcome=_outcome(invocation_id="inv-other"))


def test_reject_cross_execution_proof_decision() -> None:
    with pytest.raises(ValueError, match="proof_policy_rule_mismatch"):
        _ger(proof=_proof(policy_rule_id="other-rule"))


def test_neutral_contract_accepts_non_external_work_action_identity() -> None:
    """Non-External-Work actions are not subject to action→operation binding."""
    action = "payments.capture"
    result = _ger(
        action=action,
        proof=_proof(action=action),
        provider_invocation=_invocation(operation="capture_payment"),
    )
    assert result.action == action
    assert result.provider_invocation.operation == "capture_payment"


def _ger_v2(**overrides) -> GovernedExecutionResultV2:
    task_id = overrides.get("task_id", mint_task_id())
    run_id = overrides.get("run_id", mint_run_id())
    tenant_id = overrides.get("tenant_id", "ten1")
    proof = overrides.get(
        "proof",
        _proof(
            task_id=str(task_id),
            run_id=str(run_id),
            action=ACTION_CREATE_EXTERNAL_WORK,
        ),
    )
    base = dict(
        task_id=task_id,
        run_id=run_id,
        attempt_id=overrides.get("attempt_id", mint_attempt_id()),
        execution_id=overrides.get("execution_id", mint_execution_id()),
        principal_id="u1",
        tenant_id=tenant_id,
        correlation_id="c1",
        idempotency_key="i1",
        action=ACTION_CREATE_EXTERNAL_WORK,
        evaluated_policy_decision=_decision(),
        provider_invocation=_invocation(
            task_id=str(task_id),
            run_id=str(run_id),
            operation="create_work",
            tenant_id=tenant_id,
        ),
        provider_outcome=_outcome(tenant_id=tenant_id),
        proof=proof,
        execution_started_at=_T0,
        execution_completed_at=_T0,
    )
    for key, value in overrides.items():
        if key not in {"task_id", "run_id", "attempt_id", "execution_id", "proof"}:
            base[key] = value
    return GovernedExecutionResultV2.model_validate(base)


def test_ger_v2_rejects_blank_tenant() -> None:
    with pytest.raises(ValidationError):
        _ger_v2(tenant_id="  ")


def test_ger_v2_rejects_proof_tenant_mismatch() -> None:
    task_id = mint_task_id()
    run_id = mint_run_id()
    with pytest.raises(ValueError, match="tenant_id_inconsistent"):
        _ger_v2(
            task_id=task_id,
            run_id=run_id,
            proof=_proof(
                task_id=str(task_id),
                run_id=str(run_id),
                tenant_id="other",
                action=ACTION_CREATE_EXTERNAL_WORK,
            ),
        )
