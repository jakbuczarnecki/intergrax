# © Artur Czarnecki. All rights reserved.
"""AFS-W3-18 / FRZ-TEN-10: policy-learning approvals are tenant-scoped and never cross tenants."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.policy_learning_approval import (
    InMemoryPolicyLearningApprovalStore,
    PolicyLearningApprovalRequiredError,
    require_policy_learning_approval,
)
from tests.unit.runtime.adaptive.test_adaptive_apply_wave4 import _policy_learning_package

pytestmark = pytest.mark.unit


def test_approval_recorded_for_one_tenant_does_not_approve_another() -> None:
    store = InMemoryPolicyLearningApprovalStore()
    store.record_approval("p-1", tenant_id="tenant_a", approver_id="owner:ops")

    assert store.is_approved("p-1", tenant_id="tenant_a") is True
    assert store.is_approved("p-1", tenant_id="tenant_b") is False


@pytest.mark.parametrize("tenant", ["", "   "])
def test_blank_tenant_is_refused_on_read_and_write(tenant: str) -> None:
    store = InMemoryPolicyLearningApprovalStore()
    with pytest.raises(ValueError, match="tenant_id"):
        store.record_approval("p-1", tenant_id=tenant, approver_id="owner:ops")
    with pytest.raises(ValueError, match="tenant_id"):
        store.is_approved("p-1", tenant_id=tenant)


def test_apply_gate_rejects_an_approval_that_belongs_to_another_tenant() -> None:
    store = InMemoryPolicyLearningApprovalStore()
    package = _policy_learning_package()
    store.record_approval(package.proposal_id, tenant_id="tenant_a", approver_id="owner:ops")

    require_policy_learning_approval(package, tenant_id="tenant_a", approval_store=store)
    with pytest.raises(PolicyLearningApprovalRequiredError):
        require_policy_learning_approval(package, tenant_id="tenant_b", approval_store=store)
