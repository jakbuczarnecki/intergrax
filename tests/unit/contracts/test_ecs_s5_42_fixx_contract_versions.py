# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42 FIXX: changed public contracts carry an explicit version."""

from __future__ import annotations

import pytest
from intergrax.agents.persistence import declarative_run_binding
from intergrax.contracts import governance_audit_read, middleware_hook_semantics
from intergrax.runtime.architecture.cost_quota import QuotaGovernanceReport
from intergrax.runtime.architecture.tenant_fairness_quota import TenantFairnessQuotaPlan

pytestmark = pytest.mark.unit


def test_run_binding_call_shape_is_versioned() -> None:
    assert declarative_run_binding.DECLARATIVE_RUN_BINDING_VERSION == "2.0.0"


def test_middleware_subject_facet_is_versioned() -> None:
    assert middleware_hook_semantics.MIDDLEWARE_EXECUTION_SUBJECT_FACET_VERSION == "2.0.0"


@pytest.mark.parametrize("model", [QuotaGovernanceReport, TenantFairnessQuotaPlan])
def test_quota_contracts_that_can_now_deny_carry_a_new_major_version(
    model: type[QuotaGovernanceReport] | type[TenantFairnessQuotaPlan],
) -> None:
    assert model().schema_version == "2.0.0"


def test_audit_event_source_is_versioned() -> None:
    assert governance_audit_read.GOVERNANCE_AUDIT_EVENT_SOURCE_VERSION == "1.0.0"
    assert "GOVERNANCE_AUDIT_EVENT_SOURCE_VERSION" in governance_audit_read.__all__
