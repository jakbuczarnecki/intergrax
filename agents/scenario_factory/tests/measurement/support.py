# © Artur Czarnecki. All rights reserved.

"""Test doubles of the measurement plan tests. ``AnyApproval`` is no approval authority."""

from __future__ import annotations

from typing import Any

from agents.scenario_factory import contracts as c
from agents.scenario_factory.measurement.contracts import MeasurementPeriod, MeasurementPlan, PlanTerms

OWNER = c.PrincipalRef(principal_id="user-owner", actor_kind="HUMAN")


def terms(**changes: Any) -> PlanTerms:
    fields: dict[str, Any] = {
        "metric": "invoices matched without a person",
        "unit": "percent",
        "baseline": "41.5",
        "period": MeasurementPeriod(start="2027-03-01T00:00:00+00:00", end="2027-04-01T00:00:00+00:00"),
        "source": "synthetic ledger export",
        "calculation": "matched / received * 100",
        "owner": OWNER,
    }
    return PlanTerms.model_validate({**fields, **changes})


def approval_of(plan: MeasurementPlan) -> c.ScenarioApprovalRef:
    """A reference bound to the digest of ``plan``; only ``AnyApproval`` takes it without a binding."""
    return c.ScenarioApprovalRef.sealed(
        tenant_id=plan.tenant_id,
        workspace_id=plan.workspace_id,
        work_item_id=plan.work_item_id,
        binding_id="binding-double",
        approval_kind="MEASUREMENT_PLAN_APPROVAL",
        work_artifact_version_ref=c.WorkArtifactVersionLocator(
            work_artifact_id=plan.artifact_id, work_artifact_version_id=f"{plan.artifact_id}:v{plan.version}"
        ),
        approved_artifact_digest=plan.canonical_digest,
        decision_proposal_ref=c.DecisionProposalLocator(decision_id="d-1", lineage_version="1", branch_id="main"),
        approver=c.HumanApprover(principal_id="user-approver", actor_kind="HUMAN"),
        created_at="2027-03-01T00:00:00+00:00",
    )


class AnyApproval:
    def require_valid(self, approval: Any, artifact: Any, *, approval_kind: str, contributors: Any) -> None:
        if approval.approved_artifact_digest != artifact.canonical_digest:
            raise ValueError("sfx.approval.stale_digest: another version")
