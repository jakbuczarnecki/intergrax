# © Artur Czarnecki. All rights reserved.

"""A scenario with synthetic findings, assessment, alternatives and a measurement plan.

Stores, services and approvals are real; only the released fixtures of the run are a test double.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import agents.scenario_factory.tests.blueprint.support as blueprint_support
from agents.scenario_factory.discovery.root_cause import FindingRef
from agents.scenario_factory.measurement.contracts import PlanTerms
from agents.scenario_factory.measurement.service import MeasurementPlanService
from agents.scenario_factory.proposal import (
    ProposalApprovalRef,
    ProposalApprovalService,
    ProposalExportService,
    ProposalPackage,
    ProposalPackageService,
)
from agents.scenario_factory.resolution.strategy import Judgement, StrategyCriterion, StrategyOption, StrategyService
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.tests.discovery.finding_support import (
    AUTHOR,
    RUN_ID,
    World,
    build_world,
    draft,
    overcharge,
)
from agents.scenario_factory.tests.measurement.support import terms
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, WORK_ITEM, at
from agents.scenario_factory.value.contracts import InputSource
from agents.scenario_factory.value.opportunity import (
    CRITERIA,
    Criterion,
    DeclaredPoints,
    Opportunity,
    OpportunityService,
)

APPROVER = blueprint_support.APPROVER
MEASURED: InputSource = "MEASURED"


def option(solution_class: str, summary: str, basis: str = "fits the recorded cause") -> StrategyOption:
    judgement = Judgement(criterion_id="fit", verdict="MEETS", basis=basis)
    return StrategyOption.model_validate(
        {"solution_class": solution_class, "summary": summary, "judgements": (judgement,)}
    )


@dataclass
class Proposal:
    world: World
    harness: blueprint_support.Harness
    packages: ProposalPackageService
    approvals: ProposalApprovalService
    exports: ProposalExportService

    def findings(self, statement: str = "Invoiced above the agreed price") -> None:
        self.world.record(draft("f-over", "15.00", {"l1": overcharge("E1")}, statement=statement))

    def assessment(self, title: str = "Check the unit price against the order before payment") -> None:
        service = OpportunityService(records=self.world.backend.records)
        criteria = service.declare_criteria(
            SCOPE,
            scenario_id=SCENARIO,
            work_item_id=WORK_ITEM,
            criteria=tuple(
                Criterion(name=name, weight_bp=2500, zero_points_means="none", hundred_points_means="most")
                for name in CRITERIA
            ),
            created_by=AUTHOR,
            created_at=at(6),
        )
        found = self.world.service.findings(SCOPE, scenario_id=SCENARIO, run_id=RUN_ID)
        cited = tuple(FindingRef(finding_id=f.finding_id, finding_digest=f.canonical_digest) for f in found)
        points = DeclaredPoints(low=60, high=70, source=MEASURED, reference="run:1")
        service.assess(
            SCOPE,
            scenario_id=SCENARIO,
            work_item_id=WORK_ITEM,
            criteria_ref=criteria.artifact_ref(),
            options=(
                Opportunity(
                    option_id="check",
                    kind="CHANGE",
                    title=title,
                    finding_refs=cited,
                    root_cause_refs=(),
                    value=points,
                    cost=None,
                    effort=None,
                    risk=None,
                ),
                Opportunity(
                    option_id="nothing",
                    kind="NO_BUILD",
                    title="Change nothing",
                    finding_refs=(),
                    root_cause_refs=(),
                    value=None,
                    cost=None,
                    effort=None,
                    risk=None,
                ),
            ),
            created_by=AUTHOR,
            created_at=at(7),
        )

    def alternatives(self, summary: str = "A rule that compares invoice and order", minute: int = 9) -> None:
        service = StrategyService(records=self.world.backend.records)
        criteria = service.declare_criteria(
            SCOPE,
            scenario_id=SCENARIO,
            work_item_id=WORK_ITEM,
            criteria=(StrategyCriterion(criterion_id="fit", statement="Solves the stated cause"),),
            created_by=AUTHOR,
            created_at=at(8),
        )
        service.compare(
            SCOPE,
            scenario_id=SCENARIO,
            work_item_id=WORK_ITEM,
            criteria_ref=criteria.artifact_ref(),
            opportunity_refs=(),
            options=(option("RULES", summary), option("NO_BUILD", "Keep the manual check")),
            created_by=AUTHOR,
            created_at=at(minute),
        )

    def plan(self, value: PlanTerms | None = None) -> None:
        MeasurementPlanService(records=self.world.backend.records, clock=lambda: at(10)).propose(
            SCOPE, work_item_id=WORK_ITEM, scenario_id=SCENARIO, terms=value or terms(), created_by=AUTHOR
        )

    def all_parts(self) -> None:
        self.findings()
        self.assessment()
        self.alternatives()
        self.plan()

    def compose(self, run_id: str | None = RUN_ID, minute: int = 20) -> ProposalPackage:
        return self.packages.compose(
            SCOPE,
            scenario_id=SCENARIO,
            work_item_id=WORK_ITEM,
            run_id=run_id,
            created_by=AUTHOR,
            created_at=at(minute),
        )

    def approve(self, package: ProposalPackage, subject: str = APPROVER) -> ProposalApprovalRef:
        self.harness.publish(package)
        return self.exports.approve(
            SCOPE,
            package=package,
            reviewed_digest=package.canonical_digest,
            approver=blueprint_support.evidence(subject),
            principal=blueprint_support.principal(subject, tenant_id=SCOPE.tenant_id),
        )


def build_proposal(root: Path, monkeypatch: pytest.MonkeyPatch, **world: Any) -> Proposal:
    monkeypatch.setattr(blueprint_support, "TENANT", SCOPE.tenant_id)
    monkeypatch.setattr(blueprint_support, "WORKSPACE", SCOPE.workspace_id)
    built = build_world(root, **world)
    harness = blueprint_support.Harness(
        members=(APPROVER, AUTHOR.principal_id),
        work_item=WORK_ITEM,
        tenant=SCOPE.tenant_id,
        workspace=SCOPE.workspace_id,
    )
    approvals = ProposalApprovalService(
        bindings=harness.service._bindings,
        artifact_versions=harness.artifacts.version,
        authority=harness.gate,
        decisions=PlatformApprovalDecisions(human_records=harness.human_records, finalizations=harness.finalizations),
    )
    packages = ProposalPackageService(records=built.backend.records, findings=built.service)
    exports = ProposalExportService(records=built.backend.records, packages=packages, approvals=approvals)
    return Proposal(built, harness, packages, approvals, exports)
