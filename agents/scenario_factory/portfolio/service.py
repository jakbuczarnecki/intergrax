# © Artur Czarnecki. All rights reserved.

"""Takes diagnostic runs into the portfolio, records what a person decides and rebuilds the view.

Nothing here composes, builds or starts anything: a build may only follow ``require_accepted``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, TypeVar

from intergrax.contracts.collaborative_work import CollaborativePrincipal
from intergrax.contracts.human_approver import HumanApproverEvidence
from pydantic import ValidationError

from agents.scenario_factory.blueprint.approval import ScenarioApprovalService, require_human_approver
from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.contracts.base import SfxArtifactRecord
from agents.scenario_factory.discovery.finding_report import DiagnosticFindingsReport, count_once
from agents.scenario_factory.discovery.finding_service import DiagnosticFindingService
from agents.scenario_factory.discovery.findings import DiagnosticFinding
from agents.scenario_factory.intake.masking import active_masker
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import (
    OPPORTUNITY_ASSESSMENT_KIND,
    OPPORTUNITY_BUILD_KIND,
    OPPORTUNITY_DECISION_KIND,
    OPPORTUNITY_SIGHTING_KIND,
)
from agents.scenario_factory.services.errors import SfxError
from agents.scenario_factory.value.opportunity import OpportunityAssessment

from .build import entry, join
from .contracts import (
    Choice,
    OpportunityBuildEntry,
    OpportunityDecision,
    OpportunityPortfolio,
    OpportunitySighting,
    PortfolioEntry,
    SightedLine,
)

NOT_A_VALUE_CLAIM: Final = (
    "Losses recomputed from the data of diagnostic runs. An opportunity is a proposal: it is neither a value "
    "estimate nor a decision to build."
)
RecordT = TypeVar("RecordT", bound=SfxArtifactRecord)


def _refused(code: str, message: str) -> SfxError:
    return SfxError(f"sfx.portfolio.{code}", message)


def _hashed(value: str) -> str:
    return canonical_digest(value).removeprefix("sha256:")


@dataclass(frozen=True, slots=True)
class Admission:
    """What one run added: opportunities never seen before, seen with another amount, or unchanged."""

    portfolio: OpportunityPortfolio
    new: tuple[str, ...]
    changed: tuple[str, ...]
    unchanged: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FinishedDiagnosis:
    """The checked findings of a finished run and what they added to the portfolio."""

    findings: DiagnosticFindingsReport
    admission: Admission


class PortfolioService:
    def __init__(
        self, *, records: SfxArtifactStore, findings: DiagnosticFindingService, approvals: ScenarioApprovalService
    ) -> None:
        self._records = records
        self._findings = findings
        self._approvals = approvals

    def finish_diagnosis(
        self, scope: SfxScope, *, scenario_id: str, run_id: str, finished_by: PrincipalRef, finished_at: datetime
    ) -> FinishedDiagnosis:
        """Report the findings of a finished diagnosis and take them into the portfolio.

        A finding that no longer holds refuses both; finishing the same run again changes nothing.
        """
        report = self._findings.report(scope, scenario_id=scenario_id, run_id=run_id)
        admission = self.admit(
            scope, scenario_id=scenario_id, run_id=run_id, admitted_by=finished_by, admitted_at=finished_at
        )
        return FinishedDiagnosis(report, admission)

    def admit(
        self, scope: SfxScope, *, scenario_id: str, run_id: str, admitted_by: PrincipalRef, admitted_at: datetime
    ) -> Admission:
        """Take the findings of one run in; taking the same run again changes nothing."""
        run, checked = self._findings.checked(scope, scenario_id=scenario_id, run_id=run_id)
        counted, _totals = count_once(checked)
        reported = {(line.finding_id, line.line_id): line for line in counted}
        lines = tuple(
            SightedLine(
                finding_id=finding.finding_id,
                finding_digest=finding.canonical_digest,
                line_id=line.line_id,
                currency=reported[finding.finding_id, line.line_id].currency,
                amount=reported[finding.finding_id, line.line_id].amount,
                counted=reported[finding.finding_id, line.line_id].counted,
                loss_keys=tuple(sorted(canonical_digest(key) for key in line.keys)),
            )
            for finding, checked_lines in checked
            for line in checked_lines
        )
        before = self.rebuild(scope)
        artifact_id = sfx_artifact_id(scenario_id, OPPORTUNITY_SIGHTING_KIND, _hashed(run_id))
        current = self._records.current(scope, artifact_id, OpportunitySighting)
        try:
            sighting = OpportunitySighting.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=run.work_item_id,
                scenario_id=scenario_id,
                artifact_id=artifact_id,
                version=self._records.current_version_number(scope, artifact_id) + 1,
                created_at=admitted_at.isoformat(),
                created_by=admitted_by,
                run_id=run_id,
                run_digest=run.run.canonical_digest,
                observed_at=run.created_at,
                lines=lines,
                hypotheses=sum(1 for finding, _ in checked if finding.loss is None),
            )
        except ValidationError as error:
            raise _refused("invalid", str(error.errors()[0]["msg"])) from error
        stamp = {"version", "created_at", "created_by", "canonical_digest"}
        if current is None or current.model_dump(exclude=stamp) != sighting.model_dump(exclude=stamp):
            self._records.append_envelope(scope, sighting)
        after = self.rebuild(scope)
        return _admission(before, after, scenario_id, run_id)

    def decide(
        self,
        scope: SfxScope,
        *,
        opportunity_id: str,
        choice: Choice,
        reason: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        decided_at: datetime,
    ) -> OpportunityDecision:
        """Only an identity-provider authenticated person with the right in the run's work item decides,
        and never a person who authored one of the findings behind the opportunity."""
        require_human_approver(approver, principal, scope.tenant_id)
        found = self.entry(scope, opportunity_id)
        scenario_id = found.findings[0].scenario_id
        artifact_id = sfx_artifact_id(scenario_id, OPPORTUNITY_DECISION_KIND, _hashed(opportunity_id))
        sighting_id = sfx_artifact_id(scenario_id, OPPORTUNITY_SIGHTING_KIND, _hashed(found.findings[0].run_id))
        sighting = self._records.current(scope, sighting_id, OpportunitySighting)
        if sighting is None:
            raise _refused("unknown", f"opportunity {opportunity_id} has no stored sighting; take its run in again")
        self._approvals.require_right(sighting, principal)
        self._require_not_author(scope, found, principal.principal_id)
        try:
            decision = OpportunityDecision.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=sighting.work_item_id,
                scenario_id=scenario_id,
                artifact_id=artifact_id,
                version=self._records.current_version_number(scope, artifact_id) + 1,
                created_at=decided_at.isoformat(),
                created_by=PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN"),
                opportunity_id=opportunity_id,
                choice=choice,
                loss_keys=found.loss_keys,
                amounts=found.amounts,
                decided_by=PrincipalRef(principal_id=principal.principal_id, actor_kind="HUMAN"),
                reason=active_masker().mask(reason, "REPORT"),
            )
        except ValidationError as error:
            first = error.errors()[0]
            where = "/".join(str(part) for part in first["loc"])
            raise _refused("invalid", f"{where}: {first['msg']}") from error
        self._records.append_envelope(scope, decision)
        return decision

    def findings_of(self, scope: SfxScope, found: PortfolioEntry) -> tuple[DiagnosticFinding, ...]:
        """The current version of every finding behind one opportunity."""
        wanted = {(item.scenario_id, item.run_id, item.finding_id) for item in found.findings}
        runs = sorted({(scenario_id, run_id) for scenario_id, run_id, _ in wanted})
        return tuple(
            finding
            for scenario_id, run_id in runs
            for finding in self._findings.findings(scope, scenario_id=scenario_id, run_id=run_id)
            if (scenario_id, run_id, finding.finding_id) in wanted
        )

    def _require_not_author(self, scope: SfxScope, found: PortfolioEntry, principal_id: str) -> None:
        for finding in self.findings_of(scope, found):
            versions = self._records.history(scope, finding.artifact_id, DiagnosticFinding)
            if any((v.created_by.actor_kind, v.created_by.principal_id) == ("HUMAN", principal_id) for v in versions):
                raise ApprovalError(
                    f"{principal_id} authored finding {finding.finding_id}; another person must decide",
                    code="sfx.approval.self_approval",
                )

    def build_of(self, scope: SfxScope, found: PortfolioEntry) -> OpportunityBuildEntry | None:
        """The scenario already opened for this opportunity, if any."""
        if not found.answered_by:
            return None
        ref = found.answered_by[0].build_entry_ref
        return self._records.get(scope, ref.artifact_id, ref.version, OpportunityBuildEntry)

    def record_build(self, scope: SfxScope, build: OpportunityBuildEntry) -> None:
        self._records.append_envelope(scope, build)

    def rebuild(self, scope: SfxScope) -> OpportunityPortfolio:
        """The portfolio of the caller's tenant and workspace, from the stored records alone."""
        artifact_ids = self._records.workspace_artifact_ids(scope)
        sightings = self._load(scope, artifact_ids, OPPORTUNITY_SIGHTING_KIND, OpportunitySighting)
        decisions = [
            version
            for artifact_id in artifact_ids
            if _kind(artifact_id) == OPPORTUNITY_DECISION_KIND
            for version in self._records.history(scope, artifact_id, OpportunityDecision)
        ]
        assessments = self._load(scope, artifact_ids, OPPORTUNITY_ASSESSMENT_KIND, OpportunityAssessment)
        builds = self._load(scope, artifact_ids, OPPORTUNITY_BUILD_KIND, OpportunityBuildEntry)
        entries = [
            entry(group, assessments=assessments, decisions=decisions, builds=builds) for group in join(sightings)
        ]
        return OpportunityPortfolio.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            entries=tuple(sorted(entries, key=lambda item: item.opportunity_id)),
            hypotheses_not_listed=sum(item.hypotheses for item in sightings),
            statement=NOT_A_VALUE_CLAIM,
        )

    def entry(self, scope: SfxScope, opportunity_id: str) -> PortfolioEntry:
        for item in self.rebuild(scope).entries:
            if item.opportunity_id == opportunity_id:
                return item
        raise _refused("unknown", f"there is no opportunity {opportunity_id} in this portfolio; name a listed one")

    def require_accepted(self, scope: SfxScope, opportunity_id: str) -> OpportunityDecision:
        """The decision of a person a build of this opportunity needs; refused without one."""
        found = self.entry(scope, opportunity_id)
        ref = found.decision_ref
        decision = None if ref is None else self._records.get(scope, ref.artifact_id, ref.version, OpportunityDecision)
        if decision is None or decision.choice != "ACCEPTED" or decision.decided_by.actor_kind != "HUMAN":
            raise _refused(
                "not_accepted", f"no person accepted {opportunity_id}; ask for the decision before any build"
            )
        return decision

    def _load(
        self, scope: SfxScope, artifact_ids: Sequence[str], kind: str, record_type: type[RecordT]
    ) -> list[RecordT]:
        found = [
            self._records.current(scope, artifact_id, record_type)
            for artifact_id in artifact_ids
            if _kind(artifact_id) == kind
        ]
        return [item for item in found if item is not None]


def _kind(artifact_id: str) -> str:
    parts = artifact_id.split(":")
    return parts[2] if len(parts) > 2 and parts[0] == "sfx" else ""


def _admission(before: OpportunityPortfolio, after: OpportunityPortfolio, scenario_id: str, run_id: str) -> Admission:
    new: list[str] = []
    changed: list[str] = []
    unchanged: list[str] = []
    for item in after.entries:
        if not any((found.scenario_id, found.run_id) == (scenario_id, run_id) for found in item.findings):
            continue
        keys = frozenset(item.loss_keys)
        earlier = [old for old in before.entries if keys.intersection(old.loss_keys)]
        if not earlier:
            new.append(item.opportunity_id)
        elif any(old.amounts == item.amounts for old in earlier):
            unchanged.append(item.opportunity_id)
        else:
            changed.append(item.opportunity_id)
    return Admission(after, tuple(new), tuple(changed), tuple(unchanged))
