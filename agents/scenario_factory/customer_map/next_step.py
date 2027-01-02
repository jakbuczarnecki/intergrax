# © Artur Czarnecki. All rights reserved.

"""Possible next scenarios out of the portfolio. The factory proposes; a person chooses; nothing is built."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Final

from intergrax.contracts.collaborative_work import CollaborativePrincipal
from intergrax.contracts.human_approver import HumanApproverEvidence

from ..execution.models import SandboxRunResult
from ..links.errors import LinkRefused
from ..links.sources import current_declaration, offered_by
from ..persistence import SfxArtifactStore, SfxScope
from ..persistence.scope import DIAGNOSIS_DELTA_KIND, OPPORTUNITY_SIGHTING_KIND
from ..portfolio import PortfolioService
from ..portfolio.contracts import OpportunityDecision, OpportunitySighting, PortfolioEntry
from ..portfolio.service import NOT_A_VALUE_CLAIM
from ..register.build import ScenarioRegisterBuilder
from .contracts import CandidateLink, DiagnosisDelta, NextStepCandidate, NextStepProposal
from .errors import refused

ORDERING_RULE: Final = (
    "Most diagnostic runs that saw the loss first, then the earliest first sighting, then the opportunity id. "
    "Amounts do not order candidates: they are in different currencies and are no value estimate."
)
_ALWAYS_UNKNOWN: Final = (
    "the inputs and outputs of the next scenario are not specified yet",
    "the cost of building and running it is not assessed",
    "no value is estimated; the amounts are what the diagnostic runs state on the data they received",
)


class NextStepService:
    def __init__(
        self, *, records: SfxArtifactStore, register: ScenarioRegisterBuilder, portfolio: PortfolioService
    ) -> None:
        self._records = records
        self._register = register
        self._portfolio = portfolio

    def propose(self, scope: SfxScope) -> NextStepProposal:
        """Computed on each call from the portfolio, the register, the links and the findings."""
        live = sorted({item.scenario_id for item in self._register.build(scope).scenarios if not item.retired})
        open_entries = [
            entry
            for entry in self._portfolio.rebuild(scope).entries
            if not entry.answered_by and (entry.state != "DECLINED" or entry.changed_since_decision)
        ]
        ordered = sorted(open_entries, key=lambda item: (-_runs(item), item.first_seen, item.opportunity_id))
        gone = self._no_longer_found(scope)
        return NextStepProposal.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            ordering_rule=ORDERING_RULE,
            statement=NOT_A_VALUE_CLAIM,
            candidates=tuple(
                self._candidate(scope, rank, entry, live, gone) for rank, entry in enumerate(ordered, start=1)
            ),
        )

    def choose(
        self,
        scope: SfxScope,
        *,
        proposal_digest: str,
        opportunity_id: str,
        reason: str,
        approver: HumanApproverEvidence,
        principal: CollaborativePrincipal,
        decided_at: datetime,
    ) -> OpportunityDecision:
        """Record a person's choice of one proposed candidate as the accepted decision of its opportunity.

        It builds nothing: ``open_scenario_from_opportunity`` is a further act of a person.
        """
        shown = self.propose(scope)
        if shown.canonical_digest != proposal_digest:
            raise refused("proposal_changed", "the proposal changed since it was shown; read it again and choose")
        if all(item.opportunity_id != opportunity_id for item in shown.candidates):
            raise refused("not_proposed", f"{opportunity_id} is not in the proposal; choose one of its candidates")
        return self._portfolio.decide(
            scope,
            opportunity_id=opportunity_id,
            choice="ACCEPTED",
            reason=reason,
            approver=approver,
            principal=principal,
            decided_at=decided_at,
        )

    def _candidate(
        self,
        scope: SfxScope,
        rank: int,
        entry: PortfolioEntry,
        live: Sequence[str],
        gone: frozenset[tuple[str, str, str]],
    ) -> NextStepCandidate:
        links, unknowns = self._links(scope, entry, live)
        if any((item.scenario_id, item.run_id, item.finding_id) in gone for item in entry.findings):
            unknowns.append("a repeated diagnosis no longer found this loss; check its result before choosing")
        return NextStepCandidate(
            rank=rank,
            opportunity_id=entry.opportunity_id,
            state=entry.state,
            findings=entry.findings,
            proof_level="TECHNICAL",
            evidence_refs=self._evidence(scope, entry),
            amounts=entry.amounts,
            runs_seen=_runs(entry),
            first_seen=entry.first_seen,
            candidate_links=links,
            unknowns=(*_ALWAYS_UNKNOWN, *unknowns),
        )

    def _links(
        self, scope: SfxScope, entry: PortfolioEntry, live: Sequence[str]
    ) -> tuple[tuple[CandidateLink, ...], list[str]]:
        """Declared outputs of the scenarios that found the loss and outputs named like a source it read."""
        found_by = {item.scenario_id for item in entry.findings}
        sources = {layout.source for finding in self._portfolio.findings_of(scope, entry) for layout in finding.layouts}
        links: dict[tuple[str, str], CandidateLink] = {}
        unknowns: list[str] = []
        for scenario_id in sorted(found_by.union(live)):
            try:
                declaration = current_declaration(self._records, scope, scenario_id)
                ports = offered_by(self._records, scope, scenario_id, declaration)
            except LinkRefused:
                unknowns.append(f"the declared outputs of {scenario_id} cannot be read")
                continue
            for output_id, port in sorted(ports.items()):
                if scenario_id not in found_by and output_id not in sources:
                    continue
                links[scenario_id, output_id] = CandidateLink(
                    basis="FOUND_BY" if scenario_id in found_by else "SAME_NAME_AS_SOURCE",
                    source_scenario_id=scenario_id,
                    output_id=output_id,
                    kind=port.kind,
                    meaning=port.meaning,
                )
        if not links:
            unknowns.append("no declared output was found that the next scenario could use")
        return tuple(links[key] for key in sorted(links)), unknowns

    def _evidence(self, scope: SfxScope, entry: PortfolioEntry) -> tuple[str, ...]:
        """The run results the sightings of these findings were computed from."""
        digests: set[str] = set()
        runs = {(item.scenario_id, item.run_id) for item in entry.findings}
        for artifact_id in self._records.workspace_artifact_ids(scope):
            if _kind(artifact_id) != OPPORTUNITY_SIGHTING_KIND:
                continue
            sighting = self._records.current(scope, artifact_id, OpportunitySighting)
            if sighting is not None and (sighting.scenario_id, sighting.run_id) in runs:
                digests.add(sighting.run_digest)
        return tuple(sorted(f"sfx-record:{SandboxRunResult.SCHEMA_ID}:{digest}" for digest in digests))

    def _no_longer_found(self, scope: SfxScope) -> frozenset[tuple[str, str, str]]:
        gone: set[tuple[str, str, str]] = set()
        for artifact_id in self._records.workspace_artifact_ids(scope):
            if _kind(artifact_id) != DIAGNOSIS_DELTA_KIND:
                continue
            delta = self._records.current(scope, artifact_id, DiagnosisDelta)
            if delta is None:
                continue
            gone.update(
                (finding.scenario_id, finding.run_id, finding.finding_id)
                for item in delta.items
                if item.status == "GONE"
                for finding in item.earlier_findings
            )
        return frozenset(gone)


def _runs(entry: PortfolioEntry) -> int:
    return len({(item.scenario_id, item.run_id) for item in entry.findings})


def _kind(artifact_id: str) -> str:
    parts = artifact_id.split(":")
    return parts[2] if len(parts) > 2 and parts[0] == "sfx" else ""
