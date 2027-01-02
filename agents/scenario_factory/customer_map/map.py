# © Artur Czarnecki. All rights reserved.

"""The customer map, computed from the stored records on every call and never stored."""

from __future__ import annotations

from collections.abc import Sequence

from ..contracts import ScenarioValueReport
from ..contracts.base import ArtifactVersionRef
from ..customer_model import CustomerModelService
from ..deployment.errors import DeploymentRefused
from ..deployment.suspension import SuspensionBoard
from ..evaluation.contracts import ScenarioEvaluationVerdict
from ..execution.recorded import SandboxRunRecord
from ..handover.contracts import ScenarioResult
from ..links.contracts import OfferedPort, ScenarioLink, ScenarioLinkDeclaration
from ..links.errors import LinkRefused
from ..links.sources import current_declaration, declaration_id, offered_by
from ..persistence import SfxArtifactStore, SfxScope
from ..portfolio import PortfolioService
from ..register.build import ScenarioRegisterBuilder
from ..register.contracts import RegisteredScenario, RegisterGap
from ..register.sources import UNREADABLE
from .contracts import CustomerMap, LinkState, MapLink, MapResult, MapTerm, UncoveredNeed

Gaps = set[RegisterGap]


class CustomerMapBuilder:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        register: ScenarioRegisterBuilder,
        portfolio: PortfolioService,
        model: CustomerModelService,
        board: SuspensionBoard | None,
    ) -> None:
        self._records = records
        self._register = register
        self._portfolio = portfolio
        self._model = model
        self._board = board

    def build(self, scope: SfxScope) -> CustomerMap:
        register = self._register.build(scope)
        gaps: Gaps = set(register.gaps)
        versions: dict[str, list[RegisteredScenario]] = {}
        for item in register.scenarios:
            versions.setdefault(item.scenario_id, []).append(item)
        links: list[MapLink] = []
        results: list[MapResult] = []
        for scenario_id in sorted(versions):
            links.extend(self._links(scope, scenario_id, versions, gaps))
            results.extend(self._results(scope, scenario_id, gaps))
        needs = tuple(
            UncoveredNeed(
                opportunity_id=entry.opportunity_id,
                state=entry.state,
                found_by=tuple(sorted({finding.scenario_id for finding in entry.findings})),
                findings=entry.findings,
                amounts=entry.amounts,
            )
            for entry in self._portfolio.rebuild(scope).entries
            if not entry.answered_by
        )
        ordered = tuple(sorted(gaps, key=lambda gap: (gap.scenario_id, gap.source, gap.code, gap.detail)))
        model = self._model.current(scope)
        terms = () if model is None else model.terms
        return CustomerMap.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            complete=not ordered,
            scenarios=register.scenarios,
            links=tuple(links),
            results=tuple(results),
            uncovered_needs=needs,
            terms=tuple(
                MapTerm(
                    term_id=term.term_id,
                    scenario_ids=tuple(sorted(need.scenario_id for need in term.needs)),
                    open_conflict=term.open_conflict,
                )
                for term in terms
            ),
            gaps=ordered,
        )

    def _links(
        self, scope: SfxScope, user: str, versions: dict[str, list[RegisteredScenario]], gaps: Gaps
    ) -> list[MapLink]:
        """Links of the current declaration, and those an earlier version declared and the current one dropped."""
        try:
            history = self._records.history(scope, declaration_id(user), ScenarioLinkDeclaration)
        except UNREADABLE:
            gaps.add(_gap(user, "sfx.map.links_unreadable", "the link declaration cannot be read; restore it"))
            return []
        if not history:
            return []
        declared = sorted(history, key=lambda item: item.version)
        current = declared[-1]
        found = {(link.source_scenario_id, link.output_id): (link, current) for link in current.uses}
        dropped: set[tuple[str, str]] = set()
        for earlier in reversed(declared[:-1]):
            for link in earlier.uses:
                key = (link.source_scenario_id, link.output_id)
                if key not in found:
                    found[key] = (link, earlier)
                    dropped.add(key)
        return [
            self._link(scope, user, link, declaration, key in dropped, versions, gaps)
            for key, (link, declaration) in sorted(found.items())
        ]

    def _link(
        self,
        scope: SfxScope,
        user: str,
        link: ScenarioLink,
        declaration: ScenarioLinkDeclaration,
        dropped: bool,
        versions: dict[str, list[RegisteredScenario]],
        gaps: Gaps,
    ) -> MapLink:
        source = link.source_scenario_id
        listed = versions.get(source, [])
        source_declaration: ScenarioLinkDeclaration | None = None
        ports: dict[str, OfferedPort] | None = {}
        if listed:
            try:
                source_declaration = current_declaration(self._records, scope, source)
                ports = offered_by(self._records, scope, source, source_declaration)
            except LinkRefused as error:
                gaps.add(_gap(source, error.code, str(error)[:500]))
                ports = None
        state, reason = _state(
            link, listed, versions.get(user, []), ports, dropped, self._suspension(scope, source, listed, gaps)
        )
        return MapLink(
            user_scenario_id=user,
            source_scenario_id=source,
            output_id=link.output_id,
            kind=link.kind,
            meaning=link.meaning,
            input_id=link.input_id,
            state=state,
            reason=reason,
            user_declaration_version=declaration.version,
            source_declaration_version=None if source_declaration is None else source_declaration.version,
            source_package_versions=tuple(item.package_version for item in listed if item.package_version is not None),
        )

    def _suspension(
        self, scope: SfxScope, source: str, listed: Sequence[RegisteredScenario], gaps: Gaps
    ) -> tuple[LinkState, str] | None:
        """The stop of a deployed source, read from the board; ``None`` if nothing holds it."""
        deployments = sorted({deployment.deployment_id for item in listed for deployment in item.deployments})
        unknown: tuple[LinkState, str] | None = None
        for deployment_id in deployments:
            if self._board is None:
                gaps.add(_gap(source, "sfx.map.suspension_unread", "hand in the suspension board"))
                return "SUSPENSION_UNKNOWN", "the source is deployed and no suspension board was handed in"
            try:
                self._board.require_active(scope, source, deployment_id)
            except DeploymentRefused as refused:
                if refused.code == "sfx.suspension.suspended":
                    return "SOURCE_SUSPENDED", f"{deployment_id} of the source is suspended; a person resumes it"
                gaps.add(_gap(source, refused.code, str(refused)[:500]))
                unknown = "SUSPENSION_UNKNOWN", f"no suspension state is recorded for {deployment_id}"
        return unknown

    def _withdrawn(self, scope: SfxScope, result: ScenarioResult) -> bool:
        """This version was withdrawn, or one it was made from."""
        head = self._records.current(scope, result.artifact_id, ScenarioResult)
        if head is None or result.version in head.withdrawn_versions:
            return True
        for ref in result.upstream:
            made_from = self._records.get(scope, ref.artifact_id, ref.version, ScenarioResult)
            if made_from is None or self._withdrawn(scope, made_from):
                return True
        return False

    def _results(self, scope: SfxScope, scenario_id: str, gaps: Gaps) -> list[MapResult]:
        found: list[MapResult] = []
        prefix = f"sfx:{scenario_id}:"
        for artifact_id in sorted(self._records.workspace_artifact_ids(scope)):
            if not artifact_id.startswith(prefix):
                continue
            try:
                result = self._result(scope, scenario_id, artifact_id)
            except UNREADABLE:
                gaps.add(_gap(scenario_id, "sfx.map.result_unreadable", f"artifact {artifact_id} cannot be read"[:500]))
                continue
            if result is not None:
                found.append(result)
        return found

    def _result(self, scope: SfxScope, scenario_id: str, artifact_id: str) -> MapResult | None:
        schema_id = self._records.current_schema_id(scope, artifact_id)
        if schema_id == ScenarioResult.SCHEMA_ID:
            handed = self._records.current(scope, artifact_id, ScenarioResult)
            if handed is not None:
                return MapResult(
                    scenario_id=scenario_id,
                    kind="HANDED_OVER",
                    artifact_ref=handed.artifact_ref(),
                    outcome="WITHDRAWN" if self._withdrawn(scope, handed) else "PUBLISHED",
                )
        if schema_id == SandboxRunRecord.SCHEMA_ID:
            run = self._records.current(scope, artifact_id, SandboxRunRecord)
            if run is not None:
                return MapResult(
                    scenario_id=scenario_id,
                    kind="SANDBOX_RUN",
                    artifact_ref=run.artifact_ref(),
                    outcome=run.run.code_verdict,
                )
        if schema_id == ScenarioEvaluationVerdict.SCHEMA_ID:
            verdict = self._records.current(scope, artifact_id, ScenarioEvaluationVerdict)
            if verdict is not None:
                return MapResult(
                    scenario_id=scenario_id,
                    kind="EVALUATION_VERDICT",
                    artifact_ref=ArtifactVersionRef(
                        schema_id=verdict.SCHEMA_ID,
                        artifact_id=artifact_id,
                        version=self._records.current_version_number(scope, artifact_id),
                        canonical_digest=verdict.canonical_digest,
                    ),
                    outcome=verdict.overall,
                )
        if schema_id == ScenarioValueReport.SCHEMA_ID:
            value = self._records.current(scope, artifact_id, ScenarioValueReport)
            if value is not None:
                return MapResult(
                    scenario_id=scenario_id,
                    kind="VALUE_MEASURED" if value.basis == "MEASURED" else "VALUE_ESTIMATE",
                    artifact_ref=value.artifact_ref(),
                    outcome=None,
                )
        return None


def _state(
    link: ScenarioLink,
    source: Sequence[RegisteredScenario],
    user: Sequence[RegisteredScenario],
    ports: dict[str, OfferedPort] | None,
    dropped: bool,
    stop: tuple[LinkState, str] | None = None,
) -> tuple[LinkState, str]:
    if dropped:
        return "LINK_WITHDRAWN", "the current declaration no longer states this link"
    if not source:
        return "SOURCE_MISSING", "the source scenario is not in the register; restore it or confirm the links again"
    if all(item.retired for item in source):
        return "SOURCE_WITHDRAWN", "every version of the source is retired; confirm other links"
    if stop is not None:
        return stop
    if ports is None:
        return "UNREADABLE", "the records of the source cannot be read; restore them"
    port = ports.get(link.output_id)
    if port is None:
        return "OUTPUT_GONE", "the source no longer offers this output; confirm the links again"
    if (port.kind, port.meaning) != (link.kind, link.meaning):
        return "MEANING_DIFFERS", "the source states another meaning or kind now; confirm the links again"
    if user and all(item.retired for item in user):
        return "USER_WITHDRAWN", "every version of the using scenario is retired"
    return "OK", "the source offers the output with the confirmed meaning"


def _gap(scenario_id: str, code: str, detail: str) -> RegisterGap:
    return RegisterGap(scenario_id=scenario_id, source="STORE", code=code, detail=detail)
