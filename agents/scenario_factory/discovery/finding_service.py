# © Artur Czarnecki. All rights reserved.

"""Records the findings of a diagnostic run and reports them (SFP-S8-02).

Only a recorded, passed run of a ``diagnostic`` test plan produces findings. Both when a finding is
recorded and when a report is built, the factory recomputes it from the run's data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from pydantic import ValidationError

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import PrincipalRef, ScenarioTestPlan
from agents.scenario_factory.execution.recorded import RecordedSandboxRuns, SandboxRunRecord
from agents.scenario_factory.intake.classification import FieldDeclaration
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import DIAGNOSTIC_FINDING_KIND
from agents.scenario_factory.testplan import CaseInputSource

from .finding_check import CheckedLine, check_lines, exact_sum, read_run_data, refused, require_keys_may_be_stored
from .finding_report import (
    NOT_A_VALUE_CLAIM,
    DiagnosticFindingsReport,
    ReportedFinding,
    count_once,
)
from .findings import Confidence, DiagnosticFinding, Loss, RecordRef, SourceLayout


@dataclass(frozen=True, slots=True)
class FindingDraft:
    """What the diagnostic scenario states; a draft with ``loss=None`` is a hypothesis."""

    finding_id: str
    statement: str
    confidence: Confidence
    owner: str
    layouts: Sequence[SourceLayout] = ()
    record_refs: Sequence[RecordRef] = ()
    loss: Loss | None = None


def _hashed(run_id: str) -> str:
    return canonical_digest(run_id).removeprefix("sha256:")


class DiagnosticFindingService:
    def __init__(self, *, records: SfxArtifactStore, inputs: CaseInputSource) -> None:
        self._records = records
        self._inputs = inputs

    def record(
        self,
        scope: SfxScope,
        draft: FindingDraft,
        *,
        scenario_id: str,
        run_id: str,
        created_by: PrincipalRef,
        created_at: datetime,
        declared: Sequence[FieldDeclaration] = (),
    ) -> DiagnosticFinding:
        """Check the draft against the run's data and store it; the same content is not stored twice."""
        run = self._diagnostic_run(scope, scenario_id, run_id)
        artifact_id = sfx_artifact_id(scenario_id, DIAGNOSTIC_FINDING_KIND, _hashed(run_id), draft.finding_id)
        number = self._records.current_version_number(scope, artifact_id)
        data = read_run_data(self._inputs, run.run, draft.layouts)
        require_keys_may_be_stored(data, draft.record_refs)
        try:
            finding = DiagnosticFinding.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=run.work_item_id,
                scenario_id=scenario_id,
                artifact_id=artifact_id,
                version=number + 1,
                created_at=created_at.isoformat(),
                created_by=created_by,
                finding_id=draft.finding_id,
                run_id=run_id,
                run_digest=run.run.canonical_digest,
                environment_class=run.run.environment_class or "LAB",
                standing="HYPOTHESIS" if draft.loss is None else "FACT",
                statement=data.masked(draft.statement, declared),
                confidence=draft.confidence,
                owner=draft.owner,
                layouts=tuple(draft.layouts),
                record_refs=tuple(draft.record_refs),
                loss=draft.loss,
            )
        except ValidationError as error:
            first = error.errors()[0]
            where = "/".join(str(part) for part in first["loc"])
            raise refused("invalid", f"{where}: {first['msg']}") from error
        self._require_same_layouts(scope, finding)
        self._recompute(run, finding)
        current = self._records.current(scope, artifact_id, DiagnosticFinding)
        stamp = {"version", "created_at", "canonical_digest"}
        if current is not None and current.model_dump(exclude=stamp) == finding.model_dump(exclude=stamp):
            return current
        self._records.append_envelope(scope, finding)
        return finding

    def findings(self, scope: SfxScope, *, scenario_id: str, run_id: str) -> tuple[DiagnosticFinding, ...]:
        """The current version of every finding of one run, by finding id."""
        prefix = sfx_artifact_id(scenario_id, DIAGNOSTIC_FINDING_KIND, _hashed(run_id)) + ":"
        found = [
            self._records.current(scope, artifact_id, DiagnosticFinding)
            for artifact_id in self._records.scenario_artifact_ids(scope, scenario_id)
            if artifact_id.startswith(prefix)
        ]
        return tuple(sorted((item for item in found if item is not None), key=lambda item: item.finding_id))

    def checked(
        self, scope: SfxScope, *, scenario_id: str, run_id: str
    ) -> tuple[SandboxRunRecord, list[tuple[DiagnosticFinding, list[CheckedLine]]]]:
        """The run and its findings, each recomputed from the run's data now."""
        run = self._diagnostic_run(scope, scenario_id, run_id)
        checked: list[tuple[DiagnosticFinding, list[CheckedLine]]] = []
        for finding in self.findings(scope, scenario_id=scenario_id, run_id=run_id):
            if finding.run_digest != run.run.canonical_digest:
                raise refused("run_data", f"finding {finding.finding_id} was made from another run result")
            checked.append((finding, self._recompute(run, finding)))
        return run, checked

    def report(self, scope: SfxScope, *, scenario_id: str, run_id: str) -> DiagnosticFindingsReport:
        """Recompute every finding now; one that no longer holds refuses the report."""
        run, checked = self.checked(scope, scenario_id=scenario_id, run_id=run_id)
        findings = tuple(finding for finding, _ in checked)
        lines, totals = count_once(checked)
        return DiagnosticFindingsReport.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            scenario_id=scenario_id,
            run_id=run_id,
            environment_class=run.run.environment_class or "LAB",
            proof_level="TECHNICAL",
            evidence_refs=(f"sfx-record:{run.run.SCHEMA_ID}:{run.run.canonical_digest}",),
            findings=tuple(
                ReportedFinding(
                    finding_id=item.finding_id,
                    finding_digest=item.canonical_digest,
                    standing=item.standing,
                    statement=item.statement,
                    confidence=item.confidence,
                    owner=item.owner,
                )
                for item in findings
            ),
            lines=lines,
            totals=totals,
            statement=NOT_A_VALUE_CLAIM,
        )

    def _diagnostic_run(self, scope: SfxScope, scenario_id: str, run_id: str) -> SandboxRunRecord:
        run = RecordedSandboxRuns(self._records).get(scope, scenario_id, run_id)
        if run is None:
            raise refused("no_run", f"scenario {scenario_id} has no recorded run {run_id}; run the diagnostic first")
        ref = run.run.test_plan_ref
        plan = self._records.get(scope, ref.artifact_id, ref.version, ScenarioTestPlan)
        if plan is None or plan.canonical_digest != ref.canonical_digest or plan.scenario_type != "diagnostic":
            raise refused("not_diagnostic", f"run {run_id} is not a run of a diagnostic scenario; only that one finds")
        if run.run.code_verdict != "PASSED":
            raise refused("run_not_passed", f"run {run_id} ended {run.run.code_verdict}; findings need a passed run")
        return run

    def _require_same_layouts(self, scope: SfxScope, finding: DiagnosticFinding) -> None:
        """One reading of a source per run, or the same loss could be given two identities."""
        stated = {layout.source: layout for layout in finding.layouts}
        for other in self.findings(scope, scenario_id=finding.scenario_id, run_id=finding.run_id):
            if other.finding_id == finding.finding_id:
                continue
            for layout in other.layouts:
                if stated.get(layout.source, layout) != layout:
                    raise refused(
                        "layout_conflict",
                        f"source {layout.source!r} is read differently than in finding {other.finding_id}; use one",
                    )

    def _recompute(self, run: SandboxRunRecord, finding: DiagnosticFinding) -> list[CheckedLine]:
        data = read_run_data(self._inputs, run.run, finding.layouts)
        for ref in finding.record_refs:
            data.find(ref)
        if finding.loss is None:
            return []
        lines = check_lines(data, finding.record_refs, finding.loss.lines, finding.loss.currency)
        computed = exact_sum(lines)
        if computed != Decimal(finding.loss.amount):
            raise refused(
                "amount_mismatch",
                f"finding {finding.finding_id} states {finding.loss.amount} {finding.loss.currency} and the records "
                f"give {format(computed, 'f')}; correct the calculation or the amount",
            )
        return lines
