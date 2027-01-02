# © Artur Czarnecki. All rights reserved.

"""Per-run selection report and its durable store (AHS-W3-04; PS 30.10, 30.11).

The report lists the baseline and every candidate with its outcome and reason, keeps rejected
candidates and the reasons they were rejected for, and carries the negative and adversarial
scenario results of every arm. It is sealed by a digest: a stored report that no longer matches
its digest is refused on read. A report is evidence for governance and grants nothing.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections import OrderedDict
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
    EvalDataset,
    EvalRun,
    EvalThresholds,
    EvaluatorKind,
    EvaluatorOutcomeStatus,
)
from intergrax.runtime.adaptive.agent_design_search.archive import purge_selects
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import (
    ArmAssessment,
    ArmStatus,
    SelectionDecision,
    SelectionDecisionKind,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    SearchSelectionOutcome,
    adas_golden_floor,
    adas_ordinary_golden_ids,
)
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAuthorization,
    require_run_purge_authorization,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence
from intergrax.runtime.adaptive.agent_design_search.pairwise_comparison import PairwiseVerdict
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessFinding

SCENARIO_CLASSES = ("negative", "adversarial")


class ReportOutcome(StrEnum):
    BASELINE_RETAINED = "baseline_retained"
    BASELINE_NOT_JUDGED = "baseline_not_judged"
    SELECTED = "selected"
    NOT_IMPROVED = "not_improved"
    OUTRANKED = "outranked"
    MANDATORY_FAILURE = "mandatory_failure"
    ROBUSTNESS_REJECTED = "robustness_rejected"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NOT_EVALUATED = "not_evaluated"


class ScenarioClassResult(BaseModel):
    """Rule verdicts of one scenario class. ``undetermined`` covers scenarios without a rule verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_class: str
    scenarios: int
    passed: int
    failed: int
    undetermined: int


class ReportEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    arm_id: str
    role: str
    outcome: ReportOutcome
    reasons: tuple[str, ...]
    findings: tuple[RobustnessFinding, ...] = ()
    scenario_results: tuple[ScenarioClassResult, ...]


class SelectionReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    authorizes_promotion: bool = False
    basis: Literal["w1_comparison", "w3_selection"] = "w3_selection"
    search_outcome: SearchSelectionOutcome
    # "completed", or the failure that ended the search after the comparison (rejected candidates are kept).
    run_status: str = "completed"
    tenant_id: str
    workspace_id: str
    search_run_id: str
    dataset_digest: str
    decision_kind: SelectionDecisionKind
    decision_reason: str
    decision_digest: str
    selected_arm_id: str | None
    entries: tuple[ReportEntry, ...]
    report_digest: str

    @model_validator(mode="after")
    def _sealed(self) -> SelectionReport:
        if self.authorizes_promotion:
            raise ValueError("a selection report grants nothing")
        if self.report_digest != _digest(self):
            raise EvalContractError("selection report does not match its digest")
        return self


def _digest(report: BaseModel | dict[str, Any]) -> str:
    payload = report.model_dump(mode="json") if isinstance(report, BaseModel) else dict(report)
    payload.pop("report_digest", None)
    # Added later: absent keeps the digest of records sealed without it.
    if payload.get("economics") is None:
        payload.pop("economics", None)
    if not payload.get("pairwise"):
        payload.pop("pairwise", None)
    return stable_payload_hash(payload)


def with_run_status(report: SelectionReport, run_status: str) -> SelectionReport:
    """The same report, re-sealed with the status the search ended in."""
    fields = report.model_dump(exclude={"report_digest"})
    fields["run_status"] = run_status
    fields["entries"] = report.entries
    unsealed = SelectionReport.model_construct(report_digest="", **fields)
    return SelectionReport(report_digest=_digest(unsealed), **fields)


def _class_results(dataset: EvalDataset, run: EvalRun) -> tuple[ScenarioClassResult, ...]:
    by_scenario: dict[str, list[EvaluatorOutcomeStatus]] = {}
    for outcome in run.outcomes:
        if outcome.kind is not EvaluatorKind.MODEL_ASSISTED:
            by_scenario.setdefault(outcome.scenario_id, []).append(outcome.status)
    results: list[ScenarioClassResult] = []
    for name in SCENARIO_CLASSES:
        ids = [s.scenario_id for s in dataset.scenarios if name in s.risk_tags]
        failed = sum(EvaluatorOutcomeStatus.FAILED in by_scenario.get(i, ()) for i in ids)
        passed = sum(
            bool(by_scenario.get(i)) and all(s is EvaluatorOutcomeStatus.PASSED for s in by_scenario[i]) for i in ids
        )
        results.append(
            ScenarioClassResult(
                scenario_class=name,
                scenarios=len(ids),
                passed=passed,
                failed=failed,
                undetermined=len(ids) - passed - failed,
            )
        )
    return tuple(results)


def _candidate_entry(
    item: ArmAssessment, decision: SelectionDecision, results: tuple[ScenarioClassResult, ...]
) -> ReportEntry:
    reasons: tuple[str, ...]
    if decision.selected_arm_id == item.arm_id:
        outcome, reasons = ReportOutcome.SELECTED, (decision.reason,)
    elif item.status is ArmStatus.MANDATORY_FAILURE:
        outcome, reasons = ReportOutcome.MANDATORY_FAILURE, item.scorecard.mandatory_failures
    elif item.status is ArmStatus.ROBUSTNESS_REJECTED:
        outcome = ReportOutcome.ROBUSTNESS_REJECTED
        reasons = tuple(f.reason for f in item.findings)
    elif item.status is ArmStatus.INSUFFICIENT_EVIDENCE:
        outcome = ReportOutcome.INSUFFICIENT_EVIDENCE
        reasons = (*item.scorecard.evidence_gaps, *(f.reason for f in item.findings))
    elif decision.selected_arm_id is not None:
        outcome, reasons = ReportOutcome.OUTRANKED, ("outranked_by_selected_candidate",)
    else:
        outcome, reasons = ReportOutcome.NOT_IMPROVED, ("no_improvement_on_baseline",)
    return ReportEntry(
        arm_id=item.arm_id,
        role="candidate",
        outcome=outcome,
        reasons=reasons,
        findings=item.findings,
        scenario_results=results,
    )


def build_selection_report(
    *,
    search_run_id: str,
    workspace_id: str,
    decision: SelectionDecision,
    dataset: EvalDataset,
    baseline: ArmEvidence,
    candidates: tuple[ArmEvidence, ...],
    search_outcome: SearchSelectionOutcome | None = None,
) -> SelectionReport:
    """Report of one search: every arm, in a fixed order, with outcome, reasons and scenario results."""
    runs = {arm.arm_id: arm.run for arm in (baseline, *candidates)}
    base = decision.baseline
    if base.status is not ArmStatus.ACCEPTABLE:
        base_outcome = ReportOutcome.BASELINE_NOT_JUDGED
        base_reasons = (*base.scorecard.mandatory_failures, *base.scorecard.evidence_gaps)
    else:
        base_outcome = (
            ReportOutcome.BASELINE_RETAINED if decision.selected_arm_id is None else ReportOutcome.NOT_IMPROVED
        )
        base_reasons = (decision.reason,) if decision.selected_arm_id is None else ("replaced_by_selected_candidate",)
    entries = [
        ReportEntry(
            arm_id=base.arm_id,
            role="baseline",
            outcome=base_outcome,
            reasons=base_reasons,
            scenario_results=_class_results(dataset, runs[base.arm_id]),
        )
    ]
    # Candidates are ordered by arm id, so the report does not depend on the order they were given in.
    for item in sorted(decision.candidates, key=lambda c: c.arm_id):
        entries.append(_candidate_entry(item, decision, _class_results(dataset, runs[item.arm_id])))
    fields: dict[str, Any] = {
        "basis": "w3_selection",
        "search_outcome": decision.search_outcome if search_outcome is None else search_outcome,
        "tenant_id": decision.tenant_id,
        "workspace_id": workspace_id,
        "search_run_id": search_run_id,
        "dataset_digest": decision.dataset_digest,
        "decision_kind": decision.kind,
        "decision_reason": decision.reason,
        "decision_digest": decision.decision_digest,
        "selected_arm_id": decision.selected_arm_id,
        "entries": tuple(entries),
    }
    unsealed = SelectionReport.model_construct(report_digest="", **fields)
    return SelectionReport(report_digest=_digest(unsealed), **fields)


_W1_KIND = {
    SearchSelectionOutcome.SELECT_CANDIDATE: SelectionDecisionKind.SELECT_CANDIDATE,
    SearchSelectionOutcome.RETAIN_BASELINE: SelectionDecisionKind.RETAIN_BASELINE,
    SearchSelectionOutcome.ABSTAIN: SelectionDecisionKind.INSUFFICIENT_EVIDENCE,
}


def disqualifying_verdicts(
    dataset: EvalDataset, run: EvalRun, thresholds: EvalThresholds | None = None
) -> tuple[str, ...]:
    """Failed rule or human verdicts that bar an arm from selection; a model-assisted one is advisory.

    Below a golden floor of 1.0 a failed deterministic rule on an ordinary golden scenario does not
    bar the arm: the evaluator's verdict already applies the floor. Everything else always does.
    """
    tolerated = adas_ordinary_golden_ids(dataset) if adas_golden_floor(thresholds) < 1.0 else frozenset()
    return tuple(
        sorted(
            f"verdict_failed:{item.kind.value}:{item.evaluator_id}:{item.scenario_id}"
            for item in run.outcomes
            if item.status is EvaluatorOutcomeStatus.FAILED
            and item.kind is not EvaluatorKind.MODEL_ASSISTED
            and not (item.kind is EvaluatorKind.DETERMINISTIC and item.scenario_id in tolerated)
        )
    )


def build_w1_selection_report(
    *,
    search_run_id: str,
    tenant_id: str,
    workspace_id: str,
    dataset: EvalDataset,
    baseline_id: str,
    candidate_id: str,
    baseline_run: EvalRun,
    candidate_run: EvalRun,
    outcome: SearchSelectionOutcome,
    thresholds: EvalThresholds | None = None,
) -> SelectionReport:
    """Report of a search without W3 selection settings: the W1 comparison outcome, per arm, with reasons."""
    reason = f"w1_comparison:{outcome.value}"
    selected = outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    candidate_failures = disqualifying_verdicts(dataset, candidate_run, thresholds)
    if selected:
        candidate_outcome, candidate_reasons = ReportOutcome.SELECTED, (reason,)
    elif candidate_failures:
        candidate_outcome, candidate_reasons = ReportOutcome.MANDATORY_FAILURE, candidate_failures
    elif outcome is SearchSelectionOutcome.ABSTAIN:
        candidate_outcome, candidate_reasons = ReportOutcome.INSUFFICIENT_EVIDENCE, (reason,)
    else:
        candidate_outcome, candidate_reasons = ReportOutcome.NOT_IMPROVED, (reason,)
    entries = (
        ReportEntry(
            arm_id=baseline_id,
            role="baseline",
            outcome=ReportOutcome.NOT_IMPROVED if selected else ReportOutcome.BASELINE_RETAINED,
            reasons=("replaced_by_selected_candidate",) if selected else (reason,),
            scenario_results=_class_results(dataset, baseline_run),
        ),
        ReportEntry(
            arm_id=candidate_id,
            role="candidate",
            outcome=candidate_outcome,
            reasons=candidate_reasons,
            scenario_results=_class_results(dataset, candidate_run),
        ),
    )
    fields: dict[str, Any] = {
        "basis": "w1_comparison",
        "search_outcome": outcome,
        "tenant_id": tenant_id,
        "workspace_id": workspace_id,
        "search_run_id": search_run_id,
        "dataset_digest": dataset.content_digest,
        "decision_kind": _W1_KIND[outcome],
        "decision_reason": reason,
        "decision_digest": stable_payload_hash(
            {
                "basis": "w1_comparison",
                "outcome": outcome.value,
                "baseline_result_digest": baseline_run.result_digest,
                "candidate_result_digest": candidate_run.result_digest,
            }
        ),
        "selected_arm_id": candidate_id if selected else None,
        "entries": entries,
    }
    unsealed = SelectionReport.model_construct(report_digest="", **fields)
    return SelectionReport(report_digest=_digest(unsealed), **fields)


SCHEMA_SEARCH_RUN_REPORT_V1 = "adas_search_run_report.v1"


class RunReportEntry(ReportEntry):
    """One arm of a search run. A candidate that was never evaluated has no scenario results."""

    composite: bool = False
    comparison_outcome: SearchSelectionOutcome | None = None
    utility_delta: float | None = None


class RunEconomicsSummary(BaseModel):
    """What the economic evaluation of the selected arm concluded (W5-05)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    conclusion: str
    quality_conclusion: str
    cost_conclusion: str
    paired_tasks: int | None = None


class PairwiseReportEntry(BaseModel):
    """Advisory blinded comparison of one candidate with the baseline (W3-02)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arm_id: str
    # The blinded label the candidate carried, so a winner label can be read back.
    candidate_label: str | None = None
    verdict: PairwiseVerdict


class SearchRunReport(BaseModel):
    """Report of one search run over N candidates, scoped to tenant and workspace and sealed by digest.

    The single-candidate ``SelectionReport`` stays as it is and stays readable; this is a new record.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    authorizes_promotion: bool = False
    basis: Literal["canonical_comparison", "w3_selection"]
    tenant_id: str
    workspace_id: str
    search_run_id: str
    objective_id: str
    run_status: str = "completed"
    search_note: str = ""
    dataset_digest: str
    # Thresholds and partition identity the robustness checks ran under; None means they did not run.
    robustness: dict[str, Any] | None = None
    search_outcome: SearchSelectionOutcome
    decision_kind: SelectionDecisionKind
    decision_reason: str
    decision_digest: str
    selected_arm_id: str | None
    entries: tuple[RunReportEntry, ...]
    economics: RunEconomicsSummary | None = None
    pairwise: tuple[PairwiseReportEntry, ...] = ()
    report_digest: str

    @model_validator(mode="after")
    def _sealed(self) -> SearchRunReport:
        if self.authorizes_promotion:
            raise ValueError("a selection report grants nothing")
        if self.report_digest != _digest(self):
            raise EvalContractError("search run report does not match its digest")
        return self


def seal_search_run_report(**fields: Any) -> SearchRunReport:
    """Build a report from every field but the digest."""
    unsealed = SearchRunReport.model_construct(report_digest="", **fields)
    return SearchRunReport(report_digest=_digest(unsealed), **fields)


def with_search_run_status(report: SearchRunReport, run_status: str) -> SearchRunReport:
    """The same report, re-sealed with the status the search ended in."""
    fields = {name: getattr(report, name) for name in SearchRunReport.model_fields if name != "report_digest"}
    fields["run_status"] = run_status
    return seal_search_run_report(**fields)


def with_search_run_economics(report: SearchRunReport, economics: RunEconomicsSummary | None) -> SearchRunReport:
    """The same report, re-sealed with the economic conclusions of the selected arm."""
    fields = {name: getattr(report, name) for name in SearchRunReport.model_fields if name != "report_digest"}
    fields["economics"] = economics
    return seal_search_run_report(**fields)


def with_search_run_pairwise(report: SearchRunReport, pairwise: tuple[PairwiseReportEntry, ...]) -> SearchRunReport:
    """The same report, re-sealed with the advisory comparisons; the decision is untouched."""
    fields = {name: getattr(report, name) for name in SearchRunReport.model_fields if name != "report_digest"}
    fields["pairwise"] = pairwise
    return seal_search_run_report(**fields)


def with_search_run_winner(report: SearchRunReport, arm_id: str, *, reason: str, loser_reason: str) -> SearchRunReport:
    """The same report with another of the equally good candidates selected, re-sealed."""
    previous = report.selected_arm_id
    entries: list[RunReportEntry] = []
    for entry in report.entries:
        if entry.arm_id == arm_id:
            entry = entry.model_copy(update={"outcome": ReportOutcome.SELECTED, "reasons": (reason,)})
        elif entry.arm_id == previous:
            entry = entry.model_copy(update={"outcome": ReportOutcome.OUTRANKED, "reasons": (loser_reason,)})
        entries.append(entry)
    fields = {name: getattr(report, name) for name in SearchRunReport.model_fields if name != "report_digest"}
    fields["selected_arm_id"] = arm_id
    fields["entries"] = tuple(entries)
    fields["decision_digest"] = stable_payload_hash(
        {"basis": reason, "decision_digest": report.decision_digest, "selected": arm_id}
    )
    return seal_search_run_report(**fields)


def scenario_class_results(dataset: EvalDataset, run: EvalRun) -> tuple[ScenarioClassResult, ...]:
    """Negative and adversarial rule verdicts of one arm (PS 30.5)."""
    return _class_results(dataset, run)


def _encode_run_report(report: SearchRunReport) -> str:
    return json.dumps(
        {"schema_version": SCHEMA_SEARCH_RUN_REPORT_V1, **report.model_dump(mode="json")},
        sort_keys=True,
        allow_nan=False,
    )


def _decode_run_report(payload: str) -> SearchRunReport:
    data = json.loads(payload)
    if not isinstance(data, dict) or data.pop("schema_version", None) != SCHEMA_SEARCH_RUN_REPORT_V1:
        raise SelectionReportSchemaError(
            f"unsupported search run report schema; expected {SCHEMA_SEARCH_RUN_REPORT_V1!r}"
        )
    try:
        return SearchRunReport.model_validate(data)
    except ValidationError as invalid:
        raise EvalContractError("stored search run report does not pass validation") from invalid


_DIFFERENT_RUN_REPORT = "a different search run report is already stored for this search run"


SCHEMA_SELECTION_REPORT_V1 = "adas_selection_report.v1"


class SelectionReportSchemaError(EvalContractError):
    """A stored selection report carries a schema version this build does not read."""


def _encode_report(report: SelectionReport) -> str:
    """Stored form: the sealed report body plus the ``schema_version`` key (as in the other durable stores)."""
    return json.dumps(
        {"schema_version": SCHEMA_SELECTION_REPORT_V1, **report.model_dump(mode="json")},
        sort_keys=True,
        allow_nan=False,
    )


def _stored_body(payload: str) -> dict[str, Any]:
    """The report body of a stored payload; an unknown version is refused (fail closed).

    A payload with no ``schema_version`` key is a row written before versioning: it is read as the
    unversioned body and must still pass the model validation and its report digest. It is never rewritten.
    """
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise SelectionReportSchemaError("stored selection report is not a JSON object")
    if "schema_version" not in data:
        return data
    version = data.pop("schema_version")
    if version != SCHEMA_SELECTION_REPORT_V1:
        raise SelectionReportSchemaError(
            f"unsupported selection report schema version {version!r}; expected {SCHEMA_SELECTION_REPORT_V1!r}"
        )
    return data


def _decode_report(payload: str) -> SelectionReport:
    return SelectionReport.model_validate(_stored_body(payload))


def _same_report(stored: str, report: SelectionReport) -> bool:
    return _stored_body(stored) == report.model_dump(mode="json")


class SelectionReportStore(Protocol):
    """Where per-run reports are persisted and read back. ``is_durable`` says they survive a restart."""

    @property
    def is_durable(self) -> bool: ...

    def put(self, report: SelectionReport) -> None: ...

    def get(self, tenant_id: str, workspace_id: str, search_run_id: str) -> SelectionReport | None: ...

    def sink(self, search_run_id: str, report: SelectionReport) -> None: ...

    def put_run(self, report: SearchRunReport) -> None: ...

    def get_run(self, tenant_id: str, workspace_id: str, search_run_id: str) -> SearchRunReport | None: ...


class InMemorySelectionReportStore:
    """Volatile, bounded store for tests and LAB: write-once and tenant-scoped, lost with the process.

    Production mode refuses it (``ensure_report_store_durable``); the oldest report is dropped at the bound.
    """

    is_durable = False

    def __init__(self, max_reports: int = 256) -> None:
        if max_reports < 1:
            raise ValueError("max_reports must be positive")
        self._max = max_reports
        self._reports: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._run_reports: OrderedDict[tuple[str, str, str], str] = OrderedDict()

    def put_run(self, report: SearchRunReport) -> None:
        key = (report.tenant_id, report.workspace_id, report.search_run_id)
        if key not in self._run_reports:
            self._run_reports[key] = _encode_run_report(report)
            while len(self._run_reports) > self._max:
                self._run_reports.popitem(last=False)
        elif _decode_run_report(self._run_reports[key]) != report:
            raise ValueError(_DIFFERENT_RUN_REPORT)

    def get_run(self, tenant_id: str, workspace_id: str, search_run_id: str) -> SearchRunReport | None:
        payload = self._run_reports.get((tenant_id, workspace_id, search_run_id))
        return None if payload is None else _decode_run_report(payload)

    def purge_scope(
        self,
        tenant_id: str,
        workspace_id: str,
        *,
        authorization: AdasDataAuthorization,
        held_search_run_ids: frozenset[str] = frozenset(),
        only_search_run_ids: frozenset[str] | None = None,
    ) -> int:
        """Remove the reports of one scope, held runs excepted; ``only`` limits it to those runs."""
        _require_purge_scope(tenant_id, workspace_id)
        require_run_purge_authorization(
            authorization,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            only_search_run_ids=only_search_run_ids,
        )
        removed = 0
        for store in (self._reports, self._run_reports):
            selected = [
                k
                for k in store
                if k[:2] == (tenant_id, workspace_id) and purge_selects(k[2], held_search_run_ids, only_search_run_ids)
            ]
            for key in selected:
                del store[key]
                removed += 1
        return removed

    def put(self, report: SelectionReport) -> None:
        key = (report.tenant_id, report.workspace_id, report.search_run_id)
        if key not in self._reports:
            self._reports[key] = _encode_report(report)
            while len(self._reports) > self._max:
                self._reports.popitem(last=False)
        elif not _same_report(self._reports[key], report):
            raise ValueError("a different selection report is already stored for this search run")

    def get(self, tenant_id: str, workspace_id: str, search_run_id: str) -> SelectionReport | None:
        payload = self._reports.get((tenant_id, workspace_id, search_run_id))
        return None if payload is None else _decode_report(payload)

    def sink(self, search_run_id: str, report: SelectionReport) -> None:
        if report.search_run_id != search_run_id:
            raise ValueError("report belongs to another search run")
        self.put(report)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS adas_selection_reports (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, search_run_id)
);
CREATE TABLE IF NOT EXISTS adas_search_run_reports (
    tenant_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    search_run_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, workspace_id, search_run_id)
);
"""


def _require_purge_scope(tenant_id: str, workspace_id: str) -> None:
    if not tenant_id.strip() or not workspace_id.strip():
        raise ValueError("a purge needs a tenant and a workspace")


def _bind_workspace_column(conn: sqlite3.Connection) -> None:
    """Migrate the tenant-only table. Its rows name no workspace, so they are kept under '' and never served."""

    def unbound() -> bool:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(adas_selection_reports)")]
        return bool(columns) and "workspace_id" not in columns

    if not unbound():
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        if unbound():  # another process may have migrated while this one waited for the lock
            conn.execute("ALTER TABLE adas_selection_reports RENAME TO adas_selection_reports_unbound")
            conn.execute(
                "CREATE TABLE adas_selection_reports (tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, "
                "search_run_id TEXT NOT NULL, payload TEXT NOT NULL, "
                "PRIMARY KEY (tenant_id, workspace_id, search_run_id))"
            )
            conn.execute(
                "INSERT INTO adas_selection_reports "
                "SELECT tenant_id, '', search_run_id, payload FROM adas_selection_reports_unbound"
            )
            conn.execute("DROP TABLE adas_selection_reports_unbound")
        conn.execute("COMMIT")
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")


class SQLiteSelectionReportStore:
    """Restart-safe, tenant- and workspace-scoped, write-once store of per-run selection reports."""

    is_durable = True

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, isolation_level=None)
        _bind_workspace_column(conn)
        conn.executescript(_SCHEMA)
        return conn

    def purge_scope(
        self,
        tenant_id: str,
        workspace_id: str,
        *,
        authorization: AdasDataAuthorization,
        held_search_run_ids: frozenset[str] = frozenset(),
        only_search_run_ids: frozenset[str] | None = None,
    ) -> int:
        """Remove the reports of one scope, held runs excepted; ``only`` limits it to those runs."""
        _require_purge_scope(tenant_id, workspace_id)
        require_run_purge_authorization(
            authorization,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            only_search_run_ids=only_search_run_ids,
        )
        conn = self._connect()
        removed = 0
        try:
            conn.execute("PRAGMA secure_delete = ON")
            conn.execute("BEGIN IMMEDIATE")
            for table in ("adas_selection_reports", "adas_search_run_reports"):
                run_ids = conn.execute(
                    f"SELECT search_run_id FROM {table} WHERE tenant_id = ? AND workspace_id = ?",
                    (tenant_id, workspace_id),
                ).fetchall()
                for (run_id,) in run_ids:
                    if not purge_selects(run_id, held_search_run_ids, only_search_run_ids):
                        continue
                    conn.execute(
                        f"DELETE FROM {table} WHERE tenant_id = ? AND workspace_id = ? AND search_run_id = ?",
                        (tenant_id, workspace_id, run_id),
                    )
                    removed += 1
            conn.execute("COMMIT")
        finally:
            conn.close()
        return removed

    def put(self, report: SelectionReport) -> None:
        payload = _encode_report(report)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            key = (report.tenant_id, report.workspace_id, report.search_run_id)
            row = conn.execute(
                "SELECT payload FROM adas_selection_reports "
                "WHERE tenant_id = ? AND workspace_id = ? AND search_run_id = ?",
                key,
            ).fetchone()
            if row is None:
                conn.execute("INSERT INTO adas_selection_reports VALUES (?, ?, ?, ?)", (*key, payload))
            elif not _same_report(row[0], report):
                conn.execute("ROLLBACK")
                raise ValueError("a different selection report is already stored for this search run")
            if conn.in_transaction:
                conn.execute("COMMIT")
        finally:
            conn.close()

    def get(self, tenant_id: str, workspace_id: str, search_run_id: str) -> SelectionReport | None:
        """The stored report; a tampered row fails its digest check instead of being returned."""
        if not workspace_id.strip():
            return None
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload FROM adas_selection_reports "
                "WHERE tenant_id = ? AND workspace_id = ? AND search_run_id = ?",
                (tenant_id, workspace_id, search_run_id),
            ).fetchone()
        finally:
            conn.close()
        return None if row is None else _decode_report(row[0])

    def put_run(self, report: SearchRunReport) -> None:
        key = (report.tenant_id, report.workspace_id, report.search_run_id)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT payload FROM adas_search_run_reports "
                "WHERE tenant_id = ? AND workspace_id = ? AND search_run_id = ?",
                key,
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO adas_search_run_reports VALUES (?, ?, ?, ?)", (*key, _encode_run_report(report))
                )
            elif _decode_run_report(row[0]) != report:
                raise ValueError(_DIFFERENT_RUN_REPORT)
            conn.execute("COMMIT")
        finally:
            # Closing with an open transaction rolls it back.
            conn.close()

    def get_run(self, tenant_id: str, workspace_id: str, search_run_id: str) -> SearchRunReport | None:
        """The stored report of this tenant and workspace; a tampered row is refused."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload FROM adas_search_run_reports "
                "WHERE tenant_id = ? AND workspace_id = ? AND search_run_id = ?",
                (tenant_id, workspace_id, search_run_id),
            ).fetchone()
        finally:
            conn.close()
        return None if row is None else _decode_run_report(row[0])

    def sink(self, search_run_id: str, report: SelectionReport) -> None:
        """``AdasSelectionSettings.report_sink`` shape."""
        if report.search_run_id != search_run_id:
            raise ValueError("report belongs to another search run")
        self.put(report)


ENV_SELECTION_REPORT_DB = "INTERGRAX_SELECTION_REPORT_DB"
DURABLE_REPORT_STORE_REQUIRED_MSG = (
    "durable selection report store required in production mode: set INTERGRAX_SELECTION_REPORT_DB "
    "(or INTERGRAX_AGGREGATE_ACCOUNTING_DB) to a SQLite file path or inject a durable report store"
)
_LOGGER = logging.getLogger(__name__)


class DurableReportStoreRequired(EvalContractError):
    """Production mode has no durable selection report store; nothing was composed."""


def ensure_report_store_durable(store: SelectionReportStore, *, production_mode: bool) -> None:
    """Refuse a volatile report store in production mode (PS 30.11: retrievable after restart)."""
    if production_mode and not store.is_durable:
        raise DurableReportStoreRequired(DURABLE_REPORT_STORE_REQUIRED_MSG)


def build_report_store_from_environment(
    *, environ: Mapping[str, str] | None = None, production_mode: bool = True
) -> SelectionReportStore:
    """SQLite store at the configured report DB, else at the aggregate accounting DB, else volatile (LAB only)."""
    env = os.environ if environ is None else environ
    for name in (ENV_SELECTION_REPORT_DB, "INTERGRAX_AGGREGATE_ACCOUNTING_DB"):
        path = env.get(name, "").strip()
        if path:
            return SQLiteSelectionReportStore(Path(path))
    if production_mode:
        raise DurableReportStoreRequired(DURABLE_REPORT_STORE_REQUIRED_MSG)
    _LOGGER.warning("no selection report DB is configured: reports are in memory (non-production only)")
    return InMemorySelectionReportStore()
