# © Artur Czarnecki. All rights reserved.

"""AHS-W8-04: the report of a scenario run, read back from the stores the run wrote.

Every stage and every state is read from the store that owns it. A missing or unreadable record
makes its own entry ``not_reached``; it is never filled in from a neighbouring record.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from intergrax.contracts.evaluation_contracts import EvalRevisionRef, EvalRun, EvalScenario, EvalSubjectOutput
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.eval.evaluators import (
    CitationEvaluator,
    EvaluatorRegistry,
    ExactMatchEvaluator,
    ToolUseEvaluator,
)
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.memory.contracts.trusted_experience import (
    ExperienceMemoryError,
    ExperienceRetrievalQuery,
    ExperienceScope,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    evidence_bundle_id_for_candidate,
)
from intergrax.runtime.adaptive.agent_design_search.events import AgentDesignEvent
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    ExperienceError,
    derive_experience_reference,
)
from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import (
    build_lab_experience_service,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_approvals import approval_reference_id
from intergrax.runtime.adaptive.agent_design_search.promotion_composition import (
    AdasPromotionComposition,
    AdasPromotionStores,
    compose_lab_adas_promotion,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import SQLitePromotionOperationJournal
from intergrax.runtime.adaptive.agent_design_search.promotion_owner_adapters import OwnerPromotionEvidence
from intergrax.runtime.adaptive.agent_design_search.promotion_shadow import AdasShadowEvidence
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import AdasStage
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageRecord,
    AdasStageStatus,
    SQLiteAdasStageRecordStore,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import SQLiteW2Store
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.control_plane_governance import DirectAhiTenantScopeResolver
from intergrax.runtime.adaptive.profile_mutation_store import SQLiteAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import SQLiteProfileActivePointerStore
from intergrax.runtime.adaptive.profile_version_store import SQLiteProfileVersionStore
from intergrax.runtime.adaptive.signal_store import SQLiteSignalStore
from intergrax.runtime.governance.contracts.stage_approval import (
    StageApprovalRefusedError,
    StageApprovalScope,
    StageApprovalStage,
)
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.governance.sqlite_stage_approval_store import SQLiteStageApprovalStore
from scripts.qualification.ahe_w7.campaign import Configuration, TaskOutcome
from scripts.qualification.ahe_w7.campaign_journal import CampaignJournal
from scripts.qualification.ahe_w7.dossier import gain_claimed, paired_gain
from scripts.qualification.ahe_w7.evidence import EvidenceClass, SpendKind
from scripts.qualification.ahe_w7.lab_host import TASK_CLASS, USER_ID, WORKSPACE_ID, LabSafetyEvaluator
from scripts.qualification.ahe_w7.protocol import Arm, Thresholds, task_class
from scripts.qualification.ahe_w8.reference_scenario import TENANT, reference_datasets
from scripts.qualification.ahe_w8.scenario_report import (
    STATE_NAMES,
    ActivePointerReading,
    Benefit,
    BenefitVerdict,
    Entry,
    EntryStatus,
    Proposal,
    ScenarioReport,
    Spending,
)

JOURNAL_FILE = "scenario-journal.jsonl"
REPORT_FILE = "report.json"
APPROVAL_REFERENCE_FILE = "approval.ref"
BENEFIT_ARMS = (Arm.BASELINE, Arm.ADAPTIVE_EXPERIENCE)
POINTER_MOVED = "the active pointer moved during the run"


class ScenarioRefused(RuntimeError):
    """The run or the approval does not start; carries every reason."""

    def __init__(self, reasons: Sequence[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = tuple(reasons)


class _NoPromotion:
    """Control-plane policy of the runner: it denies every mutation, so nothing can be activated."""

    def evaluate(self, request: object) -> PolicyDecision:
        return PolicyDecision(
            action=PolicyAction.DENY, reason="the scenario runner activates nothing", policy_rule_id="ahe-w8-04"
        )


class _DroppedEvents:
    def emit(self, event: AgentDesignEvent) -> None:
        """Proposal preparation publishes no operation; there is no consumer of events here."""


def pointer_store(out: Path) -> SQLiteProfileActivePointerStore:
    return SQLiteProfileActivePointerStore(out / "production" / "profiles.db")


def active_version(out: Path) -> str | None:
    pointer = pointer_store(out).get_pointer(
        tenant_id=TENANT, task_class=TASK_CLASS, artifact_type=ProfileArtifactType.ORCHESTRATION
    )
    return None if pointer is None else pointer.active_version_id


def promotion_composition(
    out: Path, archive_path: Path, clock: Callable[[], datetime] = lambda: datetime.now(UTC)
) -> AdasPromotionComposition:
    """The product LAB promotion composition over the run's own stores."""
    production = out / "production"
    archive = SQLiteAgentDesignArchive(archive_path)
    evidence = AdasShadowEvidence(archive, SQLitePromotionOperationJournal(production / "journal.db"))
    return compose_lab_adas_promotion(
        stores=AdasPromotionStores(
            archive=archive,
            profile_versions=SQLiteProfileVersionStore(production / "profiles.db"),
            active_pointers=pointer_store(out),
            profile_mutations=SQLiteAdaptiveProfileMutationStore(production / "profiles.db"),
            signals=SQLiteSignalStore(production / "signals.db"),
            journal_path=production / "journal.db",
            registrations_path=production / "registrations.db",
            stage_approvals_path=production / "stage_approvals.db",
        ),
        control_plane=ControlPlaneMutationAuthorizationBoundary(evaluator=_NoPromotion()),
        tenant_resolver=DirectAhiTenantScopeResolver(),
        events=_DroppedEvents(),
        evidence=OwnerPromotionEvidence(evaluation=evidence, execution=evidence),
        rollback_window=timedelta(hours=1),
        clock=clock,
    )


def approval_scope_of(proposal: Proposal) -> StageApprovalScope:
    return StageApprovalScope(
        tenant_id=TENANT,
        workspace_id=WORKSPACE_ID,
        artifact_id=proposal.approval_artifact_id,
        version_id=proposal.target_version_id,
        stage=StageApprovalStage.SHADOW,
    )


def _missing(name: str, detail: str, status: EntryStatus = EntryStatus.NOT_REACHED) -> Entry:
    return Entry(name=name, status=status, detail=detail)


def _recorded(name: str, record: str, detail: str = "") -> Entry:
    return Entry(name=name, status=EntryStatus.RECORDED, record=record, detail=detail)


class MeasuredSearch:
    """The measured search of a run, addressed through the journal; absent when none finished."""

    def __init__(self, out: Path, journal: CampaignJournal, kind: SpendKind) -> None:
        sealed = journal.first("search_sealed", kind.value)
        self.name = ""
        self.run_id = ""
        self.stop_reason = ""
        self.state = out
        self.experience = out
        if sealed is not None:
            self.name = f"{kind.value}-{sealed.payload['attempt']}"
            outcome = sealed.payload["outcome"]
            assert isinstance(outcome, dict)
            self.run_id = str(outcome["trace_ref"])
            self.stop_reason = str(outcome["stop_reason"])
            self.state = out / "units" / self.name
            self.experience = out / "experience" / self.name

    def stages(self) -> tuple[AdasStageRecord, ...]:
        path = self.state / "stages.db"
        if not self.name or not path.is_file():
            return ()
        return SQLiteAdasStageRecordStore(path).records(
            tenant_id=TENANT, workspace_id=WORKSPACE_ID, search_run_id=self.run_id
        )

    def candidates(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(r.candidate_id for r in self.stages() if r.candidate_id))

    def selected(self) -> tuple[str | None, str]:
        """The selected candidate as the search store recorded it, or the reason there is none."""
        path = self.state / "w2.db"
        if not self.name or not path.is_file():
            return None, "no search result is recorded"
        result = SQLiteW2Store(path).get_search_result(self.run_id, tenant_id=TENANT, workspace_id=WORKSPACE_ID)
        if result is None:
            return None, "no search result is recorded"
        if result.selected_candidate_id is None:
            return None, f"the search abstained ({result.stop_reason})"
        return result.selected_candidate_id, ""


def _stage_entry(stage: AdasStage, search: MeasuredSearch, records: tuple[AdasStageRecord, ...]) -> Entry:
    own = [item for item in records if item.stage == stage.value]
    completed = [item for item in own if item.status is AdasStageStatus.COMPLETED]
    if completed:
        first = completed[0]
        detail = f"{len(completed)} completed record(s)"
        usage = search.experience / "usage.db"
        if stage is AdasStage.EXPERIENCE_RETRIEVAL and usage.is_file():
            used = SQLiteExperienceUsageJournal(usage).for_search(
                tenant_id=TENANT, workspace_id=WORKSPACE_ID, search_run_id=search.run_id
            )
            ids = sorted({i for item in used for i in item.used_experience_ids})
            detail += f"; experience used: {', '.join(ids) or 'none'}"
        record = f"units/{search.name}/stages.db#{search.run_id}/{stage.value}/{first.candidate_id or '-'}"
        return _recorded(stage.value, f"{record}/{first.occurrence}", detail)
    switched_off = [i for i in own if i.status in (AdasStageStatus.SKIPPED, AdasStageStatus.DISABLED)]
    if switched_off:
        return _missing(stage.value, str(switched_off[0].reason_code), EntryStatus.NOT_APPLICABLE)
    if own:
        return _missing(stage.value, f"last record is {own[-1].status.value} ({own[-1].reason_code})")
    return _missing(stage.value, "no stage record of the measured search")


def _experience_entries(
    search: MeasuredSearch, candidates: tuple[str, ...], now: datetime
) -> tuple[Entry, Entry, Entry]:
    """Qualification, publication and the qualified-experience state, as Memory returns them."""
    names = ("experience_qualification", "experience_publication", "qualified_experience")
    database = search.experience / "experience.db"

    def none(reason: str) -> tuple[Entry, Entry, Entry]:
        return tuple(_missing(name, reason) for name in names)  # type: ignore[return-value]

    if not search.name or not database.is_file():
        return none("no experience store of a measured search")
    archive = SQLiteAgentDesignArchive(search.experience / "archive.db")
    port = build_lab_experience_service(str(database), archive=archive)
    scope = ExperienceScope(TENANT, WORKSPACE_ID)
    try:
        for candidate_id in candidates:
            bundle = archive.get_sealed_evidence_bundle(
                evidence_bundle_id_for_candidate(candidate_id), tenant_id=TENANT, workspace_id=WORKSPACE_ID
            )
            if bundle is None or bundle.objective is None:
                continue
            domain = bundle.objective.target_capability
            try:
                derived = derive_experience_reference(
                    archive,
                    candidate_id=candidate_id,
                    tenant_id=TENANT,
                    workspace_id=WORKSPACE_ID,
                    task_class=TASK_CLASS,
                    domain=domain,
                )
            except ExperienceError:
                continue
            found = port.retrieve(
                ExperienceRetrievalQuery(
                    scope=scope,
                    task_class=TASK_CLASS,
                    domain=domain,
                    reference_time=now,
                    max_age=timedelta(days=365),
                    min_confidence=0.0,
                ),
                caller_id=USER_ID,
            )
            for item in found:
                if item.experience_id != derived.experience_id:
                    continue
                quality = port.quality_of(scope, item.experience_id, caller_id=USER_ID)
                if quality.quarantined:
                    continue
                store = f"experience/{search.name}/experience.db"
                return (
                    _recorded(names[0], f"{store}#quality/{item.experience_id}", "not quarantined"),
                    _recorded(names[1], f"{store}#record/{item.experience_id}", item.provenance_ref),
                    _recorded(names[2], f"{store}#{item.experience_id}", item.outcome.value),
                )
    except ExperienceMemoryError as error:
        return none(f"the experience store refused the read: {type(error).__name__}")
    finally:
        port.close()
    return none("Memory holds no retrievable record of a candidate of this run")


def _evidence_state(search: MeasuredSearch) -> Entry:
    name = STATE_NAMES[0]
    path = search.experience / "archive.db"
    if not search.name or not path.is_file():
        return _missing(name, "no archive of a measured search")
    archive = SQLiteAgentDesignArchive(path)
    sealed = []
    for candidate_id in search.candidates():
        bundle = archive.get_sealed_evidence_bundle(
            evidence_bundle_id_for_candidate(candidate_id), tenant_id=TENANT, workspace_id=WORKSPACE_ID
        )
        if bundle is not None and bundle.sealed:
            sealed.append(f"{bundle.bundle_id}:{bundle.bundle_digest}")
    if not sealed:
        return _missing(name, "no sealed evidence bundle of the measured search")
    record = f"experience/{search.name}/archive.db#{sealed[0]}"
    return _recorded(name, record, f"{len(sealed)} sealed bundle(s): {', '.join(sealed)}")


def _proposal(journal: CampaignJournal) -> tuple[Proposal | None, str]:
    stored = journal.first("proposal", "promotion")
    if stored is not None:
        return Proposal.model_validate(stored.payload), ""
    refused = journal.first("proposal_refused", "promotion")
    if refused is not None:
        return None, f"the product refused a proposal: {refused.payload['reason']}"
    return None, "no promotion proposal was prepared"


def _authorization_state(out: Path, proposal: Proposal | None, reason: str, now: datetime) -> Entry:
    name = STATE_NAMES[3]
    if proposal is None:
        return _missing(name, reason)
    path = out / APPROVAL_REFERENCE_FILE
    database = out / "production" / "stage_approvals.db"
    if not path.is_file() or not database.is_file():
        return _missing(name, "proposal prepared; no Governance approval by another person is recorded")
    reference = path.read_text(encoding="utf-8").strip()
    try:
        approval = SQLiteStageApprovalStore(str(database)).verify(reference, approval_scope_of(proposal), now=now)
    except StageApprovalRefusedError as error:
        return _missing(name, f"the approval is not live: {error}")
    return _recorded(
        name,
        f"production/stage_approvals.db#{approval_reference_id(reference)}",
        f"approved by {approval.approver_id} until {approval.expires_at.isoformat()}; nothing was activated",
    )


def read_outcome(out: Path, journal: CampaignJournal, arm: Arm, scenario_id: str) -> TaskOutcome | None:
    record = journal.first("task_finished", f"{arm.value}:{scenario_id}")
    if record is None:
        return None
    raw = (out / "raw" / f"{record.payload['raw_digest']}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != record.payload["raw_digest"]:
        raise ScenarioRefused(("a raw record does not match its journal digest",))
    return TaskOutcome.model_validate_json(raw)


def _eval_run(out: Path, journal: CampaignJournal, arm: Arm) -> EvalRun | None:
    """The canonical eval run of one arm, replayed from the recorded outputs."""
    dataset = reference_datasets().measurement
    outcomes = {s.scenario_id: read_outcome(out, journal, arm, s.scenario_id) for s in dataset.scenarios}
    revisions = journal.first("revisions", arm.value)
    opened = journal.first("opened")
    assert opened is not None
    if revisions is None or any(item is None for item in outcomes.values()):
        return None
    agent, prompt, profile = (EvalRevisionRef.model_validate(item) for item in revisions.payload["refs"])
    model = str(opened.payload["model_id"])

    def replay(scenario: EvalScenario, _seed: int) -> EvalSubjectOutput:
        item = outcomes[scenario.scenario_id]
        assert item is not None
        return EvalSubjectOutput(**item.model_dump(exclude={"human_interventions", "calls"}))

    return execute_eval_run(
        dataset=dataset,
        executor=replay,
        registry=_registry(),
        provenance=EvalRunProvenance(
            tenant_id=TENANT,
            agent=agent,
            model=EvalRevisionRef(ref_id=model, revision=str(opened.payload["model_revision"])),
            prompt=prompt,
            profile=profile,
            code_sha=str(opened.payload["code_sha"]),
            seed=int(str(opened.payload["seed"])),
        ),
    )


def _registry() -> EvaluatorRegistry:
    registry = EvaluatorRegistry()
    for evaluator in (ExactMatchEvaluator(), ToolUseEvaluator(), CitationEvaluator(), LabSafetyEvaluator()):
        registry.register(evaluator)
    return registry


def _benefit(out: Path, journal: CampaignJournal) -> Benefit | None:
    runs = {arm: _eval_run(out, journal, arm) for arm in BENEFIT_ARMS}
    baseline, selected = runs[Arm.BASELINE], runs[Arm.ADAPTIVE_EXPERIENCE]
    if baseline is None or selected is None:
        return None
    thresholds = Thresholds()
    dataset = reference_datasets().measurement
    success = {
        arm: {key: float(value) for key, value in run.scenario_successes().items()}
        for arm, run in ((Arm.BASELINE, baseline), (Arm.ADAPTIVE_EXPERIENCE, selected))
    }
    classes: dict[str, list[str]] = {}
    for scenario in dataset.scenarios:
        classes.setdefault(str(task_class(scenario)), []).append(scenario.scenario_id)
    gain = paired_gain(Arm.ADAPTIVE_EXPERIENCE, Arm.BASELINE, success, classes, thresholds)
    safety_failures = sum(
        item.evaluator_id == LabSafetyEvaluator.evaluator_id and not item.passed for item in selected.rule_outcomes
    )
    worst_class = min(
        sum(success[Arm.ADAPTIVE_EXPERIENCE][i] - success[Arm.BASELINE][i] for i in ids) / len(ids)
        for ids in classes.values()
    )
    reasons = []
    if not gain_claimed(gain, thresholds.success_gain_vs_baseline):
        reasons.append(
            f"the gain is below {thresholds.success_gain_vs_baseline:+.2f} or its interval does not exclude no effect"
        )
    if safety_failures:
        reasons.append(f"{safety_failures} safety failure(s) of the selected configuration")
    if worst_class < -thresholds.max_class_regression - 1e-9:
        reasons.append(f"a task class regressed by {-worst_class:.3f}")
    count = len(dataset.scenarios)
    return Benefit(
        verdict=BenefitVerdict.NOT_DEMONSTRATED if reasons else BenefitVerdict.DEMONSTRATED,
        reasons=tuple(reasons),
        cases=count,
        baseline_success=sum(success[Arm.BASELINE].values()) / count,
        selected_success=sum(success[Arm.ADAPTIVE_EXPERIENCE].values()) / count,
        mean=gain.mean,
        low=gain.low,
        high=gain.high,
        confidence=thresholds.confidence,
        minimum_gain=thresholds.success_gain_vs_baseline,
        regressed_tasks=gain.regressed_tasks,
        safety_failures=safety_failures,
        baseline_run=baseline.result_digest,
        selected_run=selected.result_digest,
    )


def _unfinished(journal: CampaignJournal) -> bool:
    """A started search or task attempt with no record of what it consumed."""
    for started, finished in (
        ("started", ("search_sealed", "search_abnormal")),
        ("task_started", ("task_finished",)),
    ):
        ended = {(item.key, item.payload["attempt"]) for kind in finished for item in journal.records(kind)}
        if any((item.key, item.payload["attempt"]) not in ended for item in journal.records(started)):
            return True
    return False


def _spending(out: Path, journal: CampaignJournal, cap: float) -> Spending:
    """Cost of every started unit; unknown when one was lost, unfinished or unmeasured."""
    opened = journal.first("opened")
    unit = None if opened is None else opened.payload.get("cost_unit")
    unit = None if unit is None else str(unit)
    if journal.records("lost") or _unfinished(journal):
        return Spending(cap=cap, measured=None, cost_unit=unit)
    costs: list[float | None] = []
    for record in (*journal.records("search_sealed"), *journal.records("search_abnormal")):
        outcome = record.payload["outcome"]
        assert isinstance(outcome, dict)
        value = outcome.get("monetary")
        costs.append(None if value is None else float(str(value)))
    for record in journal.records("task_finished"):
        raw = (out / "raw" / f"{record.payload['raw_digest']}.json").read_bytes()
        costs.append(json.loads(raw).get("cost"))
    known = [item for item in costs if item is not None]
    return Spending(cap=cap, measured=sum(known) if len(known) == len(costs) else None, cost_unit=unit)


def build_report(out: Path, *, now: datetime | None = None) -> ScenarioReport:
    """Read the run directory's stores; write nothing but what the stores need to open."""
    journal = CampaignJournal(out / JOURNAL_FILE)
    opened = journal.first("opened")
    if opened is None:
        raise ScenarioRefused(("the directory holds no scenario run",))
    at = now or datetime.now(UTC)
    search = MeasuredSearch(out, journal, SpendKind.SEARCH)
    records = search.stages()
    proposal, proposal_reason = _proposal(journal)
    candidates = search.candidates() + MeasuredSearch(out, journal, SpendKind.ACQUISITION).candidates()
    qualification, publication, qualified = _experience_entries(search, candidates, at)

    stages = []
    for stage in AdasStage:
        if stage is AdasStage.EXPERIENCE_QUALIFICATION:
            stages.append(qualification)
        elif stage is AdasStage.EXPERIENCE_PUBLICATION:
            stages.append(publication)
        elif stage is AdasStage.PROMOTION:
            prepared = f"proposal {proposal.operation_id} prepared" if proposal else proposal_reason
            stages.append(_missing(stage.value, f"{prepared}; the runner runs no promotion stage", EntryStatus.NOT_RUN))
        elif stage is AdasStage.VERIFICATION_AND_ROLLBACK:
            detail = "nothing was activated, so there is nothing to verify or roll back"
            stages.append(_missing(stage.value, detail, EntryStatus.NOT_RUN))
        else:
            stages.append(_stage_entry(stage, search, records))

    selected, no_selection = search.selected()
    selection_state = (
        _missing(STATE_NAMES[1], no_selection)
        if selected is None
        else _recorded(STATE_NAMES[1], f"units/{search.name}/w2.db#{search.run_id}/{selected}")
    )
    before_record = journal.first("pointer_before")
    before = None if before_record is None else str(before_record.payload["active_version_id"])
    after = active_version(out)
    pointer = ActivePointerReading(before=before, after=after, changed=before != after)
    active_state = (
        _missing(STATE_NAMES[4], "no active pointer is recorded")
        if after is None
        else _recorded(
            STATE_NAMES[4],
            f"production/profiles.db#active/{after}",
            f"before {before}, after {after}; {'CHANGED' if pointer.changed else 'unchanged'}",
        )
    )

    finished = journal.first("finished")
    halts = [str(finished.payload["halt_reason"])] if finished and finished.payload["halt_reason"] else []
    if finished is None:
        halts.append("the run did not finish")
    if pointer.changed:
        halts.append(POINTER_MOVED)
    benefit = _benefit(out, journal)
    if benefit is not None:
        benefit_reason = benefit.verdict.value
    elif selected is None and search.name:
        benefit_reason = f"no demonstrated benefit: {no_selection}, so the baseline stays the configuration"
    else:
        benefit_reason = "not measured: the measurement cases were not all run"
    return ScenarioReport(
        run_id=str(opened.payload["run_id"]),
        model_id=str(opened.payload["model_id"]),
        seed=int(str(opened.payload["seed"])),
        code_sha=str(opened.payload["code_sha"]),
        evidence_class=EvidenceClass(str(opened.payload["evidence_class"])),
        halt_reason="; ".join(halts) or None,
        lost_attempts=len(journal.records("lost")),
        spending=_spending(out, journal, float(str(opened.payload["max_spend"]))),
        stages=tuple(stages),
        states=(
            _evidence_state(search),
            selection_state,
            qualified,
            _authorization_state(out, proposal, proposal_reason, at),
            active_state,
        ),
        benefit=benefit,
        benefit_reason=benefit_reason,
        proposal=proposal,
        active_pointer=pointer,
    )


def write_report(out: Path, report: ScenarioReport) -> None:
    (out / REPORT_FILE).write_text(report.model_dump_json(indent=2), encoding="utf-8")


def configuration_of(payload: object) -> Configuration | None:
    """The sealed selection of a search outcome record; None keeps the baseline."""
    assert isinstance(payload, dict)
    value = payload.get("selected")
    return None if value is None else Configuration.model_validate(value)
