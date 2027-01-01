# © Artur Czarnecki. All rights reserved.

"""AHS-W8-04: the reference scenario through the adaptive lifecycle, up to a promotion proposal.

The runner composes product parts and the W7 LAB host: two experience searches (acquisition, then the
measured search), a promotion request derived from the sealed evidence, and a paired run of the
baseline and the selected configuration over measurement cases no search saw. It activates nothing.
A Governance approval of the proposal is a separate act of another person (``approve_promotion``).

Every planned execution is reserved at its upper bound in an Execution accounting scope whose money
allowance is the operator's cap. A lost provider attempt stays charged and is not a failed task.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from intergrax.contracts.evaluation_contracts import EvalDataset
from intergrax.runtime.adaptive.agent_design_search.promotion_approvals import approval_reference_id
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import PromotionError, PromotionStage
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.profile_version_store import SQLiteProfileVersionStore
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingLimits,
    AccountingScope,
    AggregateAccountingRefused,
)
from intergrax.runtime.execution.budget.owner_accounting_factory import build_owner_accounting
from intergrax.runtime.execution.budget.price_table import load_price_table
from intergrax.runtime.governance.contracts.stage_approval import StageApprovalError
from scripts.qualification.ahe_w7.campaign import (
    MAX_ATTEMPTS,
    InfrastructureLost,
    SearchLimits,
    SearchRequest,
    TaskRequest,
    ended_normally,
)
from scripts.qualification.ahe_w7.campaign_journal import CampaignJournal
from scripts.qualification.ahe_w7.campaign_production import ProductionCampaignPort
from scripts.qualification.ahe_w7.evidence import SpendKind
from scripts.qualification.ahe_w7.lab_host import TASK_CLASS, WORKSPACE_ID, LabW7Host, register_lab_baseline
from scripts.qualification.ahe_w7.local_model import cost_unit_of
from scripts.qualification.ahe_w7.protocol import Arm, ModelSettings
from scripts.qualification.ahe_w8.reference_scenario import TENANT, reference_datasets
from scripts.qualification.ahe_w8.scenario_evidence import (
    APPROVAL_REFERENCE_FILE,
    BENEFIT_ARMS,
    JOURNAL_FILE,
    MeasuredSearch,
    ScenarioRefused,
    active_version,
    approval_scope_of,
    build_report,
    configuration_of,
    pointer_store,
    promotion_composition,
    write_report,
)
from scripts.qualification.ahe_w8.scenario_report import Proposal, ScenarioReport

__all__ = [
    "REQUESTER",
    "ScenarioRefused",
    "ScenarioRunSettings",
    "approve_promotion",
    "build_report",
    "run_scenario",
]

REQUESTER = "ahe-w8-04-runner"
CANDIDATES_PER_SEARCH = 3
# The per-execution bound W7 decided for its pinned model.
DEFAULT_TOKEN_CEILING = 23_000
_ACCOUNTING_WORKSPACE = "ahe-w8"


# The run ends in a promotion proposal, and the product builds none on evidence from a golden floor
# below 1.0. The searches therefore run with the strict floor, not with the W7 LAB measurement floor.
SCENARIO_MIN_GOLDEN_PASS_RATE = 1.0


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioRunSettings:
    """Every input that decides a run. ``max_spend`` is the operator's money cap and has no default."""

    out: Path
    seed: int
    code_sha: str
    max_spend: float
    provider: str
    model: ModelSettings
    price_table: Path
    price_table_digest: str
    token_ceiling: int = DEFAULT_TOKEN_CEILING
    max_hours: float = 4.0

    @property
    def run_id(self) -> str:
        return f"ahe-w8-04-{self.seed}-{self.code_sha[:12]}"


class _Halt(Exception):
    pass


def planned_executions() -> int:
    """Executions of a run without retries: both searches and the paired measurement."""
    datasets = reference_datasets()
    searches = len(datasets.acquisition.scenarios) + len(datasets.search.scenarios)
    return (1 + CANDIDATES_PER_SEARCH) * searches + len(BENEFIT_ARMS) * len(datasets.measurement.scenarios)


class _Run:
    def __init__(self, settings: ScenarioRunSettings, host: LabW7Host, clock: Callable[[], datetime]) -> None:
        self._settings = settings
        self._host = host
        self._clock = clock
        self._port = ProductionCampaignPort(host)
        self._out = settings.out
        self._journal = CampaignJournal(self._out / JOURNAL_FILE)
        table = load_price_table(settings.price_table, expected_digest=settings.price_table_digest)
        price = table.price_for(settings.model.model_id, settings.provider)
        if price is None:
            raise ScenarioRefused(("the model is not priced",))
        self._cost_unit = cost_unit_of(table.price_ref)
        self._cost_ceiling = settings.token_ceiling * max(price.input_per_1k, price.output_per_1k) / 1000.0
        self._deadline = clock() + timedelta(hours=settings.max_hours)

    def open(self) -> None:
        settings = self._settings
        self._journal.append(
            "opened",
            "run",
            {
                "run_id": settings.run_id,
                "model_id": settings.model.model_id,
                "model_revision": settings.model.revision,
                "temperature": settings.model.temperature,
                "max_output_tokens": settings.model.max_output_tokens,
                "provider": settings.provider,
                "price_table_digest": settings.price_table_digest,
                "seed": settings.seed,
                "code_sha": settings.code_sha,
                "max_spend": settings.max_spend,
                "token_ceiling": settings.token_ceiling,
                "evidence_class": self._port.evidence_class.value,
                **({} if self._cost_unit is None else {"cost_unit": self._cost_unit}),
            },
        )
        # The LAB "production" configuration of this run: the baseline, active before anything runs.
        profiles = SQLiteProfileVersionStore(self._out / "production" / "profiles.db")
        baseline = register_lab_baseline(profiles, TENANT)
        pointer_store(self._out).swap_active(
            tenant_id=TENANT,
            task_class=TASK_CLASS,
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            new_active_version_id=baseline,
            expected_active_version_id=None,
        )
        self._journal.append("pointer_before", "run", {"active_version_id": active_version(self._out)})
        self._accounting = build_owner_accounting(db_path=self._out / "accounting.sqlite")
        self._scope = AccountingScope(TENANT, _ACCOUNTING_WORKSPACE, settings.run_id)
        executions = planned_executions() * MAX_ATTEMPTS
        self._accounting.open_scope(
            self._scope,
            AccountingLimits(
                max_executions=executions,
                token_allowance=float(executions * settings.token_ceiling),
                monetary_allowance=settings.max_spend,
                deadline_at=self._deadline,
            ),
        )

    def execute(self) -> None:
        warm_up = self._port.warm_up()
        if warm_up is not None:
            self._journal.append("warm_up", "run", dict(warm_up))
        datasets = reference_datasets()
        self._search(SpendKind.ACQUISITION, datasets.acquisition)
        self._search(SpendKind.SEARCH, datasets.search)
        self._propose()
        self._measure(datasets.measurement)

    def finish(self, halt_reason: str | None) -> None:
        self._journal.append("finished", "run", {"halt_reason": halt_reason})

    # -- budget -------------------------------------------------------------------------------

    def _reserve(self, keys: tuple[str, ...]) -> None:
        """Reserve every execution at its upper bound before anything runs."""
        for key in keys:
            try:
                self._accounting.reserve(
                    self._scope,
                    key,
                    tokens=float(self._settings.token_ceiling),
                    monetary=self._cost_ceiling,
                    now=self._clock(),
                )
            except AggregateAccountingRefused as exc:
                raise _Halt(f"cap reached: {exc.refusal.value}") from exc

    def _settle(self, keys: tuple[str, ...], tokens: float | None, monetary: float | None) -> None:
        """Known consumption replaces the bound; unknown consumption stays charged at the bound."""
        if tokens is None or monetary is None:
            return
        for key in keys:
            self._accounting.reconcile_reported(
                self._scope, key, tokens / len(keys), monetary / len(keys), wall_seconds=0.0, parallel_work=1
            )

    def _lost(self, key: str, lost: InfrastructureLost) -> None:
        self._journal.append("lost", key, {"reason": str(lost)})

    # -- searches -----------------------------------------------------------------------------

    def _search(self, kind: SpendKind, dataset: EvalDataset) -> None:
        settings = self._settings
        planned = (1 + CANDIDATES_PER_SEARCH) * len(dataset.scenarios)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            name = f"{kind.value}-{attempt}"
            slots = tuple(f"{name}:{index}" for index in range(planned))
            self._reserve(slots)
            self._journal.append("started", kind.value, {"attempt": attempt})
            experience = self._out / "experience" / name
            if kind is SpendKind.SEARCH:
                sealed = MeasuredSearch(self._out, self._journal, SpendKind.ACQUISITION)
                if sealed.experience.is_dir():
                    shutil.copytree(sealed.experience, experience)
            request = SearchRequest(
                kind=kind,
                arm=Arm.ADAPTIVE_EXPERIENCE,
                seed=settings.seed,
                attempt=attempt,
                tenant_id=TENANT,
                dataset=dataset,
                candidates=CANDIDATES_PER_SEARCH,
                model=settings.model,
                limits=SearchLimits(
                    max_executions=planned,
                    max_tokens=planned * settings.token_ceiling,
                    max_monetary=planned * self._cost_ceiling,
                    deadline_at=self._deadline,
                ),
                state_dir=self._out / "units" / name,
                experience_dir=experience,
            )
            try:
                outcome = self._port.search(request)
            except InfrastructureLost as lost:
                self._lost(kind.value, lost)
                continue
            self._settle(slots, outcome.tokens, outcome.monetary)
            if not ended_normally(outcome.status, outcome.stop_reason, outcome.allocation_stop_reason):
                # Not a seal: nothing may read it as a result, but what it spent stays counted.
                self._journal.append(
                    "search_abnormal", kind.value, {"attempt": attempt, "outcome": outcome.model_dump(mode="json")}
                )
                raise _Halt(f"the {kind.value} did not end normally ({outcome.status}/{outcome.stop_reason})")
            self._journal.append(
                "search_sealed", kind.value, {"attempt": attempt, "outcome": outcome.model_dump(mode="json")}
            )
            if outcome.executions is not None and outcome.executions > planned:
                raise _Halt(f"the {kind.value} ran more executions than it was granted")
            return
        raise _Halt(f"the {kind.value} was lost {MAX_ATTEMPTS} times")

    # -- proposal -----------------------------------------------------------------------------

    def _propose(self) -> None:
        """The product derives the request and the approval scope from the sealed evidence."""
        search = MeasuredSearch(self._out, self._journal, SpendKind.SEARCH)
        candidate_id, _ = search.selected()
        if candidate_id is None:
            return
        bridge = promotion_composition(self._out, search.experience / "archive.db", self._clock).bridge
        try:
            request = bridge.prepare(
                stage=PromotionStage.SHADOW,
                tenant_id=TENANT,
                workspace_id=WORKSPACE_ID,
                candidate_id=candidate_id,
                requested_by=REQUESTER,
                change_ticket_ref=self._settings.run_id,
            )
            scope = bridge.approval_scope(request)
        except PromotionError as error:
            self._journal.append("proposal_refused", "promotion", {"reason": str(error)})
            return
        proposal = Proposal(
            candidate_id=candidate_id,
            operation_id=request.operation_id,
            target_version_id=request.target_version_id,
            baseline_version_id=request.baseline_version_id,
            approval_artifact_id=scope.artifact_id,
            requested_by=REQUESTER,
        )
        self._journal.append("proposal", "promotion", proposal.model_dump(mode="json"))

    # -- measurement --------------------------------------------------------------------------

    def _measure(self, dataset: EvalDataset) -> None:
        """Paired baseline against selected configuration; an abstention leaves nothing to compare."""
        sealed = self._journal.first("search_sealed", SpendKind.SEARCH.value)
        assert sealed is not None
        selected = configuration_of(sealed.payload["outcome"])
        if selected is None:
            return
        settings = self._settings
        for arm in BENEFIT_ARMS:
            configuration = None if arm is Arm.BASELINE else selected
            refs = self._port.revisions(arm, configuration)
            self._journal.append("revisions", arm.value, {"refs": [ref.model_dump(mode="json") for ref in refs]})
            for scenario in dataset.scenarios:
                key = f"{arm.value}:{scenario.scenario_id}"
                for attempt in range(1, MAX_ATTEMPTS + 1):
                    slot = (f"task:{key}#{attempt}",)
                    self._reserve(slot)
                    self._journal.append("task_started", key, {"attempt": attempt})
                    request = TaskRequest(
                        arm=arm,
                        seed=settings.seed,
                        attempt=attempt,
                        tenant_id=TENANT,
                        scenario=scenario,
                        configuration=configuration,
                        model=settings.model,
                        token_ceiling=settings.token_ceiling,
                    )
                    try:
                        outcome = self._port.run_task(request)
                    except InfrastructureLost as lost:
                        self._lost(key, lost)
                        continue
                    self._settle(slot, outcome.tokens, outcome.cost)
                    raw = outcome.model_dump_json().encode("utf-8")
                    digest = hashlib.sha256(raw).hexdigest()
                    (self._out / "raw").mkdir(exist_ok=True)
                    (self._out / "raw" / f"{digest}.json").write_bytes(raw)
                    self._journal.append("task_finished", key, {"attempt": attempt, "raw_digest": digest})
                    break
                else:
                    # No verdict exists for this case, so no paired interval can be issued.
                    raise _Halt(f"a measurement case was lost {MAX_ATTEMPTS} times")


def start_refusals(settings: ScenarioRunSettings, host: LabW7Host) -> tuple[str, ...]:
    """Why a run does not start; checked before any store is written or call made."""
    reasons = []
    if not settings.max_spend > 0:
        reasons.append("the spend cap must be a positive amount")
    if settings.out.exists() and any(settings.out.iterdir()):
        reasons.append("the output directory is not empty; one run per directory")
    if host.model_settings() != settings.model:
        reasons.append("the host runs other model settings than the run names")
    if host.experience_consent() is None:
        reasons.append("no live Memory consent for the LAB experience scope")
    if host.min_golden_pass_rate() < SCENARIO_MIN_GOLDEN_PASS_RATE:
        reasons.append("the host lowers the golden floor, so no promotion proposal could be built")
    reasons.extend(host.model_refusals())
    return tuple(reasons)


def run_scenario(
    settings: ScenarioRunSettings, host: LabW7Host, *, clock: Callable[[], datetime] = _utc_now
) -> ScenarioReport:
    reasons = start_refusals(settings, host)
    if reasons:
        raise ScenarioRefused(reasons)
    settings.out.mkdir(parents=True, exist_ok=True)
    run = _Run(settings, host, clock)
    run.open()
    try:
        run.execute()
    except _Halt as halt:
        run.finish(str(halt))
    else:
        run.finish(None)
    report = build_report(settings.out)
    write_report(settings.out, report)
    return report


def approve_promotion(out: Path, approver_id: str, *, clock: Callable[[], datetime] = _utc_now) -> ScenarioReport:
    """The approver's own act: a Governance stage approval of the prepared proposal.

    Nothing is promoted: the approval is only recorded in the Governance store and read back.
    """
    journal = CampaignJournal(out / JOURNAL_FILE)
    stored = journal.first("proposal", "promotion")
    if stored is None:
        raise ScenarioRefused(("the run prepared no promotion proposal",))
    if (out / APPROVAL_REFERENCE_FILE).exists():
        raise ScenarioRefused(("the proposal of this run already has an approval",))
    proposal = Proposal.model_validate(stored.payload)
    search = MeasuredSearch(out, journal, SpendKind.SEARCH)
    composition = promotion_composition(out, search.experience / "archive.db", clock)
    try:
        request = composition.bridge.prepare(
            stage=PromotionStage.SHADOW,
            tenant_id=TENANT,
            workspace_id=WORKSPACE_ID,
            candidate_id=proposal.candidate_id,
            requested_by=proposal.requested_by,
            change_ticket_ref=str(journal.records("opened")[0].payload["run_id"]),
        )
        scope = composition.bridge.approval_scope(request)
        if scope != approval_scope_of(proposal):
            raise ScenarioRefused(("the sealed evidence no longer matches the proposal",))
        grant = composition.stage_approvals.grant(
            scope, approver_id=approver_id, requested_by=proposal.requested_by, now=clock()
        )
    except (PromotionError, StageApprovalError) as error:
        raise ScenarioRefused((str(error),)) from error
    (out / APPROVAL_REFERENCE_FILE).write_text(grant.reference, encoding="utf-8")
    journal.append("approval", "promotion", {"approval_id": approval_reference_id(grant.reference)})
    report = build_report(out, now=clock())
    write_report(out, report)
    return report
