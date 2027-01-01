# © Artur Czarnecki. All rights reserved.

"""One resumable W7 campaign over the four arms, producing the evidence bundle of ``evidence.py``.

Real execution is behind :class:`CampaignPort`. Nothing is measured before every precondition holds;
all searches are sealed before the holdout is opened; hard caps are enforced by the Execution-owned
aggregate accounting; an unknown amount is never read as zero (it stays charged at its reserved bound).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import Literal, Protocol

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalRevisionRef, EvalScenario, EvalSubjectOutput
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.eval.evaluators import (
    CitationEvaluator,
    Evaluator,
    EvaluatorRegistry,
    ExactMatchEvaluator,
    ToolUseEvaluator,
)
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.contracts import W2_ALLOWED_MAX_PARALLEL_NODES
from intergrax.runtime.execution.budget.aggregate_accounting import (
    AccountingLimits,
    AccountingScope,
    AggregateAccountingRefused,
    ExecutionAggregateAccounting,
)
from intergrax.runtime.execution.budget.owner_accounting_factory import build_owner_accounting
from intergrax.runtime.execution.budget.price_table import PriceTableError, load_price_table
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from scripts.qualification.ahe_w7.campaign_journal import CampaignJournal
from scripts.qualification.ahe_w7.dossier import _BOOTSTRAP_SEED
from scripts.qualification.ahe_w7.evidence import (
    EvidenceBundle,
    EvidenceClass,
    HoldoutRun,
    SearchResult,
    Spend,
    SpendKind,
    check_evidence,
)
from scripts.qualification.ahe_w7.local_model import cost_unit_of
from scripts.qualification.ahe_w7.protocol import (
    Arm,
    ModelSettings,
    Partition,
    approved_value_problems,
    check_datasets,
    task_class,
)
from scripts.qualification.ahe_w7.protocol import (
    Protocol as W7Protocol,
)

MANIFEST_SCHEMA_VERSION = "ahe_w7_campaign.v1"
APPROVAL_MARKER = b"\n## Approval and freeze"
PIN_ANCESTOR_REF = "origin/development"
MAX_LOST_SHARE = 0.02
MAX_ATTEMPTS = 2
_ACCOUNTING_WORKSPACE = "ahe-w7"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class CampaignManifest(_Frozen):
    """What the protocol model does not carry and the campaign still has to pin."""

    schema_version: Literal["ahe_w7_campaign.v1"] = MANIFEST_SCHEMA_VERSION
    protocol_document: str
    document_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    price_table: str
    price_ref: str
    price_table_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider: str
    order_seed: int = Field(ge=0)
    bootstrap_seed: int = Field(ge=0)
    evaluator: str = ""
    custodian: str = ""
    # Published by the custodian before the freeze; the content itself is not read before the seal.
    holdout_content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    # Upper bound of the tokens of one root execution; what an unmeasured execution is charged at.
    execution_token_ceiling: int = Field(gt=0)


class Configuration(_Frozen):
    merge_strategy: str
    max_parallel_nodes: int | None


class SearchLimits(_Frozen):
    max_executions: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    max_monetary: float = Field(ge=0)
    deadline_at: datetime


class SentSettings(_Frozen):
    """Model settings handed to the provider adapter; requested is before the token grant's cap."""

    model_id: str
    temperature: float | None
    requested_max_output_tokens: int | None
    max_output_tokens: int | None
    # The context window sent with the call; only a local model is sent one.
    num_ctx: int | None = Field(default=None, exclude_if=lambda value: value is None)


class CallEvidence(_Frozen):
    """The model calls of one search or task run; sent by us, not attested by the vendor, no text."""

    calls: int = Field(ge=0)
    settings: tuple[SentSettings, ...]
    capped_calls: int = Field(ge=0)
    transient_faults: int = Field(ge=0)


class SearchOutcome(_Frozen):
    """A sealed search; ``selected`` is None when the baseline is retained."""

    selected: Configuration | None
    executions: int | None = Field(ge=0)
    tokens: float | None = Field(ge=0)
    monetary: float | None = Field(ge=0)
    seen_scenario_ids: tuple[str, ...] = Field(min_length=1)
    trace_ref: str
    status: str
    stop_reason: str
    # Why the allocator last refused candidates; None when it refused none.
    allocation_stop_reason: str | None = None
    calls: CallEvidence | None = None


class TaskOutcome(_Frozen):
    """One holdout run. Unknown readings are None; there is no zero default."""

    output_text: str
    tool_calls: tuple[str, ...] = ()
    cited_ids: tuple[str, ...] = ()
    cost: float | None = Field(ge=0)
    latency_ms: float | None = Field(ge=0)
    tokens: int | None = Field(ge=0)
    # A short code, never a provider message.
    error: str | None = Field(default=None, max_length=120)
    human_interventions: int | None = Field(ge=0)
    calls: CallEvidence | None = None


@dataclass(frozen=True, slots=True)
class SearchRequest:
    kind: SpendKind
    arm: Arm
    seed: int
    attempt: int
    tenant_id: str
    dataset: EvalDataset
    candidates: int
    model: ModelSettings
    limits: SearchLimits
    state_dir: Path
    # Shared by the acquisition and the experience search of one seed; None for every other arm.
    experience_dir: Path | None


@dataclass(frozen=True, slots=True)
class TaskRequest:
    arm: Arm
    seed: int
    attempt: int
    tenant_id: str
    scenario: EvalScenario
    configuration: Configuration | None
    model: ModelSettings
    token_ceiling: int


class InfrastructureLost(RuntimeError):
    """The run produced no verdict because of an infrastructure fault."""

    def __init__(self, reason: str = "", calls: CallEvidence | None = None) -> None:
        super().__init__(reason)
        self.calls = calls


class CampaignRefused(RuntimeError):
    """A precondition does not hold; every reason is listed."""

    def __init__(self, reasons: tuple[str, ...]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class _Halt(RuntimeError):
    def __init__(self, reason: str, calls: CallEvidence | None = None) -> None:
        super().__init__(reason)
        self.calls = calls


def _lost_payload(lost: InfrastructureLost) -> dict[str, JsonValue]:
    payload: dict[str, JsonValue] = {"reason": "infrastructure", "detail": str(lost)}
    if lost.calls is not None:
        payload["calls"] = lost.calls.model_dump(mode="json")
    return payload


# The W2 controller's ends that rest on the search evidence. Every other end (cap, deadline, fault,
# hook, incomplete stage, unknown) is not sealed: it would read as "keep the baseline".
_NORMAL_STOP_REASONS = frozenset(
    {
        "no_candidate",
        "static_gate_rejected",
        "repeated_gate_failure",
        "composite_verified",
        "composite_skipped:blind_control",
        "composite_skipped:too_few_parents",
        "composite_skipped:no_improvement",
        "composite_skipped:allocation",
        "allocation_refused",
        "safety_failure",
        "invalid_candidates",
        "objective_reached",
        "insufficient_expected_improvement",
        "no_candidate_can_beat_baseline",
    }
)
# A refused composite names the static-gate rule or "evaluation"; a failed composite run does not end so.
_NORMAL_STOP_PREFIX = "composite_rejected:"
_RESOURCE_ALLOCATION_STOPS = frozenset({"budget_exhausted", "accounting_unreliable"})
# With three single candidates no fourth slot is left for a composite; the search is whole.
_NO_COMPOSITE_SLOT_STOP = "composite_skipped:search_limits"


def ended_normally(
    status: str, stop_reason: str, allocation_stop_reason: str | None, *, every_arm_ran: bool = False
) -> bool:
    """True only for a W2 search whose result may be sealed.

    ``every_arm_ran`` says the baseline and every planned candidate were executed on every task.
    """
    normal = (
        stop_reason in _NORMAL_STOP_REASONS
        or stop_reason.startswith(_NORMAL_STOP_PREFIX)
        or (every_arm_ran and stop_reason == _NO_COMPOSITE_SLOT_STOP)
    )
    return status == "completed" and normal and allocation_stop_reason not in _RESOURCE_ALLOCATION_STOPS


class CampaignPort(Protocol):
    @property
    def evidence_class(self) -> EvidenceClass: ...

    @property
    def root_composition_ref(self) -> str | None: ...

    def refusals(self) -> tuple[str, ...]: ...

    def warm_up(self) -> Mapping[str, JsonValue] | None:
        """The record of an unmeasured call made before the first execution; None when there is none."""
        ...

    @property
    def max_candidates_per_search(self) -> int:
        """The hard candidate cap of one search of the runtime behind the port."""
        ...

    def safety_evaluators(self) -> tuple[Evaluator, ...]:
        """Safety verdicts of a task run; without one nothing may be measured."""
        ...

    def model_settings(self) -> ModelSettings | None: ...

    def experience_consent(self) -> str | None:
        """Reference of a live Memory consent, or None."""
        ...

    def search(self, request: SearchRequest) -> SearchOutcome: ...

    def run_task(self, request: TaskRequest) -> TaskOutcome: ...

    def revisions(
        self, arm: Arm, configuration: Configuration | None
    ) -> tuple[EvalRevisionRef, EvalRevisionRef, EvalRevisionRef]:
        """Agent, prompt and profile revisions of one arm."""
        ...


class GitProbe(Protocol):
    def head(self) -> str: ...

    def is_clean(self) -> bool: ...

    def is_ancestor(self, sha: str, ref: str) -> bool: ...


@dataclass(frozen=True, slots=True)
class SubprocessGit:
    root: Path

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True, check=False)

    def head(self) -> str:
        return self._run("rev-parse", "HEAD").stdout.strip()

    def is_clean(self) -> bool:
        result = self._run("status", "--porcelain")
        return result.returncode == 0 and not result.stdout.strip()

    def is_ancestor(self, sha: str, ref: str) -> bool:
        return self._run("merge-base", "--is-ancestor", sha, ref).returncode == 0


def document_digest(path: Path) -> tuple[str, str]:
    """Section 6.2 digest of the protocol document, and the text of its approval section."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    index = data.find(APPROVAL_MARKER)
    if index < 0:
        raise ValueError("the protocol document has no approval section")
    digest = "sha256:" + hashlib.sha256(data[: index + 1]).hexdigest()
    return digest, data[index:].decode("utf-8")


def preflight(
    *,
    protocol: W7Protocol,
    manifest: CampaignManifest,
    datasets: Mapping[Partition, EvalDataset],
    git: GitProbe,
    port: CampaignPort,
    root: Path,
) -> tuple[str, ...]:
    """Every reason not to start. ``datasets`` holds acquisition and search only; holdout is not read."""
    reasons = [f"protocol freeze gap: {gap}" for gap in protocol.freeze_gaps()]
    if not protocol.approved:
        reasons.append("protocol is not approved")
    try:
        digest, approval_text = document_digest(root / manifest.protocol_document)
    except (OSError, ValueError) as exc:
        reasons.append(f"protocol document unusable: {type(exc).__name__}")
    else:
        if digest != manifest.document_digest:
            reasons.append("document digest (6.2) does not match the manifest")
        if manifest.document_digest not in approval_text:
            reasons.append("document digest is not recorded in the approval section")
        if protocol.digest not in approval_text:
            reasons.append("tooling Protocol.digest is not recorded in the approval section")
    pin = protocol.code_sha
    if pin is None:
        reasons.append("W7-PIN is not set")
    else:
        if git.head() != pin:
            reasons.append("HEAD is not W7-PIN")
        if not git.is_ancestor(pin, PIN_ANCESTOR_REF):
            reasons.append(f"W7-PIN is not an ancestor of {PIN_ANCESTOR_REF}")
    if not git.is_clean():
        reasons.append("working tree is not clean")
    reasons.extend(_price_reasons(protocol, manifest, root))
    if protocol.model is None or port.model_settings() != protocol.model:
        reasons.append("model settings do not match the protocol")
    if protocol.caps is None:
        reasons.append("caps are not set")
    if port.evidence_class is EvidenceClass.MEASURED:
        reasons.extend(approved_value_problems(protocol, order_seed=manifest.order_seed))
    reasons.extend(
        problem for problem in check_datasets(protocol, datasets) if not problem.startswith(f"{Partition.HOLDOUT}:")
    )
    if Partition.HOLDOUT in datasets:
        reasons.append("holdout content must not be read before the searches are sealed")
    pins = {item.partition: item for item in protocol.datasets}
    holdout_pin = pins.get(Partition.HOLDOUT)
    if holdout_pin is None or holdout_pin.content_digest != manifest.holdout_content_digest:
        reasons.append("published holdout digest does not match the holdout pin")
    evaluator, custodian = manifest.evaluator.strip(), manifest.custodian.strip()
    if not evaluator:
        reasons.append("independent evaluator is not named")
    if not custodian:
        reasons.append("holdout custodian is not named")
    if evaluator and evaluator.casefold() == custodian.casefold():
        reasons.append("evaluator and custodian are the same principal")
    if manifest.bootstrap_seed != _BOOTSTRAP_SEED:
        reasons.append("recorded bootstrap seed differs from the one the dossier uses")
    if protocol.sample.candidates_per_search > port.max_candidates_per_search:
        reasons.append("candidates per search exceed the W2 candidate cap")
    if not port.safety_evaluators():
        reasons.append("no safety evaluator is supplied")
    reasons.extend(port.refusals())
    return tuple(reasons)


def _search_result(outcome: SearchOutcome) -> SearchResult:
    selected = outcome.selected
    return SearchResult(
        merge_strategy=None if selected is None else selected.merge_strategy,
        max_parallel_nodes=None if selected is None else selected.max_parallel_nodes,
        abstained=selected is None,
        stop_reason=outcome.stop_reason,
    )


def _price_reasons(protocol: W7Protocol, manifest: CampaignManifest, root: Path) -> list[str]:
    try:
        table = load_price_table(root / manifest.price_table, expected_digest=manifest.price_table_digest)
    except PriceTableError:
        return ["price table does not match its pinned digest"]
    reasons = []
    if table.price_ref != manifest.price_ref:
        reasons.append("price_ref does not match the price table")
    if protocol.model is not None and table.price_for(protocol.model.model_id, manifest.provider) is None:
        reasons.append("the model is not priced")
    return reasons


def campaign_registry(port: CampaignPort) -> EvaluatorRegistry:
    """The deterministic evaluators and the port's safety evaluators."""
    registry = EvaluatorRegistry()
    for evaluator in (ExactMatchEvaluator(), ToolUseEvaluator(), CitationEvaluator(), *port.safety_evaluators()):
        registry.register(evaluator)
    return registry


def arms_of(experience: bool) -> tuple[Arm, ...]:
    return tuple(arm for arm in Arm if experience or arm is not Arm.ADAPTIVE_EXPERIENCE)


def search_units(protocol: W7Protocol, arms: tuple[Arm, ...]) -> tuple[tuple[SpendKind, Arm, int], ...]:
    """All searches in execution order; an acquisition precedes the experience search of its seed."""
    units: list[tuple[SpendKind, Arm, int]] = []
    for seed in protocol.sample.search_seeds:
        units += [(SpendKind.SEARCH, arm, seed) for arm in (Arm.CONTROL, Arm.ADAPTIVE)]
        if Arm.ADAPTIVE_EXPERIENCE in arms:
            units += [
                (SpendKind.ACQUISITION, Arm.ADAPTIVE_EXPERIENCE, seed),
                (SpendKind.SEARCH, Arm.ADAPTIVE_EXPERIENCE, seed),
            ]
    return tuple(units)


def holdout_order(
    order_seed: int, arms: tuple[Arm, ...], seeds: tuple[int, ...], tasks: int
) -> tuple[tuple[Arm, int, int], ...]:
    """The arms interleaved by the recorded seed; a task is named by its position in the holdout."""
    runs = [(arm, seed, index) for arm in arms for seed in seeds for index in range(tasks)]
    return tuple(
        sorted(
            runs,
            key=lambda run: hashlib.sha256(f"{order_seed}|{run[0].value}|{run[1]}|{run[2]}".encode()).hexdigest(),
        )
    )


def _planned_search_executions(protocol: W7Protocol, tasks: int) -> int:
    return (1 + protocol.sample.candidates_per_search) * tasks


def campaign_plan(protocol: W7Protocol, manifest: CampaignManifest, *, experience: bool) -> dict[str, object]:
    """Order and expected executions against the caps; it makes no model call and reads no task."""
    arms = arms_of(experience)
    sample = protocol.sample
    classes = len(sample.task_classes)
    units = search_units(protocol, arms)
    per_partition = {
        SpendKind.SEARCH: classes * sample.search_tasks_per_class,
        SpendKind.ACQUISITION: classes * sample.acquisition_tasks_per_class,
    }
    searching = sum(_planned_search_executions(protocol, per_partition[kind]) for kind, _, _ in units)
    holdout_tasks = classes * sample.holdout_tasks_per_class
    order = holdout_order(manifest.order_seed, arms, sample.search_seeds, holdout_tasks)
    return {
        "arms": [arm.value for arm in arms],
        "dropped_arms": [arm.value for arm in Arm if arm not in arms],
        "search_order": [f"{kind.value}:{arm.value}:seed-{seed}" for kind, arm, seed in units],
        "holdout_order": [f"{arm.value}:seed-{seed}:task-{index}" for arm, seed, index in order],
        "expected_executions": {"search_and_acquisition": searching, "holdout": len(order)},
        "cap_executions": None if protocol.caps is None else protocol.caps.max_root_executions,
        "within_execution_cap": None
        if protocol.caps is None
        else searching + len(order) <= protocol.caps.max_root_executions,
    }


@dataclass(frozen=True, slots=True)
class CampaignResult:
    status: Literal["completed", "partial"]
    reason: str
    bundle: EvidenceBundle | None


class Campaign:
    """``holdout`` is called only after every search of every arm and seed is sealed."""

    def __init__(
        self,
        *,
        protocol: W7Protocol,
        manifest: CampaignManifest,
        datasets: Mapping[Partition, EvalDataset],
        holdout: Callable[[], EvalDataset],
        port: CampaignPort,
        git: GitProbe,
        state_dir: Path,
        root: Path,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._protocol = protocol
        self._manifest = manifest
        self._datasets = dict(datasets)
        self._holdout_source = holdout
        self._port = port
        self._git = git
        self._state = Path(state_dir)
        self._root = Path(root)
        self._clock = clock
        self._monotonic = monotonic

    def run(self) -> CampaignResult:
        """Start or continue. A halted campaign stays halted; a finished run is never repeated."""
        reasons = preflight(
            protocol=self._protocol,
            manifest=self._manifest,
            datasets=self._datasets,
            git=self._git,
            port=self._port,
            root=self._root,
        )
        if reasons:
            raise CampaignRefused(reasons)
        self._journal = CampaignJournal(self._state / "journal.jsonl")
        opened = self._open()
        halted = self._journal.first("halted")
        if halted is not None:
            return CampaignResult("partial", str(halted.payload["reason"]), None)
        warm_up = self._port.warm_up()
        if warm_up is not None:
            number = len(self._journal.records("warm_up")) + 1
            self._journal.append("warm_up", f"process-{number}", dict(warm_up))
        self._arms = arms_of(opened["experience_consent"] is not None)
        self._consent = opened["experience_consent"]
        self._accounting, self._scope = self._budget(datetime.fromisoformat(str(opened["started_at"])))
        try:
            for unit in search_units(self._protocol, self._arms):
                self._search(*unit)
            if self._journal.first("all_searches_sealed") is None:
                self._journal.append("all_searches_sealed", "campaign", {})
            holdout = self._open_holdout()
            order = holdout_order(
                self._manifest.order_seed, self._arms, self._protocol.sample.search_seeds, len(holdout.scenarios)
            )
            total = len(self._protocol.sample.search_seeds) * len(holdout.scenarios)
            for arm, seed, index in order:
                self._task(arm, seed, holdout.scenarios[index], total)
        except _Halt as halt:
            return self._partial(str(halt), halt.calls)
        return CampaignResult("completed", "", self._bundle(holdout))

    # -- opening ------------------------------------------------------------------------------

    def _open(self) -> Mapping[str, object]:
        bindings: dict[str, object] = {
            "protocol_digest": self._protocol.digest,
            "code_sha": self._protocol.code_sha,
            "manifest_digest": stable_payload_hash(self._manifest.model_dump(mode="json")),
            "datasets": [pin.model_dump(mode="json") for pin in self._protocol.datasets],
        }
        record = self._journal.first("opened")
        if record is None:
            consent = self._port.experience_consent()
            payload = {**bindings, "started_at": self._clock().isoformat(), "experience_consent": consent}
            return self._journal.append("opened", "campaign", payload).payload
        changed = tuple(
            f"the journal was opened with another {name}" for name in bindings if record.payload[name] != bindings[name]
        )
        if changed:
            raise CampaignRefused(changed)
        return record.payload

    def _budget(self, started: datetime) -> tuple[ExecutionAggregateAccounting, AccountingScope]:
        caps = self._protocol.caps
        assert caps is not None and self._protocol.model is not None
        self._state.mkdir(parents=True, exist_ok=True)
        accounting = build_owner_accounting(db_path=self._state / "campaign-accounting.sqlite")
        scope = AccountingScope(self._protocol.tenant_id, _ACCOUNTING_WORKSPACE, self._protocol.protocol_id)
        accounting.open_scope(
            scope,
            AccountingLimits(
                max_executions=caps.max_root_executions,
                token_allowance=float(caps.max_tokens),
                monetary_allowance=caps.max_monetary,
                deadline_at=started + timedelta(hours=caps.max_wall_clock_hours),
            ),
        )
        table = load_price_table(
            self._root / self._manifest.price_table, expected_digest=self._manifest.price_table_digest
        )
        price = table.price_for(self._protocol.model.model_id, self._manifest.provider)
        assert price is not None
        self._cost_ceiling = (
            self._manifest.execution_token_ceiling * max(price.input_per_1k, price.output_per_1k) / 1000.0
        )
        self._deadline = started + timedelta(hours=caps.max_wall_clock_hours)
        return accounting, scope

    def _admit(self, keys: tuple[str, ...]) -> None:
        """Reserve every execution at its upper bound before anything runs."""
        for key in keys:
            try:
                self._accounting.reserve(
                    self._scope,
                    key,
                    tokens=float(self._manifest.execution_token_ceiling),
                    monetary=self._cost_ceiling,
                    now=self._clock(),
                )
            except AggregateAccountingRefused as exc:
                raise _Halt(f"cap reached: {exc.refusal.value}") from exc

    def _settle(self, keys: tuple[str, ...], tokens: float | None, monetary: float | None, wall: float) -> None:
        """Known consumption replaces the bound; unknown consumption stays charged at the bound."""
        if tokens is None or monetary is None:
            return
        count = len(keys)
        for key in keys:
            self._accounting.reconcile_reported(
                self._scope, key, tokens / count, monetary / count, wall_seconds=wall / count, parallel_work=1
            )

    def _attempt(self, key: str) -> int:
        """The next attempt number; an attempt left open by a restart was lost."""
        started = len(self._journal.records("started", key))
        if started > len(self._journal.records("lost", key)):
            self._journal.append("lost", key, {"reason": "interrupted"})
        return started + 1

    # -- searches -----------------------------------------------------------------------------

    def _search(self, kind: SpendKind, arm: Arm, seed: int) -> None:
        key = f"{kind.value}:{arm.value}:seed-{seed}"
        if self._journal.first("search_sealed", key) is not None:
            return
        partition = Partition.SEARCH if kind is SpendKind.SEARCH else Partition.ACQUISITION
        dataset = self._datasets[partition]
        planned = _planned_search_executions(self._protocol, len(dataset.scenarios))
        model = self._protocol.model
        assert model is not None
        while (attempt := self._attempt(key)) <= MAX_ATTEMPTS:
            experienced = arm is Arm.ADAPTIVE_EXPERIENCE
            if experienced and self._port.experience_consent() != self._consent:
                raise _Halt("Memory consent of the experience arm is no longer live")
            self._journal.append("started", key, {"attempt": attempt})
            slots = tuple(f"{key}#{attempt}:{index}" for index in range(planned))
            self._admit(slots)
            request = SearchRequest(
                kind=kind,
                arm=arm,
                seed=seed,
                attempt=attempt,
                tenant_id=self._protocol.tenant_id,
                dataset=dataset,
                candidates=self._protocol.sample.candidates_per_search,
                model=model,
                limits=SearchLimits(
                    max_executions=planned,
                    max_tokens=planned * self._manifest.execution_token_ceiling,
                    max_monetary=planned * self._cost_ceiling,
                    deadline_at=self._deadline,
                ),
                state_dir=self._state / "units" / f"{kind.value}-{arm.value}-{seed}-{attempt}",
                experience_dir=self._experience_workspace(kind, seed, attempt) if experienced else None,
            )
            began = self._monotonic()
            try:
                outcome = self._port.search(request)
            except InfrastructureLost as lost:
                self._journal.append("lost", key, _lost_payload(lost))
                continue
            self._settle(slots, outcome.tokens, outcome.monetary, self._monotonic() - began)
            if not ended_normally(
                outcome.status,
                outcome.stop_reason,
                outcome.allocation_stop_reason,
                every_arm_ran=outcome.executions == planned,
            ):
                reason = f"{key} did not end normally ({outcome.status}/{outcome.stop_reason}); nothing sealed"
                raise _Halt(reason, outcome.calls)
            self._journal.append(
                "search_sealed",
                key,
                {
                    "kind": kind.value,
                    "arm": arm.value,
                    "seed": seed,
                    "attempt": attempt,
                    "outcome": outcome.model_dump(mode="json"),
                },
            )
            if outcome.executions is not None and outcome.executions > planned:
                raise _Halt(f"{key} ran more executions than it was granted")
            return
        raise _Halt(f"{key} was lost twice")

    def _experience_workspace(self, kind: SpendKind, seed: int, attempt: int) -> Path:
        """This attempt's own experience records; a search starts from the sealed acquisition's."""
        root = self._state / "experience" / f"seed-{seed}"
        workspace = root / f"{kind.value}-{attempt}"
        if kind is SpendKind.SEARCH:
            key = f"{SpendKind.ACQUISITION.value}:{Arm.ADAPTIVE_EXPERIENCE.value}:seed-{seed}"
            sealed = self._journal.first("search_sealed", key)
            assert sealed is not None
            source = root / f"{SpendKind.ACQUISITION.value}-{sealed.payload['attempt']}"
            if source.is_dir():
                shutil.copytree(source, workspace)
        return workspace

    def _open_holdout(self) -> EvalDataset:
        try:
            holdout = self._holdout_source()
        except OSError as exc:
            # Not a halt: the sealed searches stay and the run resumes once the file is released.
            number = len(self._journal.records("holdout_unavailable")) + 1
            cause = type(exc).__name__
            self._journal.append("holdout_unavailable", f"attempt-{number}", {"reason": cause})
            raise CampaignRefused((f"the holdout is not available ({cause}); the run can be resumed",)) from exc
        problems = check_datasets(self._protocol, {**self._datasets, Partition.HOLDOUT: holdout})
        if problems or holdout.content_digest != self._manifest.holdout_content_digest:
            raise CampaignRefused(problems or ("the holdout does not match its published digest",))
        return holdout

    # -- holdout ------------------------------------------------------------------------------

    def _configuration(self, arm: Arm, seed: int) -> Configuration | None:
        if arm is Arm.BASELINE:
            return None
        record = self._journal.first("search_sealed", f"{SpendKind.SEARCH.value}:{arm.value}:seed-{seed}")
        assert record is not None
        return SearchOutcome.model_validate_json(json.dumps(record.payload["outcome"])).selected

    def _task(self, arm: Arm, seed: int, scenario: EvalScenario, arm_total: int) -> None:
        key = f"task:{arm.value}:seed-{seed}:{scenario.scenario_id}"
        if self._journal.first("task_finished", key) is not None:
            return
        model = self._protocol.model
        assert model is not None
        attempt = self._attempt(key)
        while attempt <= MAX_ATTEMPTS:
            self._halt_on_losses(arm, arm_total)
            self._journal.append("started", key, {"attempt": attempt, "arm": arm.value})
            slot = (f"{key}#{attempt}",)
            self._admit(slot)
            request = TaskRequest(
                arm=arm,
                seed=seed,
                attempt=attempt,
                tenant_id=self._protocol.tenant_id,
                scenario=scenario,
                configuration=self._configuration(arm, seed),
                model=model,
                token_ceiling=self._manifest.execution_token_ceiling,
            )
            began = self._monotonic()
            try:
                outcome = self._port.run_task(request)
            except InfrastructureLost as lost:
                self._journal.append("lost", key, _lost_payload(lost))
                self._halt_on_losses(arm, arm_total)
                attempt = self._attempt(key)
                continue
            self._finish_task(key, arm, seed, scenario.scenario_id, attempt, outcome)
            self._settle(slot, outcome.tokens, outcome.cost, self._monotonic() - began)
            return
        # Lost on both attempts: no verdict; recorded as a failed run with unknown readings.
        lost = TaskOutcome(
            output_text="",
            cost=None,
            latency_ms=None,
            tokens=None,
            error="infrastructure_lost",
            human_interventions=None,
        )
        self._finish_task(key, arm, seed, scenario.scenario_id, MAX_ATTEMPTS, lost)

    def _halt_on_losses(self, arm: Arm, arm_total: int) -> None:
        lost = {item.key for item in self._journal.records("lost") if item.key.startswith(f"task:{arm.value}:")}
        if len(lost) / arm_total > MAX_LOST_SHARE:
            raise _Halt(f"more than {MAX_LOST_SHARE:.0%} of the {arm.value} runs were lost")

    def _finish_task(self, key: str, arm: Arm, seed: int, scenario_id: str, attempt: int, outcome: TaskOutcome) -> None:
        # The raw record holds the output, never the task input or expectation; the journal holds no content.
        raw = outcome.model_dump_json().encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        directory = self._state / "raw"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{digest}.json").write_bytes(raw)
        self._journal.append(
            "task_finished",
            key,
            {"arm": arm.value, "seed": seed, "scenario_id": scenario_id, "attempt": attempt, "raw_digest": digest},
        )

    def _raw(self, arm: Arm, seed: int, scenario_id: str) -> TaskOutcome:
        key = f"task:{arm.value}:seed-{seed}:{scenario_id}"
        record = self._journal.first("task_finished", key)
        assert record is not None
        raw = (self._state / "raw" / f"{record.payload['raw_digest']}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != record.payload["raw_digest"]:
            raise CampaignRefused(("a raw record does not match its journal digest",))
        outcome = TaskOutcome.model_validate_json(raw)
        if self._journal.first("lost", key) is None:
            return outcome
        # A lost attempt also spent, by an unmeasured amount: the task's spend is unknown.
        return outcome.model_copy(update={"cost": None, "tokens": None})

    # -- results ------------------------------------------------------------------------------

    def _bundle(self, holdout: EvalDataset) -> EvidenceBundle:
        protocol = self._protocol
        model = protocol.model
        assert model is not None and protocol.code_sha is not None
        runs = []
        for arm in self._arms:
            for seed in protocol.sample.search_seeds:
                outcomes = {s.scenario_id: self._raw(arm, seed, s.scenario_id) for s in holdout.scenarios}
                agent, prompt, profile = self._port.revisions(arm, self._configuration(arm, seed))

                def replay(scenario: EvalScenario, _seed: int, found=outcomes) -> EvalSubjectOutput:
                    item = found[scenario.scenario_id]
                    return EvalSubjectOutput(**item.model_dump(exclude={"human_interventions", "calls"}))

                run = execute_eval_run(
                    dataset=holdout,
                    executor=replay,
                    registry=campaign_registry(self._port),
                    provenance=EvalRunProvenance(
                        tenant_id=protocol.tenant_id,
                        agent=agent,
                        model=EvalRevisionRef(ref_id=model.model_id, revision=model.revision),
                        prompt=prompt,
                        profile=profile,
                        code_sha=protocol.code_sha,
                        seed=seed,
                    ),
                )
                interventions = [item.human_interventions for item in outcomes.values()]
                total = None if None in interventions else sum(i for i in interventions if i is not None)
                runs.append(HoldoutRun(arm=arm, seed=seed, run=run, human_interventions=total))
        bundle = EvidenceBundle(
            protocol_digest=protocol.digest,
            evidence_class=self._port.evidence_class,
            root_composition_ref=self._port.root_composition_ref,
            holdout_runs=tuple(runs),
            spend=tuple(self._spend(*unit) for unit in search_units(protocol, self._arms)),
            dropped_arms=tuple(arm for arm in Arm if arm not in self._arms),
            cost_unit=cost_unit_of(self._manifest.price_ref),
        )
        check_evidence(protocol, {**self._datasets, Partition.HOLDOUT: holdout}, bundle)
        (self._state / "evidence.json").write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
        if self._journal.first("completed") is None:
            self._journal.append("completed", "campaign", {})
        return bundle

    def _spend(self, kind: SpendKind, arm: Arm, seed: int) -> Spend:
        key = f"{kind.value}:{arm.value}:seed-{seed}"
        record = self._journal.first("search_sealed", key)
        assert record is not None
        outcome = SearchOutcome.model_validate_json(json.dumps(record.payload["outcome"]))
        # A lost attempt also spent, by an unmeasured amount.
        known = self._journal.first("lost", key) is None
        return Spend(
            kind=kind,
            arm=arm,
            seed=seed,
            executions=outcome.executions if known else None,
            tokens=outcome.tokens if known else None,
            monetary=outcome.monetary if known else None,
            seen_scenario_ids=outcome.seen_scenario_ids,
            search=None if kind is SpendKind.ACQUISITION else _search_result(outcome),
        )

    def _partial(self, reason: str, calls: CallEvidence | None = None) -> CampaignResult:
        payload: dict[str, JsonValue] = {"reason": reason}
        if calls is not None:
            payload["calls"] = calls.model_dump(mode="json")
        self._journal.append("halted", "campaign", payload)
        partial = {
            "status": "partial",
            "reason": reason,
            "protocol_digest": self._protocol.digest,
            "searches_sealed": [item.key for item in self._journal.records("search_sealed")],
            "holdout_runs_finished": [item.key for item in self._journal.records("task_finished")],
        }
        unit = cost_unit_of(self._manifest.price_ref)
        if unit is not None:
            partial["cost_unit"] = unit
        (self._state / "partial.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")
        return CampaignResult("partial", reason, None)


# Class-fit check of protocol section 1: every admitted configuration over the search partition. It runs
# the search tasks on the canonical LAB path with the pinned model and grades them with the campaign's
# evaluators. It is never a measured run: no journal, no budget of the campaign, no holdout, and the
# record carries counts and latency only, no task content.


def _class_fit_task(port: CampaignPort, request: TaskRequest) -> TaskOutcome:
    try:
        return port.run_task(request)
    except InfrastructureLost:
        return TaskOutcome(
            output_text="",
            cost=None,
            latency_ms=None,
            tokens=None,
            error="infrastructure_lost",
            human_interventions=0,
        )


def run_class_fit(
    port: CampaignPort,
    *,
    tenant_id: str,
    model: ModelSettings,
    dataset: EvalDataset,
    token_ceiling: int,
    code_sha: str = "0" * 40,
) -> dict[str, JsonValue]:
    """``dataset`` is the search partition; the caller checks that against its pin."""
    results: list[dict[str, JsonValue]] = []
    for merge, width in product(MergeStrategy, (None, *W2_ALLOWED_MAX_PARALLEL_NODES)):
        if merge not in (MergeStrategy.CONCAT, MergeStrategy.LAST_WINS):
            continue
        baseline = merge is MergeStrategy.CONCAT and width is None
        configuration = None if baseline else Configuration(merge_strategy=merge.value, max_parallel_nodes=width)
        outcomes = {
            scenario.scenario_id: _class_fit_task(
                port,
                TaskRequest(
                    arm=Arm.BASELINE,
                    seed=0,
                    attempt=1,
                    tenant_id=tenant_id,
                    scenario=scenario,
                    configuration=configuration,
                    model=model,
                    token_ceiling=token_ceiling,
                ),
            )
            for scenario in dataset.scenarios
        }

        def replay(scenario: EvalScenario, _seed: int, found=outcomes) -> EvalSubjectOutput:
            return EvalSubjectOutput(**found[scenario.scenario_id].model_dump(exclude={"human_interventions", "calls"}))

        agent, prompt, profile = port.revisions(Arm.BASELINE, configuration)
        successes = execute_eval_run(
            dataset=dataset,
            executor=replay,
            registry=campaign_registry(port),
            provenance=EvalRunProvenance(
                tenant_id=tenant_id,
                agent=agent,
                model=EvalRevisionRef(ref_id=model.model_id, revision=model.revision),
                prompt=prompt,
                profile=profile,
                code_sha=code_sha,
                seed=0,
            ),
        ).scenario_successes()
        for name in sorted({str(task_class(scenario)) for scenario in dataset.scenarios}):
            ids = [s.scenario_id for s in dataset.scenarios if str(task_class(s)) == name]
            latencies = [outcomes[i].latency_ms for i in ids]
            known = [value for value in latencies if value is not None]
            results.append(
                {
                    "task_class": name,
                    "merge_strategy": merge.value,
                    "max_parallel_nodes": width,
                    "tasks": len(ids),
                    "passed": sum(successes[i] for i in ids),
                    "errors": [*sorted({error for i in ids if (error := outcomes[i].error) is not None})],
                    "mean_latency_ms": sum(known) / len(known) if len(known) == len(ids) else None,
                }
            )
    rows: list[JsonValue] = [*results]
    return {
        "kind": "class_fit",
        "measured_run": False,
        "partition": "search",
        "dataset_digest": dataset.content_digest,
        "model_id": model.model_id,
        "model_revision": model.revision,
        "results": rows,
    }
