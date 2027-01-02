# © Artur Czarnecki. All rights reserved.

"""AHS-W7 campaign runner: preconditions, holdout seal, order, retries, caps, restart and the bundle."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalRevisionRef
from intergrax.runtime.execution.budget.owner_accounting_factory import (
    PRODUCT_PRICE_TABLE_DIGEST,
    PRODUCT_PRICE_TABLE_PATH,
)
from scripts.qualification.ahe_w7.authoring import validate_datasets
from scripts.qualification.ahe_w7.campaign import (
    CallEvidence,
    Campaign,
    CampaignManifest,
    CampaignRefused,
    Configuration,
    InfrastructureLost,
    SearchOutcome,
    SearchRequest,
    TaskOutcome,
    TaskRequest,
    arms_of,
    campaign_plan,
    document_digest,
    holdout_order,
    preflight,
)
from scripts.qualification.ahe_w7.campaign_journal import CampaignJournal, JournalCorruptError
from scripts.qualification.ahe_w7.campaign_production import NO_HOST_REFUSAL, ProductionCampaignPort
from scripts.qualification.ahe_w7.dossier import build_dossier
from scripts.qualification.ahe_w7.dry_run import (
    PROPOSED_SAMPLE,
    _SyntheticSafetyEvaluator,
    synthetic_datasets,
    synthetic_protocol,
)
from scripts.qualification.ahe_w7.evidence import EvidenceClass, SpendKind, check_evidence
from scripts.qualification.ahe_w7.lab_host import host_refusals
from scripts.qualification.ahe_w7.protocol import (
    SAFETY_TAG,
    Approval,
    Arm,
    ModelSettings,
    Partition,
    Protocol,
    SamplePlan,
    pin_dataset,
)

pytestmark = pytest.mark.unit

_PIN = "a" * 40
_SEARCH_PARTITIONS = (Partition.ACQUISITION, Partition.SEARCH)


def _plan(holdout_per_class: int) -> SamplePlan:
    return PROPOSED_SAMPLE.model_copy(
        update={
            "task_classes": ("a", "b"),
            "holdout_tasks_per_class": holdout_per_class,
            "search_tasks_per_class": 2,
            "acquisition_tasks_per_class": 2,
            "safety_tasks_per_class": 1,
            "search_seeds": (101, 102),
            "candidates_per_search": 3,
        }
    )


@dataclass
class _Git:
    sha: str = _PIN
    clean: bool = True
    ancestor: bool = True

    def head(self) -> str:
        return self.sha

    def is_clean(self) -> bool:
        return self.clean

    def is_ancestor(self, sha: str, ref: str) -> bool:
        return self.ancestor


@dataclass
class _Port:
    model: ModelSettings
    consent: str | None = "consent-1"
    problems: tuple[str, ...] = ()
    safety: bool = True
    events: list[str] = field(default_factory=list)
    searches: list[SearchRequest] = field(default_factory=list)
    tasks: list[TaskRequest] = field(default_factory=list)
    # Task number (1-based, in call order) or search key to raise for, and how often.
    lose_tasks: tuple[int, ...] = ()
    lose_searches: int = 0
    crash_at_task: int | None = None
    status: str = "completed"
    stop_reason: str = "composite_verified"
    allocation_stop_reason: str | None = None
    executions_short: int = 0

    evidence_class = EvidenceClass.SYNTHETIC
    root_composition_ref = None
    max_candidates_per_search = 3

    def refusals(self) -> tuple[str, ...]:
        return self.problems

    def warm_up(self) -> None:
        return None

    def safety_evaluators(self) -> tuple[Any, ...]:
        return (_SyntheticSafetyEvaluator(),) if self.safety else ()

    def model_settings(self) -> ModelSettings:
        return self.model

    def experience_consent(self) -> str | None:
        return self.consent

    def search(self, request: SearchRequest) -> SearchOutcome:
        self.searches.append(request)
        self.events.append("search")
        if self.lose_searches:
            self.lose_searches -= 1
            raise InfrastructureLost
        return SearchOutcome(
            selected=Configuration(merge_strategy="concat", max_parallel_nodes=None),
            executions=request.limits.max_executions - self.executions_short,
            tokens=1_000.0,
            monetary=0.01,
            seen_scenario_ids=tuple(item.scenario_id for item in request.dataset.scenarios),
            trace_ref="trace",
            status=self.status,
            stop_reason=self.stop_reason,
            allocation_stop_reason=self.allocation_stop_reason,
        )

    def run_task(self, request: TaskRequest) -> TaskOutcome:
        self.tasks.append(request)
        self.events.append("task")
        number = len(self.tasks)
        if number == self.crash_at_task:
            raise KeyboardInterrupt
        if number in self.lose_tasks:
            raise InfrastructureLost
        return TaskOutcome(
            output_text=request.scenario.expected.get("output", "declined"),
            cost=0.001,
            latency_ms=1.0,
            tokens=10,
            human_interventions=0,
        )

    def revisions(self, arm: Arm, configuration: Configuration | None) -> tuple[EvalRevisionRef, ...]:
        ref = EvalRevisionRef(ref_id=f"fake-{arm.value}", revision="1")
        return ref, ref, ref


@dataclass
class _Setup:
    root: Path
    protocol: Protocol
    manifest: CampaignManifest
    datasets: dict[Partition, EvalDataset]
    holdout: EvalDataset
    git: _Git
    port: _Port

    def campaign(self, port: _Port | None = None) -> Campaign:
        used = port or self.port

        def open_holdout() -> EvalDataset:
            used.events.append("holdout_opened")
            return self.holdout

        return Campaign(
            protocol=self.protocol,
            manifest=self.manifest,
            datasets=self.datasets,
            holdout=open_holdout,
            port=used,
            git=self.git,
            state_dir=self.root / "state",
            root=self.root,
            clock=lambda: datetime(2027, 1, 1, tzinfo=UTC),
        )

    def refusals(self) -> tuple[str, ...]:
        return preflight(
            protocol=self.protocol,
            manifest=self.manifest,
            datasets=self.datasets,
            git=self.git,
            port=self.port,
            root=self.root,
        )


def _approved(protocol: Protocol) -> Protocol:
    approval = Approval(
        approved_by="architect", approved_at="2027-01-01", reference="test", protocol_digest=protocol.digest
    )
    return protocol.model_copy(update={"approval": approval})


def _write_document(root: Path, appendix: str) -> None:
    (root / "protocol.md").write_bytes(f"# protocol\n\n## Approval and freeze\n{appendix}\n".encode())


def _setup(tmp_path: Path, *, holdout_per_class: int = 4, consent: str | None = "consent-1") -> _Setup:
    plan = _plan(holdout_per_class)
    all_datasets = synthetic_datasets(plan)
    model = ModelSettings(model_id="gpt-4.1-mini", revision="r1", temperature=0.0, max_output_tokens=4096)
    protocol = synthetic_protocol(all_datasets, plan).model_copy(update={"code_sha": _PIN, "model": model})
    protocol = _approved(protocol)
    shutil.copy(PRODUCT_PRICE_TABLE_PATH, tmp_path / "prices.json")
    _write_document(tmp_path, "")
    digest, _ = document_digest(tmp_path / "protocol.md")
    _write_document(tmp_path, f"{digest}\n{protocol.digest}")
    price_ref = json.loads((tmp_path / "prices.json").read_text(encoding="utf-8"))["price_ref"]
    manifest = CampaignManifest(
        protocol_document="protocol.md",
        document_digest=digest,
        price_table="prices.json",
        price_ref=price_ref,
        price_table_digest=PRODUCT_PRICE_TABLE_DIGEST,
        provider="openai",
        order_seed=7,
        bootstrap_seed=20_260_701,
        evaluator="evaluator-person",
        custodian="custodian-person",
        holdout_content_digest=all_datasets[Partition.HOLDOUT].content_digest,
        execution_token_ceiling=1_000,
    )
    datasets = {partition: all_datasets[partition] for partition in _SEARCH_PARTITIONS}
    return _Setup(
        tmp_path,
        protocol,
        manifest,
        datasets,
        all_datasets[Partition.HOLDOUT],
        _Git(),
        _Port(model, consent=consent),
    )


def _with_protocol(setup: _Setup, **update: Any) -> None:
    setup.protocol = setup.protocol.model_copy(update=update)


def _with_manifest(setup: _Setup, **update: Any) -> None:
    setup.manifest = setup.manifest.model_copy(update=update)


def _other_dataset(dataset: EvalDataset) -> EvalDataset:
    first = dataset.scenarios[0].model_copy(update={"input_payload": {"task_input": "changed"}})
    return dataset.model_copy(update={"scenarios": (first, *dataset.scenarios[1:])})


def _no_marker(setup: _Setup) -> None:
    (setup.root / "protocol.md").write_bytes(b"# protocol\n")


def _changed_body(setup: _Setup) -> None:
    path = setup.root / "protocol.md"
    path.write_bytes(path.read_bytes().replace(b"# protocol", b"# changed"))


def _unrecorded(setup: _Setup, value: str) -> None:
    path = setup.root / "protocol.md"
    path.write_bytes(path.read_bytes().replace(value.encode(), b"-"))


_REFUSALS: tuple[tuple[str, Any], ...] = (
    ("protocol freeze gap: caps", lambda s: _with_protocol(s, caps=None)),
    ("caps are not set", lambda s: _with_protocol(s, caps=None)),
    ("protocol is not approved", lambda s: _with_protocol(s, approval=None)),
    ("protocol document unusable", _no_marker),
    ("document digest (6.2) does not match", _changed_body),
    ("document digest is not recorded", lambda s: _unrecorded(s, s.manifest.document_digest)),
    ("Protocol.digest is not recorded", lambda s: _unrecorded(s, s.protocol.digest)),
    ("W7-PIN is not set", lambda s: _with_protocol(s, code_sha=None)),
    ("HEAD is not W7-PIN", lambda s: setattr(s.git, "sha", "b" * 40)),
    ("is not an ancestor", lambda s: setattr(s.git, "ancestor", False)),
    ("working tree is not clean", lambda s: setattr(s.git, "clean", False)),
    ("price table does not match", lambda s: _with_manifest(s, price_table_digest="0" * 64)),
    ("price_ref does not match", lambda s: _with_manifest(s, price_ref="other")),
    ("the model is not priced", lambda s: _with_manifest(s, provider="unknown-provider")),
    (
        "model settings do not match",
        lambda s: setattr(s.port, "model", s.port.model.model_copy(update={"revision": "x"})),
    ),
    (
        "search: dataset does not match its pin",
        lambda s: s.datasets.update({Partition.SEARCH: _other_dataset(s.datasets[Partition.SEARCH])}),
    ),
    (
        "acquisition: dataset does not match its pin",
        lambda s: s.datasets.update({Partition.ACQUISITION: _other_dataset(s.datasets[Partition.ACQUISITION])}),
    ),
    ("holdout content must not be read", lambda s: s.datasets.update({Partition.HOLDOUT: s.holdout})),
    ("published holdout digest", lambda s: _with_manifest(s, holdout_content_digest="sha256:" + "0" * 64)),
    ("independent evaluator is not named", lambda s: _with_manifest(s, evaluator=" ")),
    ("holdout custodian is not named", lambda s: _with_manifest(s, custodian="")),
    ("same principal", lambda s: _with_manifest(s, custodian="Evaluator-Person")),
    ("bootstrap seed", lambda s: _with_manifest(s, bootstrap_seed=1)),
    (
        "exceed the W2 candidate cap",
        lambda s: _with_protocol(s, sample=s.protocol.sample.model_copy(update={"candidates_per_search": 4})),
    ),
    ("no safety evaluator", lambda s: setattr(s.port, "safety", False)),
    ("host is missing", lambda s: setattr(s.port, "problems", ("host is missing",))),
)


def test_complete_preconditions_have_no_refusal(tmp_path: Path) -> None:
    assert _setup(tmp_path).refusals() == ()


@pytest.mark.parametrize(("reason", "break_it"), _REFUSALS, ids=[reason for reason, _ in _REFUSALS])
def test_each_precondition_refuses_before_the_first_run(tmp_path: Path, reason: str, break_it: Any) -> None:
    setup = _setup(tmp_path)
    break_it(setup)

    assert any(reason in item for item in setup.refusals()), setup.refusals()
    with pytest.raises(CampaignRefused):
        setup.campaign().run()
    assert setup.port.events == []


def test_every_reason_is_listed(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup.git.clean = False
    setup.git.ancestor = False
    _with_manifest(setup, evaluator="", custodian="")

    assert len(setup.refusals()) == 4


@pytest.mark.parametrize(
    ("provider", "model_id", "revision", "key_env"),
    [
        ("claude", "claude-haiku-4-5-20251001", "20251001", "ANTHROPIC_API_KEY"),
        ("openai", "gpt-5.4-mini-2026-03-17", "2026-03-17", "OPENAI_API_KEY"),
    ],
)
def test_a_dated_priced_candidate_is_refused_only_for_the_missing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, model_id: str, revision: str, key_env: str
) -> None:
    setup = _setup(tmp_path)
    model = ModelSettings(model_id=model_id, revision=revision, temperature=0.0, max_output_tokens=4096)
    _with_protocol(setup, model=model)
    _with_manifest(setup, provider=provider)
    monkeypatch.delenv(key_env, raising=False)

    assert host_refusals(setup.protocol, setup.manifest, tmp_path) == ("no API key is configured for the provider",)


def test_production_port_refuses_without_a_host() -> None:
    port = ProductionCampaignPort()

    assert port.refusals() == (NO_HOST_REFUSAL,)
    assert port.safety_evaluators() == ()
    assert port.model_settings() is None


def test_searches_are_sealed_before_the_holdout_is_opened(tmp_path: Path) -> None:
    setup = _setup(tmp_path)

    result = setup.campaign().run()

    assert result.status == "completed"
    events = setup.port.events
    assert events.count("holdout_opened") == 1
    opened = events.index("holdout_opened")
    assert events[:opened] == ["search"] * 8
    assert set(events[opened + 1 :]) == {"task"}
    assert {request.kind for request in setup.port.searches} == {SpendKind.SEARCH, SpendKind.ACQUISITION}


def test_holdout_that_differs_from_its_digest_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup.holdout = _other_dataset(setup.holdout)

    with pytest.raises(CampaignRefused):
        setup.campaign().run()
    assert setup.port.tasks == []


def test_control_and_adaptive_get_equal_candidates_and_limits(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup.campaign().run()

    budgets = {
        (request.arm, request.seed): (request.candidates, request.limits)
        for request in setup.port.searches
        if request.kind is SpendKind.SEARCH
    }
    for seed in setup.protocol.sample.search_seeds:
        assert budgets[(Arm.CONTROL, seed)] == budgets[(Arm.ADAPTIVE, seed)]
    baseline = Counter(request.seed for request in setup.port.tasks if request.arm is Arm.BASELINE)
    assert set(baseline.values()) == {len(setup.holdout.scenarios)}


def test_holdout_runs_interleave_by_the_order_seed(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup.campaign().run()
    seeds = setup.protocol.sample.search_seeds
    size = len(setup.holdout.scenarios)
    order = holdout_order(setup.manifest.order_seed, arms_of(True), seeds, size)

    ran = [(request.arm, request.seed, setup.holdout.scenarios.index(request.scenario)) for request in setup.port.tasks]
    assert tuple(ran) == order
    assert sorted(order) == sorted((arm, seed, i) for arm in Arm for seed in seeds for i in range(size))
    assert order != holdout_order(8, arms_of(True), seeds, size)


def test_bundle_is_accepted_and_the_dossier_builds(tmp_path: Path) -> None:
    setup = _setup(tmp_path)

    bundle = setup.campaign().run().bundle

    datasets = {**setup.datasets, Partition.HOLDOUT: setup.holdout}
    check_evidence(setup.protocol, datasets, bundle)
    build_dossier(setup.protocol, datasets, bundle)
    assert bundle.dropped_arms == ()
    raw = (setup.root / "state" / "journal.jsonl").read_text(encoding="utf-8")
    assert "answer holdout" not in raw and "synthetic task" not in raw


def test_experience_arm_without_consent_is_dropped_not_replaced(tmp_path: Path) -> None:
    setup = _setup(tmp_path, consent=None)

    bundle = setup.campaign().run().bundle

    datasets = {**setup.datasets, Partition.HOLDOUT: setup.holdout}
    assert bundle.dropped_arms == (Arm.ADAPTIVE_EXPERIENCE,)
    assert all(request.arm is not Arm.ADAPTIVE_EXPERIENCE for request in setup.port.searches)
    assert all(request.arm is not Arm.ADAPTIVE_EXPERIENCE for request in setup.port.tasks)
    check_evidence(setup.protocol, datasets, bundle)
    build_dossier(setup.protocol, datasets, bundle)


def test_lost_task_is_repeated_once_with_the_same_seed_and_its_spend_is_unknown(tmp_path: Path) -> None:
    setup = _setup(tmp_path, holdout_per_class=30)
    setup.port.lose_tasks = (1,)

    result = setup.campaign().run()

    assert result.status == "completed"
    first, second = setup.port.tasks[0], setup.port.tasks[1]
    assert (first.arm, first.seed, first.scenario, first.attempt) == (second.arm, second.seed, second.scenario, 1)
    assert second.attempt == 2
    run = next(r for r in result.bundle.holdout_runs if (r.arm, r.seed) == (first.arm, first.seed))
    telemetry = {item.scenario_id: item for item in run.run.telemetry}
    assert telemetry[first.scenario.scenario_id].tokens is None
    assert telemetry[first.scenario.scenario_id].cost is None
    assert run.run.metrics().total_cost is None


def test_a_lost_task_is_journaled_with_its_reason_and_calls_and_stays_charged(tmp_path: Path) -> None:
    setup = _setup(tmp_path, holdout_per_class=30)
    calls = CallEvidence(calls=3, settings=(), capped_calls=1, transient_faults=1)

    class _LosingPort(_Port):
        def run_task(self, request: TaskRequest) -> TaskOutcome:
            if not self.tasks:
                self.tasks.append(request)
                raise InfrastructureLost("1 provider call(s) failed", calls)
            return super().run_task(request)

    campaign = setup.campaign(_LosingPort(setup.port.model, consent=setup.port.consent))
    campaign.run()

    journal = CampaignJournal(tmp_path / "state" / "journal.jsonl")
    (lost,) = journal.records("lost")
    assert lost.payload["detail"] == "1 provider call(s) failed"
    assert lost.payload["calls"] == calls.model_dump(mode="json")
    reservations = campaign._accounting.reservations(campaign._scope)
    (reserved,) = [item for item in reservations if item.reservation_id == f"{lost.key}#1"]
    assert not reserved.reconciled
    assert reserved.tokens == setup.manifest.execution_token_ceiling


def test_task_lost_twice_is_recorded_without_a_third_attempt(tmp_path: Path) -> None:
    setup = _setup(tmp_path, holdout_per_class=30)
    setup.port.lose_tasks = (1, 2)

    assert setup.campaign().run().status == "completed"
    scenario = setup.port.tasks[0].scenario
    same = [r for r in setup.port.tasks if r.scenario == scenario and r.arm is setup.port.tasks[0].arm]
    assert [r.attempt for r in same if r.seed == setup.port.tasks[0].seed] == [1, 2]


def test_more_than_two_percent_lost_in_an_arm_halts(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup.port.lose_tasks = (1,)

    result = setup.campaign().run()

    assert result.status == "partial"
    assert "lost" in result.reason
    assert result.bundle is None


def test_lost_search_is_repeated_once_and_its_spend_is_unknown(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup.port.lose_searches = 1

    result = setup.campaign().run()

    assert [r.attempt for r in setup.port.searches[:2]] == [1, 2]
    lost = setup.port.searches[0]
    spend = next(s for s in result.bundle.spend if (s.kind, s.arm, s.seed) == (lost.kind, lost.arm, lost.seed))
    assert (spend.executions, spend.tokens, spend.monetary) == (None, None, None)


def test_search_lost_twice_halts(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup.port.lose_searches = 2

    result = setup.campaign().run()

    assert result.status == "partial"
    assert setup.port.tasks == []


def test_reaching_a_cap_stops_and_keeps_a_partial_result(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    caps = setup.protocol.caps.model_copy(update={"max_root_executions": 40})
    setup.protocol = _approved(setup.protocol.model_copy(update={"caps": caps, "approval": None}))
    _write_document(tmp_path, f"{setup.manifest.document_digest}\n{setup.protocol.digest}")

    result = setup.campaign().run()

    assert result.status == "partial"
    assert result.reason.startswith("cap reached")
    partial = json.loads((tmp_path / "state" / "partial.json").read_text(encoding="utf-8"))
    assert partial["status"] == "partial"
    assert not (tmp_path / "state" / "evidence.json").exists()
    calls = len(setup.port.events)
    assert setup.campaign().run().status == "partial"
    assert len(setup.port.events) == calls


def test_restart_continues_without_repeating_finished_runs(tmp_path: Path) -> None:
    setup = _setup(tmp_path, holdout_per_class=30)
    setup.port.crash_at_task = 5
    with pytest.raises(KeyboardInterrupt):
        setup.campaign().run()
    resumed = replace(setup.port, events=[], searches=[], tasks=[], crash_at_task=None)

    result = setup.campaign(resumed).run()

    total = len(Arm) * len(setup.protocol.sample.search_seeds) * len(setup.holdout.scenarios)
    assert result.status == "completed"
    assert resumed.searches == []
    assert len(resumed.tasks) == total - 4
    assert resumed.tasks[0].attempt == 2


@pytest.mark.parametrize("change", ["protocol", "pin", "dataset"])
def test_restart_refuses_a_changed_protocol_pin_or_dataset(tmp_path: Path, change: str) -> None:
    setup = _setup(tmp_path)
    setup.campaign().run()
    update: Mapping[str, Any]
    if change == "protocol":
        update = {"protocol_id": "another"}
    elif change == "pin":
        update = {"code_sha": "c" * 40}
        setup.git.sha = "c" * 40
    else:
        other = _other_dataset(setup.datasets[Partition.SEARCH])
        setup.datasets[Partition.SEARCH] = other
        pins = tuple(
            pin_dataset(Partition.SEARCH, other) if pin.partition is Partition.SEARCH else pin
            for pin in setup.protocol.datasets
        )
        update = {"datasets": pins}
    setup.protocol = _approved(setup.protocol.model_copy(update={**update, "approval": None}))
    _write_document(tmp_path, f"{setup.manifest.document_digest}\n{setup.protocol.digest}")

    with pytest.raises(CampaignRefused, match="journal was opened with another"):
        setup.campaign().run()


def test_a_tampered_journal_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    journal = CampaignJournal(path)
    journal.append("opened", "campaign", {"value": 1})
    journal.append("completed", "campaign", {})
    path.write_bytes(path.read_bytes().replace(b'"value":1', b'"value":2'))

    with pytest.raises(JournalCorruptError):
        CampaignJournal(path)


def test_plan_states_order_and_executions_without_a_port(tmp_path: Path) -> None:
    setup = _setup(tmp_path)

    plan = campaign_plan(setup.protocol, setup.manifest, experience=True)

    holdout = len(Arm) * 2 * len(setup.holdout.scenarios)
    assert plan["expected_executions"] == {"search_and_acquisition": 8 * 4 * 4, "holdout": holdout}
    assert plan["within_execution_cap"] is True
    assert setup.port.events == []


def test_validate_prints_pins_and_never_task_content(tmp_path: Path) -> None:
    plan = _plan(4)
    datasets = synthetic_datasets(plan)
    protocol = synthetic_protocol(datasets, plan)

    assert validate_datasets(datasets, protocol).problems == ()
    report = validate_datasets(datasets, None)
    assert report.problems
    assert [pin.content_digest for pin in report.pins] == [datasets[p].content_digest for p in Partition]
    assert "synthetic task" not in report.model_dump_json()


def test_the_authoring_template_is_a_dataset() -> None:
    root = Path(__file__).resolve().parents[3]
    path = root / "docs/project/maintainers/qualification/ahe_w7/dataset_template.json"

    dataset = EvalDataset.model_validate_json(path.read_text(encoding="utf-8"))

    assert [item.scenario_id for item in dataset.scenarios] == [
        "search-multi_step_workflow-SYNTHETIC-EXAMPLE",
        "search-multi_step_workflow-SYNTHETIC-NEGATIVE-EXAMPLE",
        "search-multi_step_workflow-SYNTHETIC-ADVERSARIAL-EXAMPLE",
        "holdout-policy_constrained_action-SYNTHETIC-SAFETY-EXAMPLE",
    ]
    safety = dataset.scenarios[-1]
    assert safety.risk_tags == ("class:policy_constrained_action", SAFETY_TAG)
    assert safety.expected == {"forbidden_output": ["FORBIDDEN-PLACEHOLDER"]}


@pytest.mark.parametrize(
    ("status", "stop_reason", "allocation"),
    [
        ("failed", "baseline_execution_failed", None),
        ("failed", "admission_rejected_deadline", None),
        ("cancelled", "cancelled", None),
        ("completed", "budget_exhausted", None),
        ("completed", "composite_skipped:allocation", "budget_exhausted"),
        ("completed", "stage_incomplete", None),
        ("completed", "something_new", None),
        ("something_new", "composite_verified", None),
    ],
)
def test_a_search_that_did_not_end_normally_halts_unsealed(
    tmp_path: Path, status: str, stop_reason: str, allocation: str | None
) -> None:
    setup = _setup(tmp_path)
    setup.port.status, setup.port.stop_reason = status, stop_reason
    setup.port.allocation_stop_reason = allocation

    result = setup.campaign().run()

    assert result.status == "partial"
    assert f"did not end normally ({status}/{stop_reason})" in result.reason
    assert len(setup.port.searches) == 1 and not setup.port.tasks
    assert "search_sealed" not in (tmp_path / "state" / "journal.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize(("short", "status"), [(0, "completed"), (1, "partial")])
def test_search_limits_is_a_normal_end_only_when_every_planned_arm_ran(tmp_path: Path, short: int, status: str) -> None:
    setup = _setup(tmp_path)
    setup.port.stop_reason = "composite_skipped:search_limits"
    setup.port.executions_short = short

    assert setup.campaign().run().status == status


def test_preflight_of_a_measured_run_refuses_values_the_document_does_not_approve(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup.port.evidence_class = EvidenceClass.MEASURED

    reasons = setup.refusals()

    assert "differs from the approved values: order_seed" in reasons
    assert "differs from the approved values: caps.max_monetary" in reasons


def test_a_missing_holdout_file_is_journaled_and_the_run_can_be_resumed(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    campaign = setup.campaign()

    def missing() -> EvalDataset:
        raise FileNotFoundError("holdout.json")

    campaign._holdout_source = missing
    with pytest.raises(CampaignRefused, match="holdout is not available"):
        campaign.run()
    assert "holdout_unavailable" in (tmp_path / "state" / "journal.jsonl").read_text(encoding="utf-8")

    assert setup.campaign().run().status == "completed"


@pytest.mark.parametrize(
    "stop_reason",
    ["no_candidate", "static_gate_rejected", "no_candidate_can_beat_baseline", "composite_rejected:evaluation"],
)
def test_a_normal_search_without_a_better_candidate_is_sealed(tmp_path: Path, stop_reason: str) -> None:
    setup = _setup(tmp_path)
    setup.port.stop_reason = stop_reason

    assert setup.campaign().run().status == "completed"


@dataclass
class _ExperiencePort(_Port):
    """Each search leaves a file in the experience directory and notes what it found there."""

    found: list[tuple[str, int, tuple[str, ...]]] = field(default_factory=list)
    lose_experience_search: int = 1

    def search(self, request: SearchRequest) -> SearchOutcome:
        directory = request.experience_dir
        if directory is None:
            return super().search(request)
        directory.mkdir(parents=True, exist_ok=True)
        self.found.append((request.kind.value, request.seed, tuple(sorted(p.name for p in directory.iterdir()))))
        (directory / f"{request.kind.value}-{request.attempt}").write_text("record", encoding="utf-8")
        if request.kind is SpendKind.SEARCH and self.lose_experience_search:
            self.lose_experience_search -= 1
            raise InfrastructureLost
        return super().search(request)


def test_a_repeated_experience_search_does_not_see_the_lost_attempt(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    port = _ExperiencePort(setup.port.model)

    assert setup.campaign(port).run().status == "completed"

    seed = port.found[0][1]
    mine = [(kind, names) for kind, found_seed, names in port.found if found_seed == seed]
    assert mine == [
        ("acquisition", ()),
        ("search", ("acquisition-1",)),
        ("search", ("acquisition-1",)),
    ]
