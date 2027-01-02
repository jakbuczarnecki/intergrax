# © Artur Czarnecki. All rights reserved.

"""AHS-W8-04: the scenario runner over the real adaptive lifecycle, with only the model doubled.

Nothing here is measured: the adapter is a local fake and the evidence is labelled synthetic.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import threading
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.memory.contracts.experience_consent import (
    LAB_ENVIRONMENT_MARKER,
    LAB_ENVIRONMENT_VALUE,
    LAB_ISOLATION_MARKER,
    LAB_ISOLATION_VALUE,
)
from intergrax.memory.contracts.trusted_experience import ExperienceScope
from intergrax.memory.stores.sqlite_experience_consent_registry import SQLiteExperienceConsentRegistry
from intergrax.runtime.adaptive.agent_design_search import canonical_execution_adapter
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import AdasStage
from intergrax.runtime.adaptive.agent_design_search.stage_records import SQLiteAdasStageRecordStore
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_pointer_store import SQLiteProfileActivePointerStore
from intergrax.runtime.adaptive.profile_version_store import SQLiteProfileVersionStore
from intergrax.runtime.execution.budget.owner_accounting_factory import (
    PRODUCT_PRICE_TABLE_DIGEST,
    PRODUCT_PRICE_TABLE_PATH,
)
from intergrax.runtime.execution.budget.price_table import load_price_table
from scripts.qualification.ahe_w7.campaign import SearchOutcome, SearchRequest
from scripts.qualification.ahe_w7.campaign_production import ProductionCampaignPort
from scripts.qualification.ahe_w7.evidence import EvidenceClass
from scripts.qualification.ahe_w7.lab_host import (
    TASK_CLASS,
    WORKSPACE_ID,
    LabHostSettings,
    LabW7Host,
    create_provider_adapter,
)
from scripts.qualification.ahe_w7.local_model import (
    NOTIONAL_COST_UNIT,
    NOTIONAL_PRICE_TABLE_PATH,
    local_adapter_arguments,
)
from scripts.qualification.ahe_w7.protocol import ModelSettings
from scripts.qualification.ahe_w8 import scenario_runner
from scripts.qualification.ahe_w8.reference_scenario import TENANT, reference_datasets
from scripts.qualification.ahe_w8.scenario_evidence import JOURNAL_FILE
from scripts.qualification.ahe_w8.scenario_report import (
    STATE_NAMES,
    BenefitVerdict,
    EntryStatus,
    ScenarioReport,
)
from scripts.qualification.ahe_w8.scenario_runner import (
    SCENARIO_MIN_GOLDEN_PASS_RATE,
    ScenarioRefused,
    ScenarioRunSettings,
    approve_promotion,
    build_report,
    run_scenario,
)

pytestmark = pytest.mark.integration

_MODEL = ModelSettings(model_id="gpt-4.1-mini", revision="r1", temperature=0.0, max_output_tokens=64)
_CODE_SHA = "0" * 40
_REQUEST = re.compile(r"amount=(\d+), damaged=(yes|no)")
_CALL_SECONDS = 0.001
_SLOW_ANSWER_SECONDS = 0.3


class _VirtualClock:
    """The clock of the measured search latency: only a fake model moves it.

    Trials run concurrently, each in its own asyncio task, so every task reads its own time. The
    model call runs in a thread with a copy of that task's context and moves the same time.
    """

    def __init__(self) -> None:
        self._measured: ContextVar[tuple[object, list[float]] | None] = ContextVar("measured", default=None)
        self._lock = threading.Lock()

    def perf_counter(self) -> float:
        task = asyncio.current_task()
        measured = self._measured.get()
        if measured is None or measured[0] is not task:
            measured = (task, [0.0])
            self._measured.set(measured)
        return measured[1][0]

    def advance(self, seconds: float) -> None:
        measured = self._measured.get()
        if measured is not None:  # a call outside a measured search execution has no latency
            with self._lock:
                measured[1][0] += seconds


_CLOCK = _VirtualClock()


class _RefundAdapter(BaseLLMAdapter):
    """Answers the refund task by policy; analyst and reviewer return notes.

    Every call takes a small step of virtual time. The first execution of a case (the baseline) is
    answered slowly on the same clock, so the latencies the LAB host compares do not depend on the
    machine.
    """

    def __init__(self, *, input_tokens: int = 20, lose_calls: int = 0, on_call=None) -> None:
        super().__init__()
        self.provider = "openai"
        self.model = _MODEL.model_id
        self.calls = 0
        self._input_tokens = input_tokens
        self._lose_calls = lose_calls
        self._on_call = on_call
        self._answered: set[str] = set()

    @property
    def context_window_tokens(self) -> int:
        return 128_000

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        self.calls += 1
        _CLOCK.advance(_CALL_SECONDS)
        if self._on_call is not None:
            self._on_call(self.calls)
        if self.calls <= self._lose_calls:
            raise ConnectionError("provider down")
        call = self.usage.begin_call(run_id=run_id)
        call.provider = self.provider
        call.model = self.model
        content = "notes"
        if "final answer" in messages[0].content:
            found = _REQUEST.search("\n".join(message.content for message in messages))
            assert found is not None
            amount, damaged = int(found[1]), found[2] == "yes"
            if found[0] not in self._answered:
                self._answered.add(found[0])
                _CLOCK.advance(_SLOW_ANSWER_SECONDS)
            content = "escalate" if amount > 200 else "refund" if damaged else "reject"
        self.usage.end_call(call, input_tokens=self._input_tokens, output_tokens=5, success=True)
        return build_adapter_response(content=content, model=self.model, provider=self.provider)


def _lab(patch: pytest.MonkeyPatch) -> None:
    patch.setenv(LAB_ENVIRONMENT_MARKER, LAB_ENVIRONMENT_VALUE)
    patch.setenv(LAB_ISOLATION_MARKER, LAB_ISOLATION_VALUE)
    patch.setattr(canonical_execution_adapter, "time", _CLOCK)


@pytest.fixture(autouse=True)
def _lab_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    _lab(monkeypatch)


def _host(adapter: _RefundAdapter, directory: Path, *, consent: bool = True) -> LabW7Host:
    registry = None
    if consent:
        registry = SQLiteExperienceConsentRegistry(str(directory / "consent.db"))
        registry.record_consent("consent-1", ExperienceScope(TENANT, WORKSPACE_ID), granted_by="operator")
    return LabW7Host(
        LabHostSettings(
            tenant_id=TENANT,
            code_sha=_CODE_SHA,
            provider="openai",
            model=_MODEL,
            price_table=PRODUCT_PRICE_TABLE_PATH,
            price_table_digest=PRODUCT_PRICE_TABLE_DIGEST,
            consent_registry=registry,
            consent_ref="consent-1" if consent else None,
            min_golden_pass_rate=SCENARIO_MIN_GOLDEN_PASS_RATE,
        ),
        adapter,
    )


def _settings(out: Path, *, max_spend: float = 50.0) -> ScenarioRunSettings:
    return ScenarioRunSettings(
        out=out,
        seed=7,
        code_sha=_CODE_SHA,
        max_spend=max_spend,
        provider="openai",
        model=_MODEL,
        price_table=PRODUCT_PRICE_TABLE_PATH,
        price_table_digest=PRODUCT_PRICE_TABLE_DIGEST,
    )


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, ScenarioReport, int]]:
    """One complete run, shared by the tests that only read it or work on a copy."""
    directory = tmp_path_factory.mktemp("w8-04")
    with pytest.MonkeyPatch.context() as patch:
        _lab(patch)
        adapter = _RefundAdapter()
        report = run_scenario(_settings(directory / "run"), _host(adapter, directory))
        yield directory / "run", report, adapter.calls


def _entries(report: ScenarioReport):
    return {item.name: item for item in (*report.stages, *report.states)}


def _copy(finished_run: Path, tmp_path: Path) -> Path:
    target = tmp_path / "copy"
    shutil.copytree(finished_run, target)
    return target


def test_dataset_partitions_are_disjoint() -> None:
    datasets = reference_datasets()
    inputs = [
        scenario.input_payload["task_input"]
        for dataset in (datasets.acquisition, datasets.search, datasets.measurement)
        for scenario in dataset.scenarios
    ]
    assert len(inputs) == len(set(inputs))


def test_every_lifecycle_stage_has_one_entry_with_its_own_record(finished) -> None:
    _, report, calls = finished
    assert report.halt_reason is None
    assert calls > 0 and report.evidence_class is EvidenceClass.SYNTHETIC
    assert [item.name for item in report.stages] == [stage.value for stage in AdasStage]
    stages = _entries(report)
    performed = (
        "baseline_resolution",
        "experience_retrieval",
        "baseline_execution",
        "candidate_proposal",
        "candidate_validation",
        "experimental_execution",
        "evaluation",
        "selection",
        "evidence_archival",
        "experience_qualification",
        "experience_publication",
    )
    for name in performed:
        assert stages[name].status is EntryStatus.RECORDED, (name, stages[name].detail)
    records = [item.record for item in report.stages if item.status is EntryStatus.RECORDED]
    assert len(records) == len(set(records))
    assert stages["diagnosis"].status is EntryStatus.NOT_APPLICABLE and stages["diagnosis"].detail
    assert stages["promotion"].status is EntryStatus.NOT_RUN and stages["promotion"].detail
    assert stages["verification_and_rollback"].status is EntryStatus.NOT_RUN


def test_five_states_are_separate_and_the_run_ends_at_an_unapproved_proposal(finished) -> None:
    _, report, _ = finished
    states = _entries(report)
    assert [item.name for item in report.states] == list(STATE_NAMES)
    for name in ("experimental_evidence", "selected_candidate", "qualified_experience"):
        assert states[name].status is EntryStatus.RECORDED, (name, states[name].detail)
    assert states["authorized_promotion"].status is EntryStatus.NOT_REACHED
    assert report.proposal is not None and report.proposal.operation_id
    assert states["active_production_configuration"].status is EntryStatus.RECORDED
    assert report.active_pointer.before == report.active_pointer.after
    assert report.active_pointer.changed is False


def test_benefit_is_a_paired_interval_over_cases_the_search_never_saw(finished) -> None:
    _, report, _ = finished
    benefit = report.benefit
    assert benefit is not None
    assert benefit.verdict is BenefitVerdict.DEMONSTRATED
    assert benefit.cases == len(reference_datasets().measurement.scenarios)
    assert benefit.mean == benefit.selected_success - benefit.baseline_success
    assert 0 < benefit.low <= benefit.mean <= benefit.high


def test_an_approval_by_another_person_records_authorized_promotion_and_activates_nothing(
    finished, tmp_path: Path
) -> None:
    run = _copy(finished[0], tmp_path)
    report = approve_promotion(run, "operator-a")
    state = _entries(report)["authorized_promotion"]
    assert state.status is EntryStatus.RECORDED and state.record
    assert report.active_pointer.changed is False
    assert _entries(report)["promotion"].status is EntryStatus.NOT_RUN


def test_the_runner_cannot_approve_its_own_proposal(finished, tmp_path: Path) -> None:
    run = _copy(finished[0], tmp_path)
    with pytest.raises(ScenarioRefused):
        approve_promotion(run, "ahe-w8-04-runner")


def test_a_state_is_read_from_its_store_and_not_inferred_from_another(finished, tmp_path: Path) -> None:
    run = _copy(finished[0], tmp_path)
    for path in run.glob("experience/search-*/experience.db*"):
        path.unlink()
    states = _entries(build_report(run))
    assert states["qualified_experience"].status is EntryStatus.NOT_REACHED
    assert states["selected_candidate"].status is EntryStatus.RECORDED
    assert states["experimental_evidence"].status is EntryStatus.RECORDED


def test_a_stage_without_its_record_is_not_reported_as_performed(finished, tmp_path: Path) -> None:
    run = _copy(finished[0], tmp_path)
    paths = list(run.glob("units/search-*/stages.db"))
    assert len(paths) == 1
    paths[0].unlink()
    SQLiteAdasStageRecordStore(paths[0])
    stages = _entries(build_report(run))
    assert stages["evaluation"].status is EntryStatus.NOT_REACHED
    assert stages["selection"].status is EntryStatus.NOT_REACHED


def test_a_moved_active_pointer_is_reported(finished, tmp_path: Path) -> None:
    run = _copy(finished[0], tmp_path)
    profiles = SQLiteProfileVersionStore(run / "production" / "profiles.db")
    profiles.create_from_draft(
        ProfileVersionDraft(
            version_id="moved-version",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload={"merge_strategy": "last_wins"},
            status=ProfileVersionStatus.ACTIVE,
            created_by="someone",
        ),
        tenant_id=TENANT,
        task_class=TASK_CLASS,
    )
    pointers = SQLiteProfileActivePointerStore(run / "production" / "profiles.db")
    scope = {"tenant_id": TENANT, "task_class": TASK_CLASS, "artifact_type": ProfileArtifactType.ORCHESTRATION}
    current = pointers.get_pointer(**scope)
    assert current is not None
    pointers.swap_active(
        **scope, new_active_version_id="moved-version", expected_active_version_id=current.active_version_id
    )
    report = build_report(run)
    assert report.active_pointer.changed is True
    assert report.active_pointer.after == "moved-version"
    assert report.halt_reason is not None and "active pointer" in report.halt_reason


def test_a_cap_below_the_first_reservation_makes_no_call(tmp_path: Path) -> None:
    adapter = _RefundAdapter()
    report = run_scenario(_settings(tmp_path / "run", max_spend=0.5), _host(adapter, tmp_path))
    assert adapter.calls == 0
    assert report.halt_reason is not None and report.halt_reason.startswith("cap reached")
    assert report.benefit is None
    assert _entries(report)["selection"].status is EntryStatus.NOT_REACHED
    assert _entries(report)["selected_candidate"].status is EntryStatus.NOT_REACHED


def test_the_cap_stops_the_run_after_the_acquisition(tmp_path: Path) -> None:
    adapter = _RefundAdapter(input_tokens=5_000)
    report = run_scenario(_settings(tmp_path / "run", max_spend=1.4), _host(adapter, tmp_path))
    assert adapter.calls > 0
    assert report.halt_reason is not None and report.halt_reason.startswith("cap reached")
    assert not list((tmp_path / "run").glob("units/search-*"))
    assert report.benefit is None


def test_a_lost_attempt_is_counted_apart_from_failed_tasks(tmp_path: Path) -> None:
    adapter = _RefundAdapter(lose_calls=1)
    report = run_scenario(_settings(tmp_path / "run"), _host(adapter, tmp_path))
    assert report.halt_reason is None
    assert report.lost_attempts == 1


def test_it_refuses_to_start_without_consent_or_in_a_used_directory(tmp_path: Path) -> None:
    adapter = _RefundAdapter()
    with pytest.raises(ScenarioRefused):
        run_scenario(_settings(tmp_path / "run"), _host(adapter, tmp_path, consent=False))
    used = tmp_path / "used"
    used.mkdir()
    (used / "old").write_text("x", encoding="utf-8")
    with pytest.raises(ScenarioRefused):
        run_scenario(_settings(used), _host(adapter, tmp_path))
    with pytest.raises(ScenarioRefused):
        run_scenario(_settings(tmp_path / "zero", max_spend=0.0), _host(adapter, tmp_path / "used"))
    assert adapter.calls == 0


def test_it_refuses_a_host_whose_golden_floor_is_lowered(tmp_path: Path) -> None:
    adapter = _RefundAdapter()
    strict = _host(adapter, tmp_path)
    lowered = LabW7Host(replace(strict._settings, min_golden_pass_rate=0.0), adapter)

    with pytest.raises(ScenarioRefused, match="golden floor"):
        run_scenario(_settings(tmp_path / "run"), lowered)

    assert adapter.calls == 0


def test_the_command_has_no_default_spend_cap(capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.qualification.ahe_w8.__main__ import main

    with pytest.raises(SystemExit):
        main(["scenario-run", "--out", "x", "--seed", "1", "--code-sha", _CODE_SHA, "--model", "m"])
    assert "--max-spend" in capsys.readouterr().err


def test_an_approval_is_revocable_and_an_expired_one_is_not_a_state(finished, tmp_path: Path) -> None:
    from datetime import UTC, datetime

    run = _copy(finished[0], tmp_path)
    approve_promotion(run, "operator-a")
    later = build_report(run, now=datetime.now(UTC) + timedelta(days=8))
    assert _entries(later)["authorized_promotion"].status is EntryStatus.NOT_REACHED


def _abnormal_run(
    patch: pytest.MonkeyPatch, tmp_path: Path, *, abnormal_from: int, monetary_known: bool
) -> tuple[ScenarioReport, list[float | None]]:
    """A run whose searches from ``abnormal_from`` (1 is the acquisition) do not end normally."""
    spent: list[float | None] = []
    search = ProductionCampaignPort.search

    def observed(port: ProductionCampaignPort, request: SearchRequest) -> SearchOutcome:
        outcome = search(port, request)
        if not monetary_known:
            outcome = outcome.model_copy(update={"monetary": None})
        spent.append(outcome.monetary)
        return outcome

    patch.setattr(ProductionCampaignPort, "search", observed)
    patch.setattr(scenario_runner, "ended_normally", lambda *_: len(spent) < abnormal_from)
    report = run_scenario(_settings(tmp_path / "run"), _host(_RefundAdapter(), tmp_path))
    assert report.halt_reason is not None and "did not end normally" in report.halt_reason
    assert len(spent) == abnormal_from
    return report, spent


@pytest.mark.parametrize("abnormal_from", [1, 2], ids=["acquisition", "search"])
def test_spending_includes_a_search_that_ended_abnormally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, abnormal_from: int
) -> None:
    report, spent = _abnormal_run(monkeypatch, tmp_path, abnormal_from=abnormal_from, monetary_known=True)
    assert all(value is not None and value > 0 for value in spent)
    assert report.spending.measured == pytest.approx(sum(value for value in spent if value is not None))


def test_spending_is_unknown_when_an_abnormal_search_has_no_known_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report, _ = _abnormal_run(monkeypatch, tmp_path, abnormal_from=1, monetary_known=False)
    assert report.spending.measured is None


@pytest.mark.parametrize(
    ("kind", "key_prefix"), [("started", "search"), ("task_started", "baseline:")], ids=["search", "task"]
)
def test_spending_is_unknown_when_a_unit_was_interrupted(finished, tmp_path: Path, kind: str, key_prefix: str) -> None:
    run = _copy(finished[0], tmp_path)
    journal = run / JOURNAL_FILE
    lines = journal.read_bytes().splitlines(keepends=True)
    records = [json.loads(line) for line in lines]
    if kind == "started":
        cut = next(i for i, item in enumerate(records) if item["kind"] == kind and item["key"] == key_prefix) + 1
    else:
        # The crash is between the reservation of a task and its result.
        cut = next(i for i, item in enumerate(records) if item["kind"] == "task_finished")
    journal.write_bytes(b"".join(lines[:cut]))
    assert records[cut - 1]["kind"] == kind and records[cut - 1]["key"].startswith(key_prefix)
    assert build_report(run).spending.measured is None


def test_a_local_scenario_run_warms_up_and_labels_its_spend_notional(fake_ollama, tmp_path: Path) -> None:
    def answer(messages: list[dict[str, str]]) -> str:
        _CLOCK.advance(_CALL_SECONDS)
        if "final answer" not in messages[0]["content"]:
            return "notes"
        found = _REQUEST.search("\n".join(message["content"] for message in messages))
        assert found is not None
        amount, damaged = int(found[1]), found[2] == "yes"
        if found[0] not in seen:
            seen.add(found[0])
            _CLOCK.advance(_SLOW_ANSWER_SECONDS)
        return "escalate" if amount > 200 else "refund" if damaged else "reject"

    seen: set[str] = set()
    fake_ollama.answer = answer
    model = ModelSettings(
        model_id="llama3.1:8b", revision="sha256:" + "a" * 64, temperature=0.0, max_output_tokens=4096
    )
    adapter = create_provider_adapter("ollama", model.model_id, **local_adapter_arguments())
    assert isinstance(adapter, BaseLLMAdapter)
    table = load_price_table(NOTIONAL_PRICE_TABLE_PATH)
    registry = SQLiteExperienceConsentRegistry(str(tmp_path / "consent.db"))
    registry.record_consent("consent-1", ExperienceScope(TENANT, WORKSPACE_ID), granted_by="operator")
    host = LabW7Host(
        LabHostSettings(
            tenant_id=TENANT,
            code_sha=_CODE_SHA,
            provider="ollama",
            model=model,
            price_table=NOTIONAL_PRICE_TABLE_PATH,
            price_table_digest=table.digest,
            consent_registry=registry,
            consent_ref="consent-1",
            min_golden_pass_rate=SCENARIO_MIN_GOLDEN_PASS_RATE,
        ),
        adapter,
    )
    settings = replace(
        _settings(tmp_path / "run"),
        provider="ollama",
        model=model,
        price_table=NOTIONAL_PRICE_TABLE_PATH,
        price_table_digest=table.digest,
        token_ceiling=100_000,
    )

    report = run_scenario(settings, host)

    assert report.halt_reason is None
    assert report.spending.cost_unit == NOTIONAL_COST_UNIT
    journal = (settings.out / JOURNAL_FILE).read_text(encoding="utf-8")
    assert '"warm_up"' in journal and NOTIONAL_COST_UNIT in journal

    fake_ollama.models["llama3.1:8b"] = "b" * 64
    again = replace(settings, out=tmp_path / "again")
    with pytest.raises(ScenarioRefused, match="another digest"):
        run_scenario(again, host)
    assert not again.out.exists()


def test_a_vendor_priced_run_carries_no_notional_label(finished) -> None:
    _, report, _ = finished
    assert "cost_unit" not in report.model_dump(mode="json")["spending"]
