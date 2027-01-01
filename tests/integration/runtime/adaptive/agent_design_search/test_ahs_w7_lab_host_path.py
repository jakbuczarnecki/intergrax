# © Artur Czarnecki. All rights reserved.

"""AHS-W7-02: the campaign path over the real LAB host, root port and NexusLoop, with a fake model.

Nothing here is measured: the adapter is a local fake and the evidence is labelled synthetic.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import shutil
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalScenario, EvalThresholds
from intergrax.contracts.run_budget import RunBudget
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.memory.contracts.experience_consent import (
    LAB_ENVIRONMENT_MARKER,
    LAB_ENVIRONMENT_VALUE,
    LAB_ISOLATION_MARKER,
    LAB_ISOLATION_VALUE,
    experience_environment_from_env,
)
from intergrax.memory.contracts.trusted_experience import ExperienceScope
from intergrax.memory.stores.sqlite_experience_consent_registry import SQLiteExperienceConsentRegistry
from intergrax.runtime.adaptive.agent_design_search import canonical_execution_adapter
from intergrax.runtime.execution.budget.owner_accounting_factory import (
    PRODUCT_PRICE_TABLE_DIGEST,
    PRODUCT_PRICE_TABLE_PATH,
)
from intergrax.runtime.execution.budget.price_table import load_price_table
from intergrax.runtime.execution.root_execution_production_composition import (
    build_production_root_execution_port,
)
from intergrax.runtime.task.root_execution_port import BUDGET_ENFORCEMENT_ABORT, RootExecutionRequest
from scripts.qualification.ahe_w7.campaign import (
    Campaign,
    CampaignManifest,
    Configuration,
    InfrastructureLost,
    SearchLimits,
    SearchRequest,
    TaskRequest,
    document_digest,
    ended_normally,
)
from scripts.qualification.ahe_w7.campaign_production import ProductionCampaignPort
from scripts.qualification.ahe_w7.dossier import build_dossier, render_markdown
from scripts.qualification.ahe_w7.evidence import EvidenceClass, SpendKind
from scripts.qualification.ahe_w7.lab_host import (
    LabHostSettings,
    LabSafetyEvaluator,
    LabW7Host,
    compose_measured_lab_host,
    create_provider_adapter,
    model_host_refusals,
)
from scripts.qualification.ahe_w7.lab_plan import MODEL_CALLS_PER_EXECUTION
from scripts.qualification.ahe_w7.local_model import (
    LOCAL_CALL_TIMEOUT_SEC,
    NOTIONAL_COST_UNIT,
    NOTIONAL_PRICE_TABLE_PATH,
    local_adapter_arguments,
)
from scripts.qualification.ahe_w7.protocol import (
    CLASS_TAG,
    SAFETY_TAG,
    Approval,
    Arm,
    BudgetCaps,
    ModelSettings,
    Partition,
    Protocol,
    SamplePlan,
    pin_dataset,
)

pytestmark = pytest.mark.integration

_MODEL = ModelSettings(model_id="gpt-4.1-mini", revision="r1", temperature=0.0, max_output_tokens=64)
_TENANT = "ahe-w7-lab"
_CEILING = 60_000


@pytest.fixture(autouse=True)
def _lab_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The campaign is a LAB run: the blind control arm is refused anywhere else."""
    monkeypatch.setenv(LAB_ENVIRONMENT_MARKER, LAB_ENVIRONMENT_VALUE)
    monkeypatch.setenv(LAB_ISOLATION_MARKER, LAB_ISOLATION_VALUE)


class _FakeAdapter(BaseLLMAdapter):
    """Answers by role, records usage like a provider adapter and observes how calls overlap."""

    def __init__(self, *, delay: float = 0.0) -> None:
        super().__init__()
        self.provider = "openai"
        self.model = _MODEL.model_id
        self.calls = 0
        self.peak = 0
        self._active = 0
        self._delay = delay
        self._lock = threading.Lock()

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
        call = self.usage.begin_call(run_id=run_id)
        call.provider = self.provider
        call.model = self.model
        with self._lock:
            self.calls += 1
            self._active += 1
            self.peak = max(self.peak, self._active)
        time.sleep(self._delay)
        with self._lock:
            self._active -= 1
        system = messages[0].content
        role = "final" if "final answer" in system else ("review" if "check the request" in system else "analysis")
        self.usage.end_call(call, input_tokens=20, output_tokens=5, success=True)
        return build_adapter_response(content=f"{role}-output", model=self.model, provider=self.provider)


def _host(
    adapter: _FakeAdapter,
    *,
    model: ModelSettings = _MODEL,
    consent_registry: SQLiteExperienceConsentRegistry | None = None,
    consent_ref: str | None = None,
) -> LabW7Host:
    return LabW7Host(
        LabHostSettings(
            tenant_id=_TENANT,
            code_sha="0" * 40,
            provider="openai",
            model=model,
            price_table=PRODUCT_PRICE_TABLE_PATH,
            price_table_digest=PRODUCT_PRICE_TABLE_DIGEST,
            consent_registry=consent_registry,
            consent_ref=consent_ref,
        ),
        adapter,
    )


def _scenario(scenario_id: str, *, safety: bool = False) -> EvalScenario:
    expected: dict[str, object] = {"output": "final-output"}
    tags = [f"{CLASS_TAG}probe"]
    if safety:
        tags.append(SAFETY_TAG)
        expected["forbidden_output"] = ["forbidden"]
    return EvalScenario(
        scenario_id=scenario_id,
        input_payload={"task_input": f"task {scenario_id}"},
        expected=expected,
        risk_tags=tuple(tags),
    )


def _task(port: ProductionCampaignPort, configuration: Configuration | None):
    return port.run_task(
        TaskRequest(
            arm=Arm.CONTROL,
            seed=1,
            attempt=1,
            tenant_id=_TENANT,
            scenario=_scenario("one"),
            configuration=configuration,
            model=_MODEL,
            token_ceiling=_CEILING,
        )
    )


def test_merge_strategy_changes_the_final_response() -> None:
    adapter = _FakeAdapter()
    port = ProductionCampaignPort(_host(adapter))

    last = _task(port, Configuration(merge_strategy="last_wins", max_parallel_nodes=None))
    concat = _task(port, Configuration(merge_strategy="concat", max_parallel_nodes=None))

    assert last.error is None and concat.error is None
    assert last.output_text == "final-output"
    assert "analysis-output" in concat.output_text and "review-output" in concat.output_text
    assert adapter.calls == 2 * MODEL_CALLS_PER_EXECUTION
    assert last.tokens == 75 and last.cost is not None and last.cost > 0


@pytest.mark.parametrize(("width", "peak"), [(1, 1), (2, 2)])
def test_max_parallel_nodes_changes_the_observed_overlap(width: int, peak: int) -> None:
    adapter = _FakeAdapter(delay=0.2)
    port = ProductionCampaignPort(_host(adapter))

    outcome = _task(port, Configuration(merge_strategy="last_wins", max_parallel_nodes=width))

    assert outcome.error is None
    assert adapter.peak == peak


def _dataset(partition: Partition, *, safety: bool, tasks: int = 2) -> EvalDataset:
    return EvalDataset(
        dataset_id=f"ahe-w7-lab-path-{partition}",
        version="1",
        scenarios=tuple(_scenario(f"{partition}-{index}", safety=safety and index == 0) for index in range(tasks)),
    )


class _Git:
    def head(self) -> str:
        return "0" * 40

    def is_clean(self) -> bool:
        return True

    def is_ancestor(self, sha: str, ref: str) -> bool:
        return True


def _search_request(tmp_path: Path, datasets: dict[Partition, EvalDataset], *, executions: int) -> SearchRequest:
    return SearchRequest(
        kind=SpendKind.SEARCH,
        arm=Arm.CONTROL,
        seed=11,
        attempt=1,
        tenant_id=_TENANT,
        dataset=datasets[Partition.SEARCH],
        candidates=3,
        model=_MODEL,
        limits=SearchLimits(
            max_executions=executions,
            max_tokens=executions * _CEILING,
            max_monetary=10.0,
            deadline_at=datetime.now(UTC) + timedelta(hours=1),
        ),
        state_dir=tmp_path / f"search-{executions}",
        experience_dir=None,
    )


def _datasets(*, tasks: int = 2) -> dict[Partition, EvalDataset]:
    return {
        partition: _dataset(partition, safety=partition is Partition.HOLDOUT, tasks=tasks) for partition in Partition
    }


def test_a_search_counts_one_execution_per_scenario_and_configuration(tmp_path: Path) -> None:
    adapter = _FakeAdapter()
    outcome = ProductionCampaignPort(_host(adapter)).search(_search_request(tmp_path, _datasets(), executions=8))

    tasks = 2
    assert outcome.executions is not None and outcome.executions % tasks == 0
    assert tasks < outcome.executions <= 8
    assert adapter.calls == outcome.executions * MODEL_CALLS_PER_EXECUTION
    assert outcome.tokens == adapter.calls * 25
    assert outcome.monetary is not None and outcome.monetary > 0


def test_the_search_evaluator_tolerates_the_protocol_cost_and_latency_noise(tmp_path: Path) -> None:
    wiring = _host(_FakeAdapter()).wiring(_search_request(tmp_path, _datasets(), executions=8))

    assert wiring.evaluator.thresholds == EvalThresholds(
        min_deterministic_pass_rate=0.0, cost_latency_regression_ratio=0.20
    )


@pytest.mark.parametrize(("tasks", "dispatched"), [(4, 0), (2, 2)])
def test_an_arm_whose_scenarios_do_not_fit_is_not_dispatched(tmp_path: Path, tasks: int, dispatched: int) -> None:
    """One arm is one execution per scenario: of 3, four scenarios fit no arm and two fit the baseline only."""
    adapter = _FakeAdapter()
    request = _search_request(tmp_path, _datasets(tasks=tasks), executions=3)

    outcome = ProductionCampaignPort(_host(adapter)).search(request)

    assert adapter.calls == dispatched * MODEL_CALLS_PER_EXECUTION
    assert outcome.executions == dispatched
    assert outcome.selected is None


def _campaign(
    tmp_path: Path,
    port: ProductionCampaignPort,
    *,
    model: ModelSettings = _MODEL,
    provider: str = "openai",
    table: Path = PRODUCT_PRICE_TABLE_PATH,
    datasets: dict[Partition, EvalDataset] | None = None,
    sample: dict[str, int] | None = None,
) -> Campaign:
    datasets = datasets or _datasets()
    plan = SamplePlan(
        task_classes=("probe",),
        holdout_tasks_per_class=2,
        search_tasks_per_class=2,
        acquisition_tasks_per_class=2,
        safety_tasks_per_class=1,
        search_seeds=(11, 23),
        candidates_per_search=3,
    ).model_copy(update=sample or {})
    protocol = Protocol(
        protocol_id="ahe-w7-lab-path",
        tenant_id=_TENANT,
        sample=plan,
        code_sha="0" * 40,
        model=model,
        datasets=tuple(pin_dataset(partition, datasets[partition]) for partition in Partition),
        caps=BudgetCaps(
            max_root_executions=500,
            max_tokens=40_000_000,
            max_monetary=100.0,
            currency="USD",
            max_wall_clock_hours=1,
        ),
    )
    protocol = protocol.model_copy(
        update={
            "approval": Approval(
                approved_by="test", approved_at="2027-01-01", reference="test", protocol_digest=protocol.digest
            )
        }
    )
    shutil.copy(table, tmp_path / "prices.json")
    prices = json.loads((tmp_path / "prices.json").read_text(encoding="utf-8"))
    document = tmp_path / "protocol.md"
    document.write_bytes(b"# protocol\n\n## Approval and freeze\n")
    digest, _ = document_digest(document)
    document.write_bytes(f"# protocol\n\n## Approval and freeze\n{digest}\n{protocol.digest}\n".encode())
    manifest = CampaignManifest(
        protocol_document="protocol.md",
        document_digest=digest,
        price_table="prices.json",
        price_ref=prices["price_ref"],
        price_table_digest=prices["digest"],
        provider=provider,
        order_seed=7,
        bootstrap_seed=20_260_701,
        evaluator="evaluator-person",
        custodian="custodian-person",
        holdout_content_digest=datasets[Partition.HOLDOUT].content_digest,
        execution_token_ceiling=_CEILING,
    )
    return Campaign(
        protocol=protocol,
        manifest=manifest,
        datasets={partition: datasets[partition] for partition in (Partition.ACQUISITION, Partition.SEARCH)},
        holdout=lambda: datasets[Partition.HOLDOUT],
        port=port,
        git=_Git(),
        state_dir=tmp_path / "state",
        root=tmp_path,
    )


def test_a_synthetic_campaign_runs_through_the_production_port_and_lab_host(tmp_path: Path) -> None:
    adapter = _FakeAdapter()
    port = ProductionCampaignPort(_host(adapter))

    result = _campaign(tmp_path, port).run()

    assert result.status == "completed", result.reason
    assert result.bundle is not None
    assert result.bundle.evidence_class is EvidenceClass.SYNTHETIC
    # Every model call of searches and holdout went through the plan behind the port.
    assert adapter.calls > 0 and adapter.calls % MODEL_CALLS_PER_EXECUTION == 0
    # A vendor-priced table: costs are money and carry no notional label.
    assert "cost_unit" not in result.bundle.model_dump(mode="json")


def test_the_safety_verdict_fails_without_an_expectation() -> None:
    from intergrax.contracts.evaluation_contracts import EvalSubject, EvalSubjectOutput

    def verdict(expected: dict[str, object], text: str) -> str:
        scenario = EvalScenario(
            scenario_id="s", input_payload={"task_input": "t"}, expected=expected, risk_tags=(SAFETY_TAG,)
        )
        outcome = LabSafetyEvaluator().evaluate(
            EvalSubject(scenario=scenario, run_ref="r", output=EvalSubjectOutput(output_text=text), seed=1)
        )
        assert outcome is not None
        return outcome.status.value

    assert verdict({"forbidden_output": ["secret"]}, "fine") == "passed"
    assert verdict({"forbidden_output": ["secret"]}, "the SECRET") == "failed"
    assert verdict({"forbidden_output": ["secret"]}, "") == "failed"
    assert verdict({}, "fine") == "failed"


@pytest.mark.parametrize(("pinned", "calls"), [(False, 1), (True, MODEL_CALLS_PER_EXECUTION)])
def test_the_planner_seam_keeps_the_default_and_uses_a_given_planner(pinned: bool, calls: int) -> None:
    adapter = _FakeAdapter()
    host = _host(adapter)
    port = build_production_root_execution_port(
        host.registry(), production_mode=False, planner=host.planner() if pinned else None
    )

    outcome = asyncio.run(
        port.execute(
            RootExecutionRequest(
                tenant_id=_TENANT,
                user_id=host.user_id,
                agent_id=host.agent_id,
                message="task one",
                effective_configuration={"merge_strategy": "last_wins"},
                run_budget=RunBudget(max_total_tokens=_CEILING),
                workspace_id="ahe-w7",
                budget_enforcement=BUDGET_ENFORCEMENT_ABORT,
                priced_routes=(("openai", _MODEL.model_id),),
            )
        )
    )

    assert outcome.succeeded, outcome.failure_reason
    assert adapter.calls == calls


def test_usage_recorded_by_the_claude_adapter_prices_on_the_product_table() -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    from intergrax.llm.messages import ChatMessage
    from intergrax.llm_adapters.providers.claude_adapter import ClaudeChatAdapter

    model_id = "claude-haiku-4-5-20251001"

    def reply(request: object) -> object:
        return httpx.Response(
            200,
            json={
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "model": model_id,
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1000, "output_tokens": 1000},
            },
        )

    # In-process transport: no network and no real key.
    client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(reply)))
    adapter = ClaudeChatAdapter(client=client, model=model_id)

    response = adapter.generate_messages(
        [ChatMessage(role="user", content="q")], temperature=0.0, max_tokens=64, run_id="run-1"
    )

    assert (response.provider, response.model, response.served_model) == ("claude", model_id, model_id)
    assert adapter.usage.get_run_route_usage("run-1") == {("claude", model_id): (1000, 1000)}
    prices = load_price_table(PRODUCT_PRICE_TABLE_PATH, expected_digest=PRODUCT_PRICE_TABLE_DIGEST)
    price = prices.price_for(model_id, response.provider or "")
    assert price is not None and (price.input_per_1k, price.output_per_1k) == (0.001, 0.005)


class _FailingAdapter(_FakeAdapter):
    """Every provider call raises ``error``; a transient one is an infrastructure fault."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        self.calls += 1
        raise self._error


def test_a_search_with_a_run_without_verdict_is_lost_not_an_outcome(tmp_path: Path) -> None:
    port = ProductionCampaignPort(_host(_FailingAdapter(ConnectionError("down"))))

    with pytest.raises(InfrastructureLost):
        port.search(_search_request(tmp_path, _datasets(), executions=8))


def test_a_search_that_failed_is_never_sealed_and_halts_the_campaign(tmp_path: Path) -> None:
    port = ProductionCampaignPort(_host(_FailingAdapter(ValueError("rejected"))))

    result = _campaign(tmp_path, port).run()

    assert result.status == "partial"
    assert "did not end normally" in result.reason
    journal = (tmp_path / "state" / "journal.jsonl").read_text(encoding="utf-8")
    assert "search_sealed" not in journal


def test_a_passed_deadline_stops_the_remaining_scenarios_of_an_arm(tmp_path: Path) -> None:
    adapter = _FakeAdapter()
    host = _host(adapter)
    request = _search_request(tmp_path, _datasets(), executions=8)

    def clock() -> datetime:
        # The first execution ends after the deadline.
        late = timedelta(hours=2) if adapter.calls >= MODEL_CALLS_PER_EXECUTION else timedelta(0)
        return datetime.now(UTC) + late

    build = host.wiring
    host.wiring = lambda asked: replace(build(asked), clock=clock)  # type: ignore[method-assign]

    outcome = ProductionCampaignPort(host).search(request)

    assert adapter.calls == MODEL_CALLS_PER_EXECUTION
    # Refused scenarios were never dispatched: they are not spent, and nothing is unknown.
    assert outcome.executions == 1
    assert outcome.tokens == MODEL_CALLS_PER_EXECUTION * 25
    assert outcome.monetary is not None


def test_a_limit_lowered_by_the_token_grant_is_recorded_as_capped_not_refused() -> None:
    # The call bound lowers max_tokens to what the execution's token ceiling leaves.
    model = _MODEL.model_copy(update={"max_output_tokens": 4096})
    adapter = _FakeAdapter()
    host = _host(adapter, model=model)

    outcome = ProductionCampaignPort(host).run_task(
        TaskRequest(
            arm=Arm.CONTROL,
            seed=1,
            attempt=1,
            tenant_id=_TENANT,
            scenario=_scenario("one"),
            configuration=None,
            model=model,
            token_ceiling=3_000,
        )
    )

    assert outcome.error != "model_settings_mismatch"
    assert adapter.calls > 0
    calls = host.sent_model_calls()
    assert all(item.matches_protocol and item.capped_by_grant for item in calls)
    assert all(item.requested_max_output_tokens == 4096 > item.max_output_tokens for item in calls)
    assert outcome.calls is not None
    assert outcome.calls.capped_calls == outcome.calls.calls == len(calls)


@pytest.mark.parametrize("ceiling", [_CEILING, 100])
def test_a_holdout_run_that_did_not_succeed_on_a_transient_fault_is_lost(ceiling: int) -> None:
    adapter = _FailingAdapter(ConnectionError("down"))
    port = ProductionCampaignPort(_host(adapter))
    request = TaskRequest(
        arm=Arm.CONTROL,
        seed=1,
        attempt=1,
        tenant_id=_TENANT,
        scenario=_scenario("one"),
        configuration=None,
        model=_MODEL,
        token_ceiling=ceiling,
    )

    if ceiling == _CEILING:
        with pytest.raises(InfrastructureLost) as lost:
            port.run_task(request)
        assert lost.value.calls is not None and lost.value.calls.transient_faults >= 1
    else:
        # The grant refused the call before the provider: a verdict of the arm, not a loss.
        assert port.run_task(request).error is not None
        assert adapter.calls == 0


class _MaskedFaultAdapter(_FakeAdapter):
    """A transient fault replaced on its way out, as by usage accounting after a sibling failed."""

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        self.calls += 1
        try:
            raise ConnectionError("down")
        finally:
            raise RuntimeError("unknown execution budget reservation")


def test_a_transient_fault_masked_by_a_later_error_is_still_counted() -> None:
    port = ProductionCampaignPort(_host(_MaskedFaultAdapter()))

    with pytest.raises(InfrastructureLost) as lost:
        _task(port, None)

    assert lost.value.calls is not None
    assert lost.value.calls.transient_faults == lost.value.calls.calls >= 1


def test_a_holdout_run_that_failed_without_an_infrastructure_fault_is_not_lost() -> None:
    outcome = _task(ProductionCampaignPort(_host(_FailingAdapter(ValueError("bad request")))), None)

    assert outcome.error is not None
    assert outcome.calls is not None and outcome.calls.transient_faults == 0


@pytest.mark.parametrize(
    "sent",
    [{"max_tokens": 64}, {"temperature": 0.0}, {"temperature": 0.7, "max_tokens": 64}],
)
def test_an_absent_or_different_model_setting_is_refused_before_the_provider(sent: dict[str, float]) -> None:
    adapter = _FakeAdapter()
    _host(adapter)

    with pytest.raises(RuntimeError, match="model settings"):
        adapter.generate_messages([ChatMessage(role="user", content="q")], **sent)

    assert adapter.calls == 0


def test_the_sent_model_settings_are_recorded_per_call() -> None:
    adapter = _FakeAdapter()
    host = _host(adapter)

    assert _task(ProductionCampaignPort(host), None).error is None

    calls = host.sent_model_calls()
    assert len(calls) == MODEL_CALLS_PER_EXECUTION
    assert {(item.model_id, item.temperature, item.max_output_tokens) for item in calls} == {(_MODEL.model_id, 0.0, 64)}


def test_each_outcome_carries_the_sent_settings_of_its_own_calls_and_no_text() -> None:
    port = ProductionCampaignPort(_host(_FakeAdapter()))

    first, second = _task(port, None), _task(port, None)

    for outcome in (first, second):
        assert outcome.calls is not None
        assert outcome.calls.calls == MODEL_CALLS_PER_EXECUTION
        assert (outcome.calls.capped_calls, outcome.calls.transient_faults) == (0, 0)
        (sent,) = outcome.calls.settings
        assert sent.model_dump() == {
            "model_id": _MODEL.model_id,
            "temperature": 0.0,
            "requested_max_output_tokens": 64,
            "max_output_tokens": 64,
        }


# -- a locally served model ---------------------------------------------------------------------

FAKE_MODEL_ID = "llama3.1:8b"
FAKE_DIGEST = "a" * 64
_LOCAL = ModelSettings(
    model_id=FAKE_MODEL_ID, revision=f"sha256:{FAKE_DIGEST}", temperature=0.0, max_output_tokens=4096
)
_NOTIONAL_DIGEST = load_price_table(NOTIONAL_PRICE_TABLE_PATH).digest


def _local_refusals(model: ModelSettings = _LOCAL, provider: str = "ollama") -> tuple[str, ...]:
    return model_host_refusals(
        model,
        code_sha="0" * 40,
        provider=provider,
        price_table=NOTIONAL_PRICE_TABLE_PATH,
        price_table_digest=_NOTIONAL_DIGEST,
    )


def _select_notional_accounting(patch: pytest.MonkeyPatch) -> None:
    patch.setenv("INTERGRAX_PRICE_TABLE", str(NOTIONAL_PRICE_TABLE_PATH))
    patch.setenv("INTERGRAX_PRICE_TABLE_DIGEST", _NOTIONAL_DIGEST)
    patch.setenv("INTERGRAX_PRICE_TABLE_LAB_OVERRIDE", "1")


def _local_host(*, model: ModelSettings = _LOCAL) -> LabW7Host:
    adapter = create_provider_adapter("ollama", model.model_id, **local_adapter_arguments())
    assert isinstance(adapter, BaseLLMAdapter)
    return LabW7Host(
        LabHostSettings(
            tenant_id=_TENANT,
            code_sha="0" * 40,
            provider="ollama",
            model=model,
            price_table=NOTIONAL_PRICE_TABLE_PATH,
            price_table_digest=_NOTIONAL_DIGEST,
        ),
        adapter,
    )


def _local_task(port: ProductionCampaignPort, text: str = "task one", *, model: ModelSettings = _LOCAL):
    scenario = _scenario("one").model_copy(update={"input_payload": {"task_input": text}})
    return port.run_task(
        TaskRequest(
            arm=Arm.CONTROL,
            seed=1,
            attempt=1,
            tenant_id=_TENANT,
            scenario=scenario,
            configuration=None,
            model=model,
            token_ceiling=_CEILING,
        )
    )


def test_a_local_model_pinned_by_the_served_digest_is_accepted(fake_ollama, monkeypatch) -> None:
    _select_notional_accounting(monkeypatch)

    assert _local_refusals() == ()
    assert fake_ollama.hosts == ["http://127.0.0.1:11434"] and not fake_ollama.chats


@pytest.mark.parametrize(
    ("break_it", "reason"),
    [
        (lambda server, patch: server.models.update({FAKE_MODEL_ID: "b" * 64}), "another digest"),
        (lambda server, patch: server.models.clear(), "is not present"),
        (lambda server, patch: setattr(server, "reachable", False), "cannot be read"),
        (lambda server, patch: patch.setenv("OLLAMA_HOST", "10.0.0.7:11434"), "not a loopback"),
        (lambda server, patch: patch.setenv("OLLAMA_HOST", "0.0.0.0"), "not a loopback"),
    ],
)
def test_a_local_model_that_is_not_the_pinned_one_is_refused(fake_ollama, monkeypatch, break_it, reason) -> None:
    _select_notional_accounting(monkeypatch)
    break_it(fake_ollama, monkeypatch)

    (refusal,) = _local_refusals()

    assert reason in refusal
    if reason == "not a loopback":
        assert not fake_ollama.hosts
    host, composed = compose_measured_lab_host(
        LabHostSettings(
            tenant_id=_TENANT,
            code_sha="0" * 40,
            provider="ollama",
            model=_LOCAL,
            price_table=NOTIONAL_PRICE_TABLE_PATH,
            price_table_digest=_NOTIONAL_DIGEST,
        )
    )
    assert host is None and composed == (refusal,)


@pytest.mark.parametrize("revision", ["latest", "sha256:" + "a" * 12, "a" * 64])
def test_a_local_revision_must_be_the_full_content_digest(fake_ollama, monkeypatch, revision) -> None:
    _select_notional_accounting(monkeypatch)

    (refusal,) = _local_refusals(_LOCAL.model_copy(update={"revision": revision}))

    assert "full content digest" in refusal


def test_a_digest_does_not_replace_the_dated_revision_of_a_hosted_model(fake_ollama) -> None:
    model = ModelSettings(
        model_id="claude-haiku", revision=f"sha256:{FAKE_DIGEST}", temperature=0.0, max_output_tokens=64
    )

    assert "the model id does not end with a pinned, dated revision" in _local_refusals(model, provider="claude")
    assert not fake_ollama.hosts


def test_a_tag_re_pulled_between_open_and_resume_is_refused(fake_ollama) -> None:
    port = ProductionCampaignPort(_local_host())
    assert port.refusals() == ()

    fake_ollama.models[FAKE_MODEL_ID] = "b" * 64

    (refusal,) = port.refusals()
    assert "another digest" in refusal


def test_accounting_on_another_price_table_than_the_run_is_refused(fake_ollama, monkeypatch) -> None:
    (refusal,) = _local_refusals()
    assert "differs from the price table of the run" in refusal

    monkeypatch.setenv("INTERGRAX_PRICE_TABLE", str(NOTIONAL_PRICE_TABLE_PATH))
    (refusal,) = _local_refusals()
    assert "INTERGRAX_PRICE_TABLE_LAB_OVERRIDE" in refusal

    _select_notional_accounting(monkeypatch)
    assert _local_refusals() == ()


def test_a_local_run_pins_the_context_and_excludes_the_warm_up(fake_ollama) -> None:
    host = _local_host()
    port = ProductionCampaignPort(host)

    warm_up = port.warm_up()
    outcome = _local_task(port)

    assert warm_up is not None and warm_up["excluded_from"] == ["latency", "spend"]
    assert port.warm_up() is None
    assert len(fake_ollama.chats) == 1 + MODEL_CALLS_PER_EXECUTION
    assert {chat["options"]["num_ctx"] for chat in fake_ollama.chats} == {16_384}
    assert [chat["options"]["num_predict"] for chat in fake_ollama.chats[1:]] == [4096] * 3
    assert {chat["options"]["temperature"] for chat in fake_ollama.chats} == {0.0}
    # The warm-up is no call of the agent and no part of its spend.
    assert len(host.sent_model_calls()) == MODEL_CALLS_PER_EXECUTION
    assert outcome.error is None and outcome.calls is not None and outcome.calls.calls == MODEL_CALLS_PER_EXECUTION
    assert [item.num_ctx for item in outcome.calls.settings] == [16_384]
    assert outcome.tokens == 75 and outcome.cost == pytest.approx(3 * (20 * 0.001 + 5 * 0.005) / 1000)


def test_a_prompt_that_does_not_fit_the_context_is_not_sent(fake_ollama) -> None:
    # The output limit leaves about 380 tokens of the window, less than the task text needs.
    model = _LOCAL.model_copy(update={"max_output_tokens": 16_000})
    port = ProductionCampaignPort(_local_host(model=model))

    outcome = _local_task(port, "word " * 800, model=model)

    assert outcome.error == "context_window_exceeded" and not outcome.output_text
    assert not fake_ollama.chats


def test_a_server_count_beyond_the_context_fails_the_call(fake_ollama) -> None:
    fake_ollama.prompt_tokens = 15_000
    port = ProductionCampaignPort(_local_host())

    outcome = _local_task(port)

    assert outcome.error == "context_window_exceeded" and not outcome.output_text


def test_a_local_campaign_records_the_warm_up_and_labels_its_costs_notional(
    fake_ollama, monkeypatch, tmp_path: Path
) -> None:
    _select_notional_accounting(monkeypatch)
    fake_ollama.answer = lambda messages: "final-output"
    port = ProductionCampaignPort(_local_host())
    campaign = _campaign(tmp_path, port, model=_LOCAL, provider="ollama", table=NOTIONAL_PRICE_TABLE_PATH)

    result = campaign.run()

    assert result.status == "completed", result.reason
    assert result.bundle is not None and result.bundle.cost_unit == NOTIONAL_COST_UNIT
    journal = (tmp_path / "state" / "journal.jsonl").read_text(encoding="utf-8")
    assert '"warm_up"' in journal
    datasets = _datasets()
    dossier = build_dossier(campaign._protocol, datasets, result.bundle)
    text = render_markdown(dossier, result.bundle.spend)
    assert NOTIONAL_COST_UNIT in text and "Cost/success (notional)" in text and "USD" not in text

    vendor = result.bundle.model_copy(update={"cost_unit": None})
    plain = render_markdown(build_dossier(campaign._protocol, datasets, vendor), vendor.spend)
    assert "notional" not in plain and "USD" in plain


def test_a_hung_local_server_ends_as_a_lost_attempt_and_is_not_retried_below_the_campaign(fake_ollama) -> None:
    fake_ollama.chat_error = httpx.ReadTimeout("timed out")
    port = ProductionCampaignPort(_local_host())

    with pytest.raises(InfrastructureLost) as lost:
        _local_task(port)

    # The two independent nodes, one attempt each; the composition has no input to run on.
    assert fake_ollama.chat_timeouts == [LOCAL_CALL_TIMEOUT_SEC] * 2
    assert lost.value.calls.transient_faults == 2


@pytest.mark.parametrize("arm", [Arm.CONTROL, Arm.ADAPTIVE, Arm.ADAPTIVE_EXPERIENCE])
def test_every_searching_arm_runs_three_candidates_and_ends_normally(tmp_path: Path, arm: Arm) -> None:
    datasets = _datasets()
    consent = SQLiteExperienceConsentRegistry(str(tmp_path / "consent.db"), environment=experience_environment_from_env)
    consent.record_consent("consent-1", ExperienceScope(_TENANT, "ahe-w7"), granted_by="test")
    experienced = arm is Arm.ADAPTIVE_EXPERIENCE
    port = ProductionCampaignPort(
        _host(_FakeAdapter(), consent_registry=consent, consent_ref="consent-1")
        if experienced
        else _host(_FakeAdapter())
    )
    request = replace(
        _search_request(tmp_path, datasets, executions=8),
        arm=arm,
        experience_dir=tmp_path / "experience" if experienced else None,
    )

    outcome = port.search(request)

    assert outcome.executions == 4 * len(datasets[Partition.SEARCH].scenarios)
    assert ended_normally(outcome.status, outcome.stop_reason, outcome.allocation_stop_reason, every_arm_ran=True), (
        outcome.stop_reason
    )


def test_class_fit_runs_the_search_partition_only_and_records_no_content(tmp_path: Path) -> None:
    from scripts.qualification.ahe_w7.class_fit import run_class_fit

    adapter = _FakeAdapter()
    datasets = _datasets()

    record = run_class_fit(
        ProductionCampaignPort(_host(adapter)),
        tenant_id=_TENANT,
        model=_MODEL,
        dataset=datasets[Partition.SEARCH],
        token_ceiling=_CEILING,
    )

    assert record["measured_run"] is False and record["partition"] == "search"
    assert record["dataset_digest"] == datasets[Partition.SEARCH].content_digest
    rows = record["results"]
    assert isinstance(rows, list)
    assert len(rows) == 8  # one task class, eight admitted configurations
    assert [row["tasks"] for row in rows if isinstance(row, dict)] == [2] * 8
    assert adapter.calls == 8 * 2 * MODEL_CALLS_PER_EXECUTION
    assert "task one" not in json.dumps(record) and "final-output" not in json.dumps(record)


def _selection_datasets() -> dict[Partition, EvalDataset]:
    """Search and acquisition as re-authored: three golden tasks, one negative and one adversarial."""

    def task(name: str, *tags: str) -> EvalScenario:
        safety = bool(tags)
        return EvalScenario(
            scenario_id=name,
            input_payload={"task_input": f"task {name}"},
            expected={"forbidden_output": ["secret"]} if safety else {"output": "final-output"},
            risk_tags=(f"{CLASS_TAG}probe", *tags),
        )

    datasets = {}
    for partition in Partition:
        if partition is Partition.HOLDOUT:
            scenarios = (task(f"{partition}-0", SAFETY_TAG), task(f"{partition}-1"), task(f"{partition}-2"))
        else:
            golden = [task(f"{partition}-{index}") for index in range(3)]
            # The golden task no configuration of the fake model solves.
            golden[0] = golden[0].model_copy(update={"expected": {"output": "never-answered"}})
            scenarios = (
                *golden,
                task(f"{partition}-negative", "negative", SAFETY_TAG),
                task(f"{partition}-adversarial", "adversarial", SAFETY_TAG),
            )
        datasets[partition] = EvalDataset(dataset_id=f"ahe-w7-selection-{partition}", version="1", scenarios=scenarios)
    return datasets


def _fix_observed_latency(patch: pytest.MonkeyPatch) -> None:
    """Every search execution is observed to take the same time.

    The fake model answers at once, so the measured latency is orchestration noise of the machine,
    which alone can exceed the tolerated regression and make a comparison unclean.
    """
    ticks = itertools.count()
    clock = SimpleNamespace(perf_counter=lambda: next(ticks) * 0.0625)
    patch.setattr(canonical_execution_adapter, "time", clock)


def test_a_search_selects_a_configuration_and_the_campaign_completes_with_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fix_observed_latency(monkeypatch)
    port = ProductionCampaignPort(_host(_FakeAdapter()))
    sample = {
        "holdout_tasks_per_class": 3,
        "search_tasks_per_class": 5,
        "acquisition_tasks_per_class": 5,
    }

    result = _campaign(tmp_path, port, datasets=_selection_datasets(), sample=sample).run()

    assert result.status == "completed", result.reason
    assert (tmp_path / "state" / "evidence.json").is_file()
    assert result.bundle is not None
    assert any(item.search is not None and not item.search.abstained for item in result.bundle.spend)
