# © Artur Czarnecki. All rights reserved.

"""SFP-S10-01: replay of history is read-only, sees no future and is reproducible or says it is not."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from intergrax.agents.authoring.stub_llm import PrefixStubLLMAdapter
from intergrax.applications._shared.scenario_runtime_baseline import build_scenario_runtime_from_environment
from intergrax.applications._shared.scenario_runtime_profiles import ScenarioRuntimeMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import TaskState
from pydantic import ValidationError

from agents.scenario_factory.backtest.contracts import BackTestRecord
from agents.scenario_factory.backtest.errors import BackTestRefused
from agents.scenario_factory.execution import ReadOnlyScenarioPolicy, RunApprovalRefused, SandboxProfileRefused
from agents.scenario_factory.persistence import SfxScopeViolation
from agents.scenario_factory.tests.backtest.support import MOMENT_1, MOMENT_2, Bench, Runtime, bench, record
from agents.scenario_factory.tests.execution.diagnostic_support import Binding
from agents.scenario_factory.tests.execution.support import SCOPE, environment
from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit

_HIDDEN = ("777-corrected", "later-invoice", "no-known-time", "no-offset", "no-time")


@pytest.fixture
def package_dir() -> Iterator[Path]:
    # The scaffold refuses a directory inside the repository.
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


@pytest.fixture
def kit(package_dir: Path) -> Bench:
    return bench(package_dir)


def _shown(message: str) -> dict[str, str]:
    return {item["record_id"]: item["content"]["amount"] for item in json.loads(message)["records"]}


async def test_nothing_later_than_the_moment_or_without_a_time_reaches_the_scenario(kit: Bench) -> None:
    result = await kit.harness().run(SCOPE, kit.order())

    first, second = kit.seen
    assert _shown(first) == {"inv-1": "100"}
    assert not any(value in first for value in _HIDDEN)
    assert _shown(second) == {"inv-1": "777-corrected", "inv-2": "later-invoice"}
    assert [(s.visible_count, s.withheld_later_count, s.excluded_untimed_count) for s in result.steps] == [
        (1, 2, 3),
        (2, 0, 3),
    ]


async def test_a_record_known_before_it_happens_is_shown_only_once_it_happened(kit: Bench) -> None:
    planned = record("pay-1", "2027-03-05T00:00:00+00:00", "2027-03-01T00:00:00+00:00", amount="planned")

    await kit.harness().run(SCOPE, kit.order("bt-1", planned))

    assert [_shown(message) for message in kit.seen] == [{}, {"pay-1": "planned"}]


async def test_a_moved_occurrence_does_not_bring_back_the_superseded_version(kit: Bench) -> None:
    old = record("pay-1", "2027-03-01T00:00:00+00:00", "2027-03-01T00:00:00+00:00", amount="old")
    moved = record("pay-1", "2027-03-20T00:00:00+00:00", "2027-03-02T00:00:00+00:00", amount="moved")

    await kit.harness().run(SCOPE, kit.order("bt-1", old, moved))

    assert [_shown(message) for message in kit.seen] == [{}, {}]


async def test_offsets_are_compared_as_instants(kit: Bench) -> None:
    # 2027-03-02T00:30+01:00 is 2027-03-01T23:30 UTC, before the first moment.
    local = record("pay-1", "2027-03-02T00:30:00+01:00", "2027-03-02T00:30:00+01:00", amount="local")

    await kit.harness().run(SCOPE, kit.order("bt-1", local))

    assert _shown(kit.seen[0]) == {"pay-1": "local"}


async def test_a_repeated_run_gives_the_same_result_whatever_the_order_of_the_data(kit: Bench) -> None:
    order = kit.order()
    first = await kit.harness().run(SCOPE, order)
    shuffled = kit.order("bt-2", *reversed(order.dataset.records), order.dataset.records[0])

    second = await kit.harness().run(SCOPE, shuffled)

    assert first.reproducibility == "NOT_MEASURED"
    assert second.data_digest != first.data_digest  # a repeated row is other data
    third = await kit.harness().run(SCOPE, kit.order("bt-3", *reversed(order.dataset.records)))
    assert third.data_digest == first.data_digest
    assert third.reproducibility == "REPRODUCED"
    assert third.compared_with == first.artifact_ref()
    assert third.artifact_id == first.artifact_id and third.version == 2
    assert [s.output_digest for s in third.steps] == [s.output_digest for s in first.steps]


async def test_a_difference_is_not_reproducible_and_stays_so(kit: Bench) -> None:
    answers = iter(['{"n": 1}', '{"n": 2}', '{"n": 1}', '{"n": 3}', '{"n": 1}', '{"n": 2}'])
    kit.respond = lambda _message: next(answers)

    first = await kit.harness().run(SCOPE, kit.order("bt-1"))
    second = await kit.harness().run(SCOPE, kit.order("bt-2"))
    third = await kit.harness().run(SCOPE, kit.order("bt-3"))

    assert second.reproducibility == "NOT_REPRODUCIBLE"
    assert second.differing_moments == (MOMENT_2,)
    assert second.steps[1].output_digest != first.steps[1].output_digest
    assert third.reproducibility == "NOT_REPRODUCIBLE"


async def test_another_revision_or_other_data_is_another_replay(kit: Bench) -> None:
    first = await kit.harness().run(SCOPE, kit.order("bt-1"))
    kit.source.sha = "c" * 40
    second = await kit.harness().run(SCOPE, kit.order("bt-2"))

    assert second.artifact_id != first.artifact_id
    assert second.reproducibility == "NOT_MEASURED"


async def test_runs_without_output_show_nothing_about_reproducibility(kit: Bench) -> None:
    kit.respond = lambda _message: TaskState.FAILED
    await kit.harness().run(SCOPE, kit.order("bt-1"))

    second = await kit.harness().run(SCOPE, kit.order("bt-2"))

    assert second.reproducibility == "NOT_MEASURED"
    assert {(s.state, s.output_digest) for s in second.steps} == {("failed", None)}


async def test_a_moment_beyond_the_wall_time_has_no_output(kit: Bench) -> None:
    class Slow(Runtime):
        async def execute(self, **_request: Any) -> Any:
            raise TimeoutError

    kit.make = lambda: Slow(kit.respond, kit.seen)

    result = await kit.harness().run(SCOPE, kit.order())

    assert {(s.state, s.output_digest) for s in result.steps} == {("TIMEOUT", None)}
    assert result.reproducibility == "NOT_MEASURED"


async def test_the_record_names_synthetic_data_and_carries_no_proof_level(kit: Bench) -> None:
    result = await kit.harness().run(SCOPE, kit.order())

    assert result.data_origin == "SYNTHETIC"
    assert result.result_label == kit.world.order.result_label == "SCAFFOLD_NOT_A_POC"
    assert "proof_level" not in BackTestRecord.model_fields
    fields = {key: value for key, value in dict(result).items() if key != "canonical_digest"}
    with pytest.raises(ValidationError):
        BackTestRecord.sealed(**{**fields, "proof_level": "TECHNICAL"})
    with pytest.raises(SfxScopeViolation, match="reserved"):
        kit.world.records.append(SCOPE, BackTestRecord.sealed(**{**fields, "version": 2}))
    assert kit.world.records.history(SCOPE, result.artifact_id, BackTestRecord) == (result,)


async def test_data_the_harness_cannot_replay_is_refused_and_nothing_runs(kit: Bench) -> None:
    one = record("a", MOMENT_1, MOMENT_1, amount="1")
    other = record("a", MOMENT_1, MOMENT_1, amount="2")
    nan = record("b", MOMENT_1, MOMENT_1, amount=float("nan"))
    customer = kit.order()
    customer_data = customer.dataset.model_copy(update={"data_origin": "CUSTOMER"})
    cases = [
        ("sfx.backtest.ambiguous_version", kit.order("bt-1", one, other)),
        ("sfx.backtest.content", kit.order("bt-1", nan)),
        ("sfx.backtest.customer_data", type(customer)(customer.run, customer_data, customer.moments, "u")),
    ]
    for moments in ((), (MOMENT_2, MOMENT_1), (MOMENT_1, MOMENT_1), ("2027-03-02T00:00:00",), ("x" * 10_000,)):
        cases.append(("sfx.backtest.moments", type(customer)(customer.run, customer.dataset, moments, "u")))

    for code, order in cases:
        with pytest.raises(BackTestRefused) as caught:
            await kit.harness().run(SCOPE, order)
        assert caught.value.code == code
    assert kit.seen == []


async def test_a_run_id_is_used_once_and_the_revision_must_be_stated(kit: Bench) -> None:
    await kit.harness().run(SCOPE, kit.order("bt-1"))
    with pytest.raises(BackTestRefused, match="sfx.backtest.run_recorded"):
        await kit.harness().run(SCOPE, kit.order("bt-1"))
    kit.source.sha = "main"
    with pytest.raises(BackTestRefused, match="sfx.backtest.measurement_sha"):
        await kit.harness().run(SCOPE, kit.order("bt-2"))
    assert len(kit.seen) == 2


async def test_only_an_approved_package_on_a_read_only_runtime_of_its_own_runs(package_dir: Path) -> None:
    kit = bench(package_dir)

    class Permit:
        def authorize(self, request: Any, *, source_agent_id: str, source_step_id: str) -> Any:
            raise AssertionError("never asked")

    kit.make = lambda: Runtime(kit.respond, kit.seen, write_authorization=Permit())
    with pytest.raises(SandboxProfileRefused, match="sfx.execution.read_only"):
        await kit.harness().run(SCOPE, kit.order())
    shared = Runtime(kit.respond, [])
    kit.make = lambda: shared
    with pytest.raises(BackTestRefused, match="sfx.backtest.runtime_reused"):
        await kit.harness().run(SCOPE, kit.order())
    kit.make = None
    kit.world.approvals.refuse = True
    with pytest.raises(RunApprovalRefused):
        await kit.harness().run(SCOPE, kit.order())
    assert kit.seen == []


class _Recording(EchoAgent):
    """The scenario's own code under the platform: it keeps every input it was given."""

    def __init__(self, seen: list[str]) -> None:
        super().__init__()
        self._seen = seen

    async def perceive(self, step_ctx: Any) -> Any:
        self._seen.append(self.read_run_input(step_ctx) or "")
        return await super().perceive(step_ctx)


async def test_the_canonical_execution_receives_only_the_view_of_the_moment(kit: Bench, tmp_path: Path) -> None:
    compositions: list[Any] = []

    def compose() -> Binding:
        registry = AgentRegistry()
        registry.register(_Recording(kit.seen))
        composition = build_scenario_runtime_from_environment(
            environment=environment(),
            registry=registry,
            tenant_id=SCOPE.tenant_id,
            manifest=ApplicationManifest.lab(
                app_id="sfx_backtest",
                name="SFX back-test",
                route_prefix="/v1/sfxbacktest",
                env_prefix="SFX_BACKTEST_",
                agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
            ),
            runtime_events_db_path=tmp_path / f"events-{len(compositions)}.db",
            trace_db_path=tmp_path / f"trace-{len(compositions)}.db",
            use_in_memory_trace=True,
            runtime_mode=ScenarioRuntimeMode.LAB,
            llm_adapter=PrefixStubLLMAdapter(prefix="sfx-scaffold"),
        )
        compositions.append(composition)
        return Binding(composition, ReadOnlyScenarioPolicy())

    kit.make = compose
    try:
        first = await kit.harness().run(SCOPE, kit.order("bt-1"))
        second = await kit.harness().run(SCOPE, kit.order("bt-2"))
    finally:
        for composition in compositions:
            composition.close()

    assert {step.state for step in first.steps} == {"completed"}
    assert second.reproducibility == "REPRODUCED"
    assert _shown(kit.seen[0]) == {"inv-1": "100"}
    assert not any(value in kit.seen[0] for value in _HIDDEN)
