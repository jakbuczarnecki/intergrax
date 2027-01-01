# © Artur Czarnecki. All rights reserved.

"""Synthetic history and runtime doubles of the back-test tests. A double is no run path evidence."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from intergrax.contracts.execution_identity import TaskId, mint_run_id
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.task.task import TaskState

from agents.scenario_factory import contracts as c
from agents.scenario_factory.backtest.contracts import HistoryDataset, HistoryRecord
from agents.scenario_factory.backtest.service import BackTestHarness, BackTestOrder
from agents.scenario_factory.execution import ReadOnlyScenarioPolicy
from agents.scenario_factory.tests.execution.support import HUMAN, SHA, World, build_world

MOMENT_1 = "2027-03-02T00:00:00+00:00"
MOMENT_2 = "2027-03-09T00:00:00+00:00"


def record(record_id: str, occurred_at: str | None, known_at: str | None, **content: Any) -> HistoryRecord:
    return HistoryRecord(record_id=record_id, occurred_at=occurred_at, known_at=known_at, content=content)


def dataset(*records: HistoryRecord, origin: str = "SYNTHETIC") -> HistoryDataset:
    return HistoryDataset.model_validate({"dataset_id": "ledger", "data_origin": origin, "records": records})


def history() -> tuple[HistoryRecord, ...]:
    return (
        record("inv-1", "2027-03-01T08:00:00+00:00", "2027-03-01T09:00:00+00:00", amount="100"),
        # A correction of inv-1 learned a week later.
        record("inv-1", "2027-03-01T08:00:00+00:00", "2027-03-08T09:00:00+00:00", amount="777-corrected"),
        record("inv-2", "2027-03-05T08:00:00+00:00", "2027-03-05T09:00:00+00:00", amount="later-invoice"),
        record("inv-3", "2027-03-01T08:00:00+00:00", None, amount="no-known-time"),
        record("inv-4", "2027-03-01T08:00:00", "2027-03-01T09:00:00+00:00", amount="no-offset"),
        record("inv-5", "yesterday", "2027-03-01T09:00:00+00:00", amount="no-time"),
    )


@dataclass
class Result:
    state: TaskState
    answer: str


@dataclass
class Execution:
    task_result: Result
    task_id: TaskId
    run_id: str


@dataclass
class Runtime:
    """Stands in for one composed sandbox runtime; ``respond`` sees what the scenario would see."""

    respond: Callable[[str], str | TaskState]
    seen: list[str]
    write_authorization: Any = field(default_factory=ReadOnlyScenarioPolicy)
    tenant_id: str = "tenant-lab"
    runtime_mode: str | None = "lab"
    aborts_on_budget: bool = True
    enforced_budget: RunBudget | None = field(
        default_factory=lambda: RunBudget(max_llm_calls=1, max_tool_calls=1, max_total_tokens=1)
    )

    async def execute(self, *, message: str, user_id: str, task_id: TaskId) -> Execution:
        self.seen.append(message)
        answer = self.respond(message)
        state = answer if isinstance(answer, TaskState) else TaskState.COMPLETED
        return Execution(Result(state, answer if type(answer) is str else ""), task_id, mint_run_id())


class Source:
    def __init__(self, sha: str = SHA) -> None:
        self.sha = sha

    def measurement_sha(self) -> str:
        return self.sha


def echo(message: str) -> str:
    return message


@dataclass
class Bench:
    world: World
    respond: Callable[[str], str | TaskState] = echo
    source: Source = field(default_factory=Source)
    seen: list[str] = field(default_factory=list)
    make: Callable[[], Any] | None = None

    def open(self) -> Any:
        return self.make() if self.make else Runtime(self.respond, self.seen)

    def harness(self) -> BackTestHarness:
        return BackTestHarness(
            records=self.world.records,
            runtimes=self,
            approvals=self.world.approvals,
            safety_gates=self.world.gates,
            source=self.source,
            clock=lambda: datetime.now(UTC),
            recorded_by=c.PrincipalRef.model_validate(HUMAN),
        )

    def order(self, run_id: str = "bt-1", *records: HistoryRecord, moments: Any = None) -> BackTestOrder:
        return BackTestOrder(
            run=replace(self.world.order, run_id=run_id),
            dataset=dataset(*(records or history())),
            moments=moments or (MOMENT_1, MOMENT_2),
            user_id="user-operator",
        )


def bench(package_dir: Path) -> Bench:
    return Bench(build_world(package_dir, diagnostic=True))
