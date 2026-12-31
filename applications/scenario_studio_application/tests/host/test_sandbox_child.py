# © Artur Czarnecki. All rights reserved.

"""The limits of the sandbox child process: what may run, what it gets and how it may end."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest
from agents.scenario_factory.execution import DeliveredPackage, DigestRefused, PackageRefused
from agents.scenario_factory.tests.execution import support as execution
from intergrax.context.budget.contracts import ContextBudgetUnsatisfiableError
from intergrax.context.planning import ContextPlanningError
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.runtime.events.stores.sqlite_runtime_event_store import SQLiteRuntimeEventStore
from intergrax.runtime.task.task import TaskState

from scenario_studio_application.host import sandbox, sandbox_child
from scenario_studio_application.host import sandbox_wire as wire
from scenario_studio_application.host.sandbox import SandboxChildError, SandboxEvidence, ScaffoldSandboxRuntime

pytestmark = pytest.mark.unit

TENANT = "tenant-a"


@dataclass(frozen=True)
class _Scaffold:
    delivered: DeliveredPackage
    evidence: SandboxEvidence

    def runtime(self, **changes: Any) -> ScaffoldSandboxRuntime:
        return ScaffoldSandboxRuntime(TENANT, self.delivered, self.evidence, **changes)


@pytest.fixture
def generated() -> Iterator[Path]:
    """Outside the checkout: generated code is never written into the repository."""
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory).resolve()


@pytest.fixture
def scaffold(generated: Path, tmp_path: Path) -> _Scaffold:
    order = execution.build_world(generated).order
    output = order.package
    delivered = DeliveredPackage(
        package_id=output.package.package_id,
        package_root=order.package_root,
        mode="DETERMINISTIC_SCAFFOLD",
        generated_tree_digest=output.generated_tree_digest,
        budgets=execution.BUDGETS,
    )
    evidence = SandboxEvidence(
        events=SQLiteRuntimeEventStore(db_path=tmp_path / "events.sqlite"), replay_db=tmp_path / "replay.sqlite"
    )
    return _Scaffold(delivered, evidence)


def _run(runtime: ScaffoldSandboxRuntime, seconds: float = 120) -> Any:
    async def _limited() -> Any:
        async with asyncio.timeout(seconds):
            return await runtime.execute(message="case", user_id="runner", task_id=mint_task_id())

    return asyncio.run(_limited())


def _child(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "child.py"
    path.write_text(body, encoding="utf-8")
    return path


def test_a_scaffold_case_runs_in_a_child_and_its_evidence_reaches_the_host(scaffold: _Scaffold) -> None:
    executed = _run(scaffold.runtime())

    assert executed.task_result.state is TaskState.COMPLETED
    assert scaffold.evidence.events.list_for_run(executed.run_id, tenant_id=TENANT)
    assert not scaffold.evidence.events.list_for_run(executed.run_id, tenant_id="tenant-b")
    assert scaffold.evidence.replay.reconstruct(TENANT, executed.run_id).final_answer == executed.task_result.answer


def test_no_setting_of_the_host_is_in_the_child_environment(
    scaffold: _Scaffold, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INTERGRAX_POSTGRESQL_DSN", "postgresql://host-only")
    child = _child(tmp_path, "import json, os, sys\njson.dump(dict(os.environ), sys.stdout)\n")
    (tmp_path / "run").mkdir()

    answer = asyncio.run(sandbox.run_child(child, b"{}", tmp_path / "run"))

    assert b"host-only" not in answer
    assert b"SCENARIO_STUDIO" not in answer and b"INTERGRAX" not in answer


def test_an_answer_naming_another_variable_is_refused(scaffold: _Scaffold, tmp_path: Path) -> None:
    body = wire.ChildFailure(environment_names=("INTERGRAX_POSTGRESQL_DSN",), reason="ERROR").model_dump_json()
    child = _child(tmp_path, f"print({body!r})\n")

    with pytest.raises(SandboxChildError, match="environment_not_minimal"):
        _run(scaffold.runtime(child=child))


def test_a_package_the_job_record_does_not_state_as_scaffold_is_refused(scaffold: _Scaffold) -> None:
    delivered = DeliveredPackage(
        package_id=scaffold.delivered.package_id,
        package_root=scaffold.delivered.package_root,
        mode="AGENTIC_ENGINEERING",
        generated_tree_digest=scaffold.delivered.generated_tree_digest,
        budgets=scaffold.delivered.budgets,
    )

    with pytest.raises(PackageRefused):
        ScaffoldSandboxRuntime(TENANT, delivered, scaffold.evidence)


def test_a_tree_changed_after_delivery_does_not_start(scaffold: _Scaffold, tmp_path: Path) -> None:
    (scaffold.delivered.package_root / "agents" / "added.py").write_text("", encoding="utf-8")
    started = tmp_path / "started"
    child = _child(tmp_path, f"open({str(started)!r}, 'w').close()\n")

    with pytest.raises(DigestRefused):
        _run(scaffold.runtime(child=child))

    assert not started.exists()


def test_a_hanging_child_is_ended_at_the_wall_time(scaffold: _Scaffold, tmp_path: Path) -> None:
    alive = tmp_path / "alive"
    child = _child(
        tmp_path,
        f"import time\nwhile True:\n    open({str(alive)!r}, 'a').write('.')\n    time.sleep(0.1)\n",
    )

    with pytest.raises(TimeoutError):
        _run(scaffold.runtime(child=child), seconds=3)

    size = alive.stat().st_size
    asyncio.run(asyncio.sleep(1))
    assert alive.stat().st_size == size


_STATE_READY = f"import sys\nsys.stdout.buffer.write({wire.READY_LINE!r})\nsys.stdout.flush()\n"


def test_a_child_hanging_after_ready_is_ended_with_the_work(scaffold: _Scaffold, tmp_path: Path) -> None:
    alive = tmp_path / "alive"
    child = _child(
        tmp_path,
        _STATE_READY + f"import time\nwhile True:\n    open({str(alive)!r}, 'a').write('.')\n    time.sleep(0.1)\n",
    )

    async def _work() -> None:
        runtime = scaffold.runtime(child=child)
        async with runtime.prepare(message="case", user_id="runner", task_id=mint_task_id()) as case:
            async with asyncio.timeout(3):
                await case.execute()

    with pytest.raises(TimeoutError):
        asyncio.run(_work())

    size = alive.stat().st_size
    asyncio.run(asyncio.sleep(1))
    assert alive.stat().st_size == size


@pytest.mark.parametrize(
    "after",
    [
        f"sys.stdout.buffer.write({wire.READY_LINE!r})\n",
        "",
    ],
    ids=["ready_stated_twice", "ready_then_nothing"],
)
def test_a_ready_line_never_stands_for_an_answer(scaffold: _Scaffold, tmp_path: Path, after: str) -> None:
    child = _child(tmp_path, _STATE_READY + after)

    with pytest.raises(SandboxChildError, match="answer_malformed"):
        _run(scaffold.runtime(child=child))


@pytest.mark.parametrize(("reason", "error"), [("POLICY", PermissionError), ("ENVIRONMENT", OSError)])
def test_a_failure_before_ready_stops_the_preparation(
    scaffold: _Scaffold, tmp_path: Path, reason: Literal["POLICY", "ENVIRONMENT"], error: type[Exception]
) -> None:
    body = wire.ChildFailure(environment_names=(), reason=reason).model_dump_json()
    runtime = scaffold.runtime(child=_child(tmp_path, f"print({body!r})\n"))

    async def _prepare() -> None:
        async with runtime.prepare(message="case", user_id="runner", task_id=mint_task_id()):
            raise AssertionError("a child that never stated ready has no work to do")

    with pytest.raises(error):
        asyncio.run(_prepare())


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ("import os\nos._exit(3)\n", "child_crashed"),
        (f"import sys\nsys.stdout.write('x' * {wire.MAX_RESPONSE_BYTES + 1})\n", "answer_oversized"),
        ("print('not an answer')\n", "answer_malformed"),
        ("", "answer_malformed"),
    ],
)
def test_a_child_without_a_usable_answer_fails_the_case(
    scaffold: _Scaffold, tmp_path: Path, body: str, code: str
) -> None:
    with pytest.raises(SandboxChildError, match=code):
        _run(scaffold.runtime(child=_child(tmp_path, body)))


@pytest.mark.parametrize(("member", "value"), [("tenant_id", "tenant-b"), ("max_llm_calls", 999)])
def test_the_child_refuses_a_composition_that_is_not_the_one_sent(
    scaffold: _Scaffold, tmp_path: Path, member: str, value: object
) -> None:
    budget = wire.ChildBudget(max_llm_calls=10, max_tool_calls=10, max_total_tokens=1000)
    environment = wire.scenario_environment(scaffold.delivered.package_id, budget)
    posture = wire.posture_of(environment, tenant_id=TENANT, runtime_mode=wire.RUNTIME_MODE)
    request = wire.ChildRequest(
        tenant_id=TENANT,
        package_root=str(scaffold.delivered.package_root),
        package_id=scaffold.delivered.package_id,
        budget=budget,
        expected=posture.model_copy(update={member: value}),
        user_id="runner",
        message="case",
        task_id=str(mint_task_id()),
    )
    (tmp_path / "run").mkdir()

    response = asyncio.run(
        sandbox.run_child(sandbox.CHILD_SCRIPT, request.model_dump_json().encode(), tmp_path / "run")
    )
    answer = wire.CHILD_RESPONSE.validate_json(response)

    assert isinstance(answer, wire.ChildFailure) and answer.reason == "MISMATCH"


def test_the_platform_code_of_a_context_failure_is_reported_without_content() -> None:
    unsatisfiable = ContextBudgetUnsatisfiableError(detail="mandatory_reserve_exceeds_available_input")
    planning = ContextPlanningError("mandatory_context_exceeds_model_limit")

    assert sandbox_child._detail_code(unsatisfiable) == (
        "budget.unsatisfiable.mandatory_overflow: mandatory_reserve_exceeds_available_input"
    )
    assert sandbox_child._detail_code(planning) == "mandatory_context_exceeds_model_limit"
    assert sandbox_child._detail_code(ContextPlanningError("Invoice of Jan Kowalski")) == ""
    assert sandbox_child._detail_code(ValueError("secret_code")) == ""


def test_the_detail_code_of_a_failed_case_reaches_the_host(scaffold: _Scaffold, tmp_path: Path) -> None:
    body = wire.ChildFailure(
        environment_names=(), reason="ERROR", detail_code="mandatory_context_exceeds_model_limit"
    ).model_dump_json()

    with pytest.raises(SandboxChildError) as failed:
        _run(scaffold.runtime(child=_child(tmp_path, f"print({body!r})\n")))

    assert failed.value.code == "sfx.sandbox.child_error"
    assert failed.value.detail_code == "mandatory_context_exceeds_model_limit"


@pytest.mark.parametrize("event", ["socket.connect", "socket.getaddrinfo", "subprocess.Popen", "_winapi.CreateProcess"])
def test_the_child_refuses_sockets_and_new_processes(event: str) -> None:
    with pytest.raises(PermissionError):
        sandbox_child._refuse(event, ())


_WRITES = {
    "a new file": "open(target / 'new', 'w')",
    "a change of a file": "open(target / 'kept', 'r+')",
    "a low level open": "os.open(target / 'new', os.O_WRONLY | os.O_CREAT)",
    "a removal": "os.remove(target / 'kept')",
    "a rename": "os.replace(target / 'kept', target / 'moved')",
    "a directory": "os.mkdir(target / 'dir')",
    "a database": "sqlite3.connect(target / 'db')",
}


@pytest.mark.parametrize("statement", _WRITES.values(), ids=_WRITES.keys())
@pytest.mark.parametrize("place", ["inside", "outside"])
def test_the_child_changes_files_only_in_its_directory(tmp_path: Path, statement: str, place: str) -> None:
    run_dir, outside = tmp_path / "run", tmp_path / "outside"
    for directory in (run_dir, outside):
        directory.mkdir()
        (directory / "kept").write_text("kept", encoding="utf-8")
    target = run_dir if place == "inside" else outside
    body = "\n".join(
        (
            "import os, runpy, sqlite3, sys",
            "from functools import partial",
            "from pathlib import Path",
            f"child = runpy.run_path({str(sandbox_child.__file__)!r})",
            "root = os.path.normcase(os.path.realpath(os.getcwd()))",
            "sys.addaudithook(partial(child['_refuse_outside'], root))",
            f"target = Path({str(target)!r})",
            "assert (target / 'kept').read_text(encoding='utf-8') == 'kept'",
            statement,
        )
    )
    ended = subprocess.run(
        [sys.executable, "-B", "-c", body], cwd=run_dir, capture_output=True, text=True, check=False, env={**os.environ}
    )

    if place == "inside":
        assert ended.returncode == 0, ended.stderr
    else:
        assert "PermissionError: the sandbox refuses" in ended.stderr
        assert [(item.name, item.read_text(encoding="utf-8")) for item in outside.iterdir()] == [("kept", "kept")]
