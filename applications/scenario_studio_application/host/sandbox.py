# © Artur Czarnecki. All rights reserved.

"""``execution.SandboxRuntime`` over one child process per case, for scaffold packages only.

The host never imports generated code. It verifies that its own job record states
``DETERMINISTIC_SCAFFOLD`` and that the tree about to run has the digest of that record, and
starts ``sandbox_child.py``, which composes the platform scenario runtime there. The child
gets a minimal environment and no path to a host store: the host validates its answer and
writes the runtime events and the replay run record itself. The times of a case are the
runner's: ``prepare`` returns when the child states it is ready, before it loads package code,
and leaving or cancelling it ends the process tree.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from agents.scenario_factory.engineering import generated_tree_digest
from agents.scenario_factory.engineering.tree_digest import tree_files
from agents.scenario_factory.execution import (
    CodedSandboxFailure,
    DeliveredPackage,
    DigestRefused,
    PackageRefused,
)
from intergrax.agents.acp_budget_enforcement_bridge import AcpBudgetExceededError
from intergrax.applications._shared.cost_wiring import wire_application_cost
from intergrax.contracts.execution_identity import RunId, TaskId, validate_run_id
from intergrax.contracts.persisted_run_trace import (
    PersistedRun,
    RunMetadata,
    RunStats,
    decode_persisted_trace_event,
)
from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.run_trace_store import RunTraceReader
from intergrax.contracts.runtime_event import RuntimeEvent
from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
from intergrax.runtime.replay.contracts.artifact_dto import ArtifactDTO
from intergrax.runtime.replay.contracts.artifact_store import ReplayArtifactStore
from intergrax.runtime.replay.contracts.run_record_dto import RunRecordDTO
from intergrax.runtime.replay.contracts.run_record_store import RunRecordStore
from intergrax.runtime.replay.persisted_trace_event_store import PersistedRunTraceEventStore
from intergrax.runtime.replay.replay_engine import ReplayEngine
from intergrax.runtime.replay.sqlite_replay_store import SQLiteReplayArtifactStore, SQLiteRunRecordStore
from intergrax.runtime.task.task import TaskState
from pydantic import ValidationError

from scenario_studio_application.host import sandbox_wire as wire

_LOGGER = logging.getLogger(__name__)

CHILD_SCRIPT = Path(__file__).resolve().with_name("sandbox_child.py")
_POLL_SECONDS = 0.05
_END_SECONDS = 10


class SandboxChildError(CodedSandboxFailure, RuntimeError):
    """The child process gave no usable answer; the case is a failed one, never a pass."""

    def __init__(self, code: str, detail_code: str = "") -> None:
        super().__init__(f"{code} ({detail_code})" if detail_code else code)
        self.code = code
        self.detail_code = detail_code


class _ChildPolicyRefused(CodedSandboxFailure, PermissionError):
    def __init__(self, error_type: str, detail_code: str) -> None:
        super().__init__("the sandbox child stopped on a policy refusal")
        budget = error_type == AcpBudgetExceededError.__name__
        self.code = "sfx.sandbox.child_budget_exceeded" if budget else "sfx.sandbox.child_policy"
        self.detail_code = detail_code


class _ChildEnvironmentFailed(CodedSandboxFailure, OSError):
    def __init__(self, detail_code: str) -> None:
        super().__init__("the sandbox child could not use its environment")
        self.code, self.detail_code = "sfx.sandbox.child_environment", detail_code


class _ReplayRuns(RunRecordStore):
    """The platform's tenant-bound run record store, bound per call to the asked tenant."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = str(db_path)

    def save(self, tenant_id: str, record: RunRecordDTO) -> None:
        SQLiteRunRecordStore(self._db_path, tenant_id=tenant_id).save(tenant_id, record)

    def get(self, tenant_id: str, run_id: str) -> RunRecordDTO:
        return SQLiteRunRecordStore(self._db_path, tenant_id=tenant_id).get(tenant_id, run_id)


class _ReplayArtifacts(ReplayArtifactStore):
    def __init__(self, db_path: Path) -> None:
        self._db_path = str(db_path)

    def list_for_run(self, tenant_id: str, run_id: str) -> list[ArtifactDTO]:
        return SQLiteReplayArtifactStore(self._db_path, tenant_id=tenant_id).list_for_run(tenant_id, run_id)


class _ChildTraces(RunTraceReader):
    """The trace of runs of this process, for their replay only.

    It is not durable: the platform's trace writer takes typed ``TraceEvent`` objects and has
    no way to import the serialized events of another process.
    """

    def __init__(self) -> None:
        self._runs: dict[tuple[str, str], PersistedRun] = {}

    def keep(self, run: PersistedRun) -> None:
        self._runs[(run.metadata.tenant_id, run.metadata.run_id)] = run

    def read_run(self, run_id: str, tenant_id: str) -> PersistedRun:
        return self._runs[(tenant_id, run_id)]


class SandboxEvidence:
    """The host's stores of what a child reports, and the replay that reads them."""

    def __init__(self, *, events: RuntimeEventPersistence, replay_db: Path) -> None:
        self.events = events
        self.runs = _ReplayRuns(replay_db)
        self.traces = _ChildTraces()
        self.replay = ReplayEngine(self.runs, PersistedRunTraceEventStore(self.traces), _ReplayArtifacts(replay_db))


@dataclass(frozen=True, slots=True)
class ChildOutcome:
    """What the run reads of the child's task result; the result itself stays in the child."""

    state: TaskState
    answer: str


@dataclass(frozen=True, slots=True)
class ChildExecution:
    task_result: ChildOutcome
    task_id: TaskId
    run_id: str


@dataclass(frozen=True)
class ChildProtocolRuntime:
    """What every runtime behind the sandbox child protocol shares: the request and the answer checks."""

    tenant_id: str
    delivered: DeliveredPackage
    evidence: SandboxEvidence

    @property
    def runtime_mode(self) -> str:
        return wire.RUNTIME_MODE

    @property
    def enforced_budget(self) -> RunBudget | None:
        environment = wire.scenario_environment(self.delivered.package_id, self._budget())
        return wire_application_cost(environment).run_budget

    @property
    def aborts_on_budget(self) -> bool:
        return self._posture().aborts_on_budget

    def _request(self, *, package_root: str, message: str, user_id: str, task_id: TaskId) -> bytes:
        request = wire.ChildRequest(
            tenant_id=self.tenant_id,
            package_root=package_root,
            package_id=self.delivered.package_id,
            budget=self._budget(),
            expected=self._posture(),
            user_id=user_id,
            message=message,
            task_id=str(task_id),
        )
        payload = request.model_dump_json().encode("utf-8")
        if len(payload) > wire.MAX_REQUEST_BYTES:
            raise SandboxChildError("sfx.sandbox.request_oversized")
        return payload

    def _budget(self) -> wire.ChildBudget:
        budgets = self.delivered.budgets
        return wire.ChildBudget(
            max_llm_calls=budgets.max_llm_calls,
            max_tool_calls=budgets.max_tool_calls,
            max_total_tokens=budgets.max_total_tokens,
        )

    def _posture(self) -> wire.RuntimePosture:
        environment = wire.scenario_environment(self.delivered.package_id, self._budget())
        return wire.posture_of(environment, tenant_id=self.tenant_id, runtime_mode=wire.RUNTIME_MODE)

    def _verified_copy(self, target: Path) -> Path:
        """What runs is this copy, so a later change of the delivered tree does not reach the child."""
        for relative, source in tree_files(self.delivered.package_root).items():
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        if generated_tree_digest(target) != self.delivered.generated_tree_digest:
            raise DigestRefused("sfx.execution.tree_digest", "the package tree differs from the job record")
        return target

    def _parse(self, response: bytes) -> wire.ChildAnswer:
        """The typed answer, or the error a failure of the child stands for."""
        try:
            answer = wire.CHILD_RESPONSE.validate_json(response)
        except ValidationError:
            raise SandboxChildError("sfx.sandbox.answer_malformed") from None
        if not {name.upper() for name in answer.environment_names} <= wire.CHILD_ENVIRONMENT_NAMES:
            raise SandboxChildError("sfx.sandbox.environment_not_minimal")
        if isinstance(answer, wire.ChildFailure):
            _LOGGER.warning(
                "sandbox child did not finish a case: %s %s %s", answer.reason, answer.error_type, answer.detail_code
            )
            if answer.reason == "POLICY":
                raise _ChildPolicyRefused(answer.error_type, answer.detail_code)
            if answer.reason == "ENVIRONMENT":
                raise _ChildEnvironmentFailed(answer.detail_code)
            raise SandboxChildError(f"sfx.sandbox.child_{answer.reason.lower()}", answer.detail_code)
        return answer

    def _accept(self, response: bytes, task_id: str) -> ChildExecution:
        """Validate the whole answer before anything of it is stored."""
        answer = self._parse(response)
        if answer.posture != self._posture() or answer.task_id != task_id:
            raise SandboxChildError("sfx.sandbox.answer_foreign")
        try:
            run_id: RunId = validate_run_id(answer.run_id)
            state = TaskState(answer.state)
            events = [RuntimeEvent.model_validate(item) for item in answer.events]
            trace = [decode_persisted_trace_event(item) for item in answer.trace_events]
        except (TypeError, ValueError):
            raise SandboxChildError("sfx.sandbox.answer_malformed") from None
        if any(str(event.task_id) != task_id or event.tenant_id not in (None, self.tenant_id) for event in events):
            raise SandboxChildError("sfx.sandbox.answer_foreign")
        for event in events:
            self.evidence.events.append(event, tenant_id=self.tenant_id)
        self.evidence.runs.save(
            self.tenant_id,
            RunRecordDTO(
                run_id=str(run_id),
                started_at=answer.started_at,
                finished_at=answer.finished_at,
                status=state.value,
                final_answer=answer.answer,
            ),
        )
        self.evidence.traces.keep(_persisted_run(self.tenant_id, str(run_id), answer, trace))
        return ChildExecution(
            task_result=ChildOutcome(state, answer.answer), task_id=TaskId(task_id), run_id=str(run_id)
        )


@dataclass(frozen=True)
class ScaffoldSandboxRuntime(ChildProtocolRuntime):
    """One tenant's runtime of one delivered scaffold package."""

    #: Replaced only by tests of the process limits.
    child: Path = field(default=CHILD_SCRIPT)

    def __post_init__(self) -> None:
        if self.delivered.mode != "DETERMINISTIC_SCAFFOLD":
            raise PackageRefused(
                "sfx.execution.package_not_scaffold",
                "only a package the job record states as a deterministic scaffold runs in this host",
            )

    async def execute(self, *, message: str, user_id: str, task_id: TaskId) -> ChildExecution:
        async with self.prepare(message=message, user_id=user_id, task_id=task_id) as case:
            return await case.execute()

    @asynccontextmanager
    async def prepare(self, *, message: str, user_id: str, task_id: TaskId) -> AsyncIterator[_PreparedScaffoldCase]:
        """``PermissionError`` and ``OSError`` keep the meaning they have for an in-process run."""
        with tempfile.TemporaryDirectory(prefix="sfx-sbx-", ignore_cleanup_errors=True) as directory:
            run_dir = Path(directory)
            tree = self._verified_copy(run_dir / "tree")
            payload = self._request(package_root=str(tree), message=message, user_id=user_id, task_id=task_id)
            async with started_child(self.child, payload, run_dir) as child:
                if not child.ready:
                    # It ended without becoming ready: whatever it says, no scenario work ran.
                    self._parse(await child.answer())
                    raise SandboxChildError("sfx.sandbox.answer_before_ready")
                yield _PreparedScaffoldCase(self, child, str(task_id))


def _persisted_run(tenant_id: str, run_id: str, answer: wire.ChildAnswer, events: Iterable[object]) -> PersistedRun:
    duration_ms = max(0, round((answer.finished_at - answer.started_at) * 1000))
    metadata = RunMetadata(
        run_id=run_id,
        session_id="",
        user_id="",
        tenant_id=tenant_id,
        started_at_utc="",
        stats=RunStats(duration_ms=duration_ms, llm_usage={}),
    )
    return PersistedRun(metadata=metadata, events=list(events))  # type: ignore[arg-type]


def _interpreter(run_dir: Path) -> tuple[str, dict[str, str]]:
    """The interpreter and the whole environment of a child; nothing of the host's is copied."""
    environment = {name: str(run_dir) for name in ("TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE")}
    python = sys.executable
    if os.name == "nt":
        # Required by the Windows socket and system libraries.
        environment["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        base = getattr(sys, "_base_executable", python)
        if base != python:
            # The venv launcher would add a second process; this is how ``multiprocessing`` avoids it.
            environment["__PYVENV_LAUNCHER__"] = python
            python = base
    return python, environment


def _end_tree(process: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.kill()
    process.wait(timeout=_END_SECONDS)


def _oversized(answer_file: Path, log_file: Path) -> bool:
    return answer_file.stat().st_size > wire.MAX_RESPONSE_BYTES or log_file.stat().st_size > wire.MAX_LOG_BYTES


@dataclass(frozen=True, slots=True)
class _PreparedScaffoldCase:
    runtime: ScaffoldSandboxRuntime
    child: StartedChild
    task_id: str

    async def execute(self) -> ChildExecution:
        return self.runtime._accept(await self.child.answer(), self.task_id)


def _states_ready(answer_file: Path) -> bool:
    with answer_file.open("rb") as stream:
        return stream.read(len(wire.READY_LINE)) == wire.READY_LINE


async def _wait(process: subprocess.Popen[bytes], answer_file: Path, log_file: Path, *, for_ready: bool) -> None:
    while process.poll() is None and not _oversized(answer_file, log_file):
        if for_ready and _states_ready(answer_file):
            return
        await asyncio.sleep(_POLL_SECONDS)


@dataclass(frozen=True, slots=True)
class StartedChild:
    """A child that either stated it is ready and waits, or has ended without that."""

    process: subprocess.Popen[bytes]
    answer_file: Path
    log_file: Path
    #: Read once, before the child may load package code; nothing later changes it.
    ready: bool

    async def answer(self) -> bytes:
        """Let the child work and return what it wrote after its ready line."""
        (self.answer_file.parent / wire.GO_FILE).touch()
        await _wait(self.process, self.answer_file, self.log_file, for_ready=False)
        if self.process.poll() is None:
            _end_tree(self.process)
        if _oversized(self.answer_file, self.log_file):
            raise SandboxChildError("sfx.sandbox.answer_oversized")
        if self.process.returncode != 0:
            raise SandboxChildError("sfx.sandbox.child_crashed")
        written = self.answer_file.read_bytes()
        return written.removeprefix(wire.READY_LINE) if self.ready else written


@asynccontextmanager
async def started_child(child: Path, payload: bytes, run_dir: Path) -> AsyncIterator[StartedChild]:
    """One process: the request on stdin, at most ``MAX_RESPONSE_BYTES`` back, ended with its tree."""
    request_file, answer_file, log_file = run_dir / "request", run_dir / "answer", run_dir / "log"
    request_file.write_bytes(payload)
    python, environment = _interpreter(run_dir)
    with request_file.open("rb") as stdin, answer_file.open("wb") as stdout, log_file.open("wb") as stderr:
        process = subprocess.Popen(
            [python, "-I", "-B", "-X", "utf8", str(child)],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            cwd=run_dir,
            env=environment,
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            await _wait(process, answer_file, log_file, for_ready=True)
            yield StartedChild(process, answer_file, log_file, _states_ready(answer_file))
        finally:
            if process.poll() is None:
                _end_tree(process)


async def run_child(child: Path, payload: bytes, run_dir: Path) -> bytes:
    """One process from start to answer."""
    async with started_child(child, payload, run_dir) as process:
        return await process.answer()
