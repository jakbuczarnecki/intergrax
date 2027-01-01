# © Artur Czarnecki. All rights reserved.

"""Packages that are no scaffold: only an attested platform sandbox, fail closed otherwise.

Every provider here is a FAKE that records its calls. It attests what the test states and, where it
runs the bootstrap, runs it as a process of this machine: it proves the host's logic and nothing
about any isolation.
"""

from __future__ import annotations

import asyncio
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.execution import (
    CodedSandboxFailure,
    DeliveredPackage,
    DigestRefused,
    IsolatedSandboxRuntime,
    IsolationRefused,
)
from agents.scenario_factory.tests.execution import support as execution
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.integrations.contracts.sandbox_host import SandboxArtifact, SandboxExecResult, SandboxSession
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.events.stores.sqlite_runtime_event_store import SQLiteRuntimeEventStore
from intergrax.runtime.sandbox.contracts import SandboxSecurityCapabilities
from intergrax.runtime.sandbox.execution_environment import ProcessExecution
from intergrax.runtime.sandbox.hosted_session import HostedSandboxSession
from intergrax.runtime.task.task import TaskState

from scenario_studio_application.host import platform_sandbox
from scenario_studio_application.host import sandbox_wire as wire
from scenario_studio_application.host.platform_sandbox import (
    PlatformSandboxRuntime,
    profile_sandbox_host,
    select_sandbox_runtime,
)
from scenario_studio_application.host.sandbox import SandboxChildError, SandboxEvidence, ScaffoldSandboxRuntime

pytestmark = pytest.mark.unit

TENANT = "tenant-a"


def _code(error: BaseException) -> str:
    assert isinstance(error, CodedSandboxFailure)
    return error.code


def _attested(**changes: Any) -> SandboxSecurityCapabilities:
    members: dict[str, Any] = {
        "isolation_tier": "container",
        "provider_id": "fake-provider",
        "network_egress_deny_enforced": True,
        "supports_sandboxed_exec": True,
    }
    return SandboxSecurityCapabilities(**{**members, **changes})


class _UnattestedFake:
    """A FAKE ``SandboxHostBackend`` without any security evidence."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.sessions = 0
        self.uploads: list[str] = []
        self.commands: list[str] = []
        self.answer: Callable[[str], SandboxExecResult] = self.run_here

    def create_session(self) -> SandboxSession:
        self.sessions += 1
        (self.root / f"session-{self.sessions}").mkdir()
        return SandboxSession(session_id=f"session-{self.sessions}")

    def upload_artifact(self, session_id: str, *, local_path: str, remote_name: str) -> SandboxArtifact:
        self.uploads.append(remote_name)
        target = self.root / session_id / remote_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, target)
        return SandboxArtifact(artifact_id=remote_name)

    def exec(self, session_id: str, command: str) -> SandboxExecResult:
        self.commands.append(command)
        return self.answer(session_id)

    def run_here(self, session_id: str) -> SandboxExecResult:
        """The bootstrap as a process of THIS machine, inside a directory of the fake."""
        arguments = shlex.split(self.commands[-1])
        assert arguments[:2] == ["python3", "-c"]
        done = subprocess.run(
            [sys.executable, "-c", arguments[2]], cwd=self.root / session_id, capture_output=True, check=False
        )
        return SandboxExecResult(
            exit_code=done.returncode, stdout=done.stdout.decode(), stderr=done.stderr.decode(errors="replace")
        )


class _FakeSandboxHost(_UnattestedFake):
    """A FAKE provider that attests what the test states, one entry per asked session."""

    def __init__(self, root: Path, *evidence: SandboxSecurityCapabilities) -> None:
        super().__init__(root)
        self.evidence = list(evidence or (_attested(),))

    def security_capabilities(self) -> SandboxSecurityCapabilities:
        return self.evidence[min(self.sessions, len(self.evidence)) - 1]


@dataclass
class _World:
    delivered: DeliveredPackage
    evidence: SandboxEvidence
    root: Path
    cancelled: list[str] = field(default_factory=list)
    cancel_seen: threading.Event = field(default_factory=threading.Event)

    def runtime(self, backend: _UnattestedFake) -> PlatformSandboxRuntime:
        return PlatformSandboxRuntime(TENANT, self.delivered, self.evidence, lambda: backend)


@pytest.fixture
def generated() -> Iterator[Path]:
    """Outside the checkout: generated code is never written into the repository."""
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory).resolve()


@pytest.fixture
def world(generated: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _World:
    order = execution.build_world(generated).order
    output = order.package
    delivered = DeliveredPackage(
        package_id=output.package.package_id,
        package_root=order.package_root,
        mode="AGENTIC_ENGINEERING",
        generated_tree_digest=output.generated_tree_digest,
        budgets=execution.BUDGETS,
    )
    evidence = SandboxEvidence(
        events=SQLiteRuntimeEventStore(db_path=tmp_path / "events.sqlite"), replay_db=tmp_path / "replay.sqlite"
    )
    root = tmp_path / "fake"
    root.mkdir()
    made = _World(delivered, evidence, root)
    cancel = HostedSandboxSession.cancel

    def _recording_cancel(session: HostedSandboxSession) -> None:
        cancel(session)
        made.cancelled.append(session.session_id)
        made.cancel_seen.set()

    monkeypatch.setattr(HostedSandboxSession, "cancel", _recording_cancel)
    return made


def _execute(runtime: PlatformSandboxRuntime) -> Any:
    return asyncio.run(runtime.execute(message="case", user_id="runner", task_id=mint_task_id()))


def _opened(backend: _UnattestedFake) -> list[str]:
    return [f"session-{number}" for number in range(1, backend.sessions + 1)]


def test_only_a_scaffold_is_given_the_child_process(world: _World) -> None:
    asked: list[str] = []

    def _host() -> _UnattestedFake:
        asked.append("host")
        return _FakeSandboxHost(world.root)

    scaffold = DeliveredPackage(
        package_id=world.delivered.package_id,
        package_root=world.delivered.package_root,
        mode="DETERMINISTIC_SCAFFOLD",
        generated_tree_digest=world.delivered.generated_tree_digest,
        budgets=world.delivered.budgets,
    )
    chosen = select_sandbox_runtime(TENANT, scaffold, world.evidence, _host)
    other = select_sandbox_runtime(TENANT, world.delivered, world.evidence, _host)

    assert type(chosen) is ScaffoldSandboxRuntime
    assert not isinstance(chosen, IsolatedSandboxRuntime)
    assert type(other) is PlatformSandboxRuntime
    assert isinstance(other, IsolatedSandboxRuntime)
    assert asked == []


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"isolation_tier": "local"}, "sfx.execution.isolation_tier"),
        ({"network_egress_deny_enforced": None}, "sfx.execution.isolation_egress"),
        ({"network_egress_deny_enforced": False}, "sfx.execution.isolation_egress"),
        ({"supports_sandboxed_exec": None}, "sfx.execution.isolation_exec"),
        ({"supports_sandboxed_exec": False}, "sfx.execution.isolation_exec"),
        ({"process_execution": ProcessExecution.DENIED}, "sfx.execution.isolation_exec"),
        ({"provider_id": "no id at all"}, "sfx.execution.isolation_unattested"),
    ],
)
def test_insufficient_attestation_is_refused_before_anything_leaves_the_host(
    world: _World, changes: dict[str, Any], code: str
) -> None:
    backend = _FakeSandboxHost(world.root, _attested(**changes))

    with pytest.raises(IsolationRefused) as admission:
        asyncio.run(world.runtime(backend).require_isolation())
    with pytest.raises(PermissionError) as case:
        _execute(world.runtime(backend))

    assert admission.value.code == code
    assert _code(case.value) == code
    assert backend.uploads == [] and backend.commands == []
    assert world.cancelled == _opened(backend)


def test_a_backend_without_evidence_is_refused(world: _World) -> None:
    backend = _UnattestedFake(world.root)

    with pytest.raises(IsolationRefused) as refused:
        asyncio.run(world.runtime(backend).require_isolation())

    assert refused.value.code == "sfx.execution.isolation_egress"
    assert backend.uploads == [] and backend.commands == []


def test_evidence_that_cannot_be_read_is_refused(world: _World) -> None:
    class _Broken(_FakeSandboxHost):
        def security_capabilities(self) -> SandboxSecurityCapabilities:
            raise RuntimeError("evidence service down")

    backend = _Broken(world.root)

    with pytest.raises(IsolationRefused) as refused:
        asyncio.run(world.runtime(backend).require_isolation())

    assert refused.value.code == "sfx.execution.isolation_unattested"
    assert world.cancelled == _opened(backend)


def test_no_provider_and_no_session_are_refused(world: _World, monkeypatch: pytest.MonkeyPatch) -> None:
    class _NoSession(_FakeSandboxHost):
        def create_session(self) -> SandboxSession:
            raise RuntimeError("quota")

    monkeypatch.delenv("INTERGRAX_INTEGRATION_SANDBOX_HOST", raising=False)
    empty = PlatformSandboxRuntime(TENANT, world.delivered, world.evidence, profile_sandbox_host(IntegrationProfile()))
    closed = world.runtime(_NoSession(world.root))

    for runtime, code in ((empty, "no_provider"), (closed, "no_session")):
        with pytest.raises(IsolationRefused) as refused:
            asyncio.run(runtime.require_isolation())
        assert refused.value.code == f"sfx.execution.isolation_{code}"


def test_a_session_isolated_otherwise_than_admitted_gets_nothing(world: _World) -> None:
    backend = _FakeSandboxHost(world.root, _attested(), _attested(isolation_tier="cloud"))
    runtime = world.runtime(backend)
    asyncio.run(runtime.require_isolation())

    with pytest.raises(PermissionError) as refused:
        _execute(runtime)

    assert _code(refused.value) == "sfx.execution.isolation_changed"
    assert backend.uploads == [] and backend.commands == []


def test_a_tree_changed_after_delivery_opens_no_session(world: _World) -> None:
    (world.delivered.package_root / "agents" / "added.py").write_text("", encoding="utf-8")
    backend = _FakeSandboxHost(world.root)

    with pytest.raises(DigestRefused):
        _execute(world.runtime(backend))

    assert backend.sessions == 0 and backend.uploads == []


def test_a_case_runs_through_the_bootstrap_and_its_evidence_reaches_the_host(world: _World) -> None:
    """The fake runs the real bootstrap and child on this machine."""
    backend = _FakeSandboxHost(world.root)
    runtime = world.runtime(backend)
    isolation = asyncio.run(runtime.require_isolation())

    executed = _execute(runtime)

    assert isolation.provider_id == "fake-provider" and isolation.isolation_tier == "container"
    assert executed.task_result.state is TaskState.COMPLETED
    assert world.evidence.events.list_for_run(executed.run_id, tenant_id=TENANT)
    assert world.cancelled == _opened(backend)
    names = {name.split("/", 1)[1] for name in backend.uploads}
    assert {name for name in names if not name.startswith("tree/")} == {
        "bundle/scenario_studio_application/__init__.py",
        "bundle/scenario_studio_application/host/__init__.py",
        "bundle/scenario_studio_application/host/sandbox_child.py",
        "bundle/scenario_studio_application/host/sandbox_wire.py",
        "request",
    }
    request = next((world.root / "session-2").glob("sfx-*/request")).read_bytes()
    assert wire.ChildRequest.model_validate_json(request).package_root == "../tree"
    assert str(world.delivered.package_root) not in request.decode()


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ("print('not json')\n", "sfx.sandbox.answer_malformed"),
        ("import sys\nsys.stdout.write('ready\\n{\"extra\": 1}')\n", "sfx.sandbox.answer_malformed"),
        ("import sys\nsys.stdout.write('x' * (5 * 1024 * 1024))\n", "sfx.sandbox.answer_oversized"),
        ("raise SystemExit(3)\n", "sfx.sandbox.child_crashed"),
        ("import time\ntime.sleep(600)\n", "sfx.sandbox.child_time_limit"),
    ],
)
def test_a_hostile_child_is_refused_and_the_session_is_cancelled(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, code: str
) -> None:
    child = tmp_path / "hostile.py"
    child.write_text(body, encoding="utf-8")
    monkeypatch.setattr(platform_sandbox, "CHILD_SCRIPT", child)
    # The command limit is the approved wall time plus the grace; leave five seconds of it.
    monkeypatch.setattr(platform_sandbox, "_COMMAND_GRACE_SECONDS", 5 - world.delivered.budgets.max_wall_time_seconds)
    backend = _FakeSandboxHost(world.root)

    with pytest.raises(SandboxChildError) as refused:
        _execute(world.runtime(backend))

    assert refused.value.code == code
    assert world.cancelled == _opened(backend)


def test_an_answer_of_another_task_is_refused(world: _World) -> None:
    backend = _FakeSandboxHost(world.root)
    runtime = world.runtime(backend)
    answers: list[SandboxExecResult] = []

    def _replayed(session_id: str) -> SandboxExecResult:
        answers.append(backend.run_here(session_id))
        return answers[0]

    backend.answer = _replayed
    _execute(runtime)

    with pytest.raises(SandboxChildError) as refused:
        _execute(runtime)

    assert refused.value.code == "sfx.sandbox.answer_foreign"


def _raising(session_id: str) -> SandboxExecResult:
    raise TimeoutError(session_id)


@pytest.mark.parametrize(
    ("answer", "error", "code"),
    [
        (_raising, OSError, "sfx.sandbox.platform_exec_failed"),
        (lambda _: SandboxExecResult(exit_code=1, stdout="x"), OSError, "sfx.sandbox.platform_exec_failed"),
        (lambda _: SandboxExecResult(stdout="no status\n"), OSError, "sfx.sandbox.platform_exec_failed"),
        (
            lambda _: SandboxExecResult(stdout="x" * (wire.MAX_RESPONSE_BYTES + 200)),
            SandboxChildError,
            "sfx.sandbox.answer_oversized",
        ),
    ],
)
def test_a_failed_or_unbounded_command_is_not_accepted(
    world: _World, answer: Callable[[str], SandboxExecResult], error: type[Exception], code: str
) -> None:
    backend = _FakeSandboxHost(world.root)
    backend.answer = answer

    with pytest.raises(error) as refused:
        _execute(world.runtime(backend))

    assert _code(refused.value) == code
    assert world.cancelled == _opened(backend)


def test_a_failed_upload_executes_nothing_and_cancels_the_session(world: _World) -> None:
    class _NoUpload(_FakeSandboxHost):
        def upload_artifact(self, session_id: str, *, local_path: str, remote_name: str) -> SandboxArtifact:
            raise RuntimeError("disk full")

    backend = _NoUpload(world.root)

    with pytest.raises(OSError) as refused:
        _execute(world.runtime(backend))

    assert _code(refused.value) == "sfx.sandbox.platform_upload_failed"
    assert backend.commands == [] and world.cancelled == _opened(backend)


class _Ending(_FakeSandboxHost):
    """A FAKE provider that can end a session before its timeout."""

    def __init__(self, root: Path, error: Exception | None = None) -> None:
        super().__init__(root)
        self.ended: list[str] = []
        self.error = error
        self.end_seen = threading.Event()

    def destroy_session(self, session_id: str) -> None:
        self.ended.append(session_id)
        self.end_seen.set()
        if self.error is not None:
            raise self.error


def test_every_session_is_ended_at_its_provider(world: _World) -> None:
    backend = _Ending(world.root)
    runtime = world.runtime(backend)

    asyncio.run(runtime.require_isolation())
    _execute(runtime)
    backend.answer = _raising
    with pytest.raises(OSError):
        _execute(runtime)

    assert backend.ended == _opened(backend) == ["session-1", "session-2", "session-3"]


def test_a_failed_teardown_keeps_the_result_and_is_logged(world: _World, caplog: pytest.LogCaptureFixture) -> None:
    backend = _Ending(world.root, RuntimeError("provider detail"))

    assert _execute(world.runtime(backend)) is not None

    assert "session-1 was not ended (RuntimeError)" in caplog.text
    assert "provider detail" not in caplog.text


def test_a_provider_without_teardown_is_named_in_the_log(world: _World, caplog: pytest.LogCaptureFixture) -> None:
    _execute(world.runtime(_FakeSandboxHost(world.root)))

    assert "session-1 is left to its timeout: no teardown" in caplog.text


def test_a_session_that_opens_after_cancellation_is_cancelled(world: _World) -> None:
    release = threading.Event()

    class _Slow(_Ending):
        def create_session(self) -> SandboxSession:
            release.wait(30)
            return super().create_session()

    backend = _Slow(world.root)

    async def _cancelled() -> None:
        work = asyncio.ensure_future(world.runtime(backend).require_isolation())
        await asyncio.sleep(0.2)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        release.set()
        assert await asyncio.to_thread(world.cancel_seen.wait, 30)
        assert await asyncio.to_thread(backend.end_seen.wait, 30)

    asyncio.run(_cancelled())

    assert world.cancelled == backend.ended == ["session-1"]
