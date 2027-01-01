# © Artur Czarnecki. All rights reserved.

"""``execution.SandboxRuntime`` over an attested platform sandbox, for every package that is no scaffold.

The host consumes the platform ``sandbox_host`` provider through ``HostedSandboxSession``. Before
anything of a package leaves the host, the opened session must attest the tier ``container`` or
``cloud``, an enforced denial of outgoing traffic and sandboxed execution; unknown evidence is a
refusal. The sandbox receives the verified package copy, the two files of the child protocol and
the request, and nothing else. Its template holds Python with the platform installed.

The case runs the same ``sandbox_child.py`` as a scaffold, and its answer passes the same checks:
it is untrusted. Every case has its own session, which is ended at its provider on every way out; a
provider that offers no teardown, or fails at it, leaves the session to its own timeout, and the host
log says so. The host contract has no output limit: the limits the bootstrap sets inside the sandbox
and the check of the answer bound it.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from agents.scenario_factory.engineering.tree_digest import tree_files
from agents.scenario_factory.execution import (
    CodedSandboxFailure,
    DeliveredPackage,
    IsolationRefused,
    RunIsolation,
    SandboxRuntime,
)
from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.contracts.execution_identity import TaskId
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.sandbox_host import SandboxHostBackend
from intergrax.integrations.registry.factory import resolve_from_profile
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.sandbox.contracts import SandboxSecurityCapabilities, SandboxSecurityRequirements
from intergrax.runtime.sandbox.execution_environment import ProcessExecution
from intergrax.runtime.sandbox.hosted_session import HostedSandboxSession
from pydantic import ValidationError

from scenario_studio_application.host import sandbox_wire as wire
from scenario_studio_application.host.sandbox import (
    CHILD_SCRIPT,
    ChildExecution,
    ChildProtocolRuntime,
    SandboxChildError,
    SandboxEvidence,
    ScaffoldSandboxRuntime,
)

_LOGGER = logging.getLogger(__name__)

#: A provider that can run package code, or an exception when there is none.
SandboxHostSource = Callable[[], SandboxHostBackend]

_BUNDLE_PACKAGE = "scenario_studio_application"
_ENTRY = f"bundle/{_BUNDLE_PACKAGE}/host/sandbox_child.py"
_ADMISSION_TASK = "sfx-isolation-admission"
_OPERATION = "run_python"
#: Added to the approved wall time for the command inside the sandbox; the runner's limit is first.
_COMMAND_GRACE_SECONDS = 30
_STATUS_PREFIX = "sfx.bootstrap:"
_ANSWER_LIMIT = wire.MAX_RESPONSE_BYTES + len(wire.READY_LINE)

#: Runs in the sandbox before any package code: starts the child with an environment of its own,
#: ends it with its process group and hands back a bounded answer. It always exits 0, because a
#: provider may drop the output of a failed command.
_BOOTSTRAP = """
import os, signal, subprocess, sys
root = os.path.abspath(ROOT)
run = os.path.join(root, "run")
os.makedirs(run)
open(os.path.join(run, GO_FILE), "w").close()
env = {name: run for name in ("TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE")}
if os.name == "nt":
    env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
answer, log = os.path.join(root, "answer"), os.path.join(root, "log")
status = "ok"
with open(os.path.join(root, "request"), "rb") as stdin, open(answer, "wb") as out, open(log, "wb") as err:
    child = subprocess.Popen(
        [sys.executable, "-I", "-B", "-X", "utf8", os.path.join(root, ENTRY)],
        stdin=stdin, stdout=out, stderr=err, cwd=run, env=env, start_new_session=True,
    )
    try:
        if child.wait(timeout=SECONDS) != 0:
            status = "crashed"
    except subprocess.TimeoutExpired:
        status = "timeout"
    finally:
        if os.name == "posix":
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        child.kill()
        child.wait()
if os.path.getsize(answer) > ANSWER_LIMIT or os.path.getsize(log) > LOG_LIMIT:
    status = "oversized"
payload = b""
if status == "ok":
    with open(answer, "rb") as stream:
        payload = stream.read(ANSWER_LIMIT)
sys.stdout.buffer.write((STATUS_PREFIX + status + "\\n").encode() + payload)
"""


class _PlatformFailed(CodedSandboxFailure, OSError):
    """The platform sandbox did not carry the case out."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class _CaseIsolationRefused(CodedSandboxFailure, PermissionError):
    """The session of one case is not isolated as the run requires; nothing was uploaded."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def profile_sandbox_host(profile: IntegrationProfile) -> SandboxHostSource:
    """The ``sandbox_host`` of the profile, else of the platform's environment variable; resolved per use."""

    def resolve_backend() -> SandboxHostBackend:
        bootstrap_application_integration_catalog()
        backend = resolve_from_profile(profile, IntegrationCategory.SANDBOX_HOST)
        if not isinstance(backend, SandboxHostBackend):
            raise TypeError("the sandbox_host integration is no SandboxHostBackend")
        return backend

    return resolve_backend


def attest(session: HostedSandboxSession) -> tuple[RunIsolation, SandboxSecurityCapabilities]:
    """The isolation the opened session proves; ``IsolationRefused`` for anything less or unknown."""
    try:
        evidence = session.security_capabilities()
    except Exception as error:
        raise _refused("unattested", f"no security evidence ({type(error).__name__})") from None
    if not isinstance(evidence, SandboxSecurityCapabilities):
        raise _refused("unattested", "the session gave no security evidence")
    if evidence.isolation_tier not in ("container", "cloud"):
        raise _refused("tier", "only a container or cloud sandbox isolates package code")
    if evidence.network_egress_deny_enforced is not True:
        raise _refused("egress", "the sandbox does not attest an enforced denial of outgoing traffic")
    if evidence.supports_sandboxed_exec is not True or evidence.process_execution is ProcessExecution.DENIED:
        raise _refused("exec", "the sandbox does not attest sandboxed execution")
    try:
        isolation = RunIsolation(provider_id=evidence.provider_id, isolation_tier=evidence.isolation_tier)
    except ValidationError:
        raise _refused("unattested", "the evidence names no usable provider") from None
    return isolation, evidence


def _refused(reason: str, message: str) -> IsolationRefused:
    return IsolationRefused(f"sfx.execution.isolation_{reason}", message)


@asynccontextmanager
async def sandbox_session(
    host: SandboxHostSource, *, tenant_id: str, task_id: str
) -> AsyncIterator[tuple[SandboxHostBackend, HostedSandboxSession]]:
    """One platform session with egress denial required, ended on every way out. Not yet attested."""
    try:
        backend = await asyncio.to_thread(host)
    except Exception as error:
        raise _refused("no_provider", f"no usable sandbox_host provider ({type(error).__name__})") from None
    opening = asyncio.ensure_future(
        asyncio.to_thread(
            HostedSandboxSession.open,
            backend,
            tenant_id=tenant_id,
            task_id=task_id,
            allowed_operations=frozenset({_OPERATION}),
            security_requirements=SandboxSecurityRequirements(isolation_tier="cloud", network_egress="deny"),
        )
    )
    try:
        session = await asyncio.shield(opening)
    except asyncio.CancelledError:
        opening.add_done_callback(_end_late_session)
        raise
    except Exception as error:
        raise _refused("no_session", f"the sandbox session was not opened ({type(error).__name__})") from None
    if session is None:
        raise _refused("no_session", "the platform admitted no sandbox session")
    try:
        yield backend, session
    finally:
        session.cancel()
        await asyncio.to_thread(_end, session)


def _end(session: HostedSandboxSession) -> None:
    """End the session at its provider. A failure changes no result: it is logged, by its type only."""
    try:
        ended = session.close()
    except Exception as error:  # noqa: BLE001 - the provider's own timeout still ends the session
        _LOGGER.warning("sandbox session %s was not ended (%s)", session.session_id, type(error).__name__)
        return
    if not ended:
        _LOGGER.warning("sandbox session %s is left to its timeout: no teardown", session.session_id)


def _end_late_session(opening: asyncio.Future[HostedSandboxSession | None]) -> None:
    if not opening.cancelled() and opening.exception() is None:
        session = opening.result()
        if session is not None:
            session.cancel()
            opening.get_loop().run_in_executor(None, _end, session)


@dataclass(frozen=True)
class PlatformSandboxRuntime(ChildProtocolRuntime):
    """One tenant's runtime of one delivered package inside a platform sandbox."""

    host: SandboxHostSource
    #: What ``require_isolation`` attested; every later session must attest the same.
    admitted: list[RunIsolation] = field(default_factory=list)

    async def require_isolation(self) -> RunIsolation:
        async with sandbox_session(self.host, tenant_id=self.tenant_id, task_id=_ADMISSION_TASK) as (_, session):
            isolation, _evidence = attest(session)
        self.admitted[:] = [isolation]
        return isolation

    async def execute(self, *, message: str, user_id: str, task_id: TaskId) -> ChildExecution:
        async with self.prepare(message=message, user_id=user_id, task_id=task_id) as case:
            return await case.execute()

    @asynccontextmanager
    async def prepare(self, *, message: str, user_id: str, task_id: TaskId) -> AsyncIterator[_PreparedPlatformCase]:
        with tempfile.TemporaryDirectory(prefix="sfx-psb-", ignore_cleanup_errors=True) as directory:
            local = Path(directory)
            tree = self._verified_copy(local / "tree")
            request = local / "request"
            # The package is a sibling of the child's run directory inside the sandbox.
            request.write_bytes(
                self._request(package_root="../tree", message=message, user_id=user_id, task_id=task_id)
            )
            try:
                async with sandbox_session(self.host, tenant_id=self.tenant_id, task_id=str(task_id)) as opened:
                    backend, session = opened
                    isolation, _evidence = attest(session)
                    if self.admitted and isolation != self.admitted[0]:
                        raise _refused("changed", "the session is not isolated as the admitted one")
                    root = f"sfx-{uuid.uuid4().hex[:12]}"
                    await _upload(backend, session, root, _bundle(local, tree, request))
                    yield _PreparedPlatformCase(self, session, root, str(task_id))
            except IsolationRefused as refusal:
                raise _CaseIsolationRefused(refusal.code) from None


def _bundle(local: Path, tree: Path, request: Path) -> dict[str, Path]:
    """Every file the sandbox gets, by its name below the sandbox root."""
    empty = local / "empty"
    empty.write_bytes(b"")
    files = {f"tree/{name}": path for name, path in tree_files(tree).items()}
    files[f"bundle/{_BUNDLE_PACKAGE}/__init__.py"] = empty
    files[f"bundle/{_BUNDLE_PACKAGE}/host/__init__.py"] = empty
    files[_ENTRY] = CHILD_SCRIPT
    files[f"bundle/{_BUNDLE_PACKAGE}/host/sandbox_wire.py"] = Path(wire.__file__).resolve()
    files["request"] = request
    return files


async def _upload(
    backend: SandboxHostBackend, session: HostedSandboxSession, root: str, files: dict[str, Path]
) -> None:
    for name, path in files.items():
        try:
            await asyncio.to_thread(
                backend.upload_artifact, session.session_id, local_path=str(path), remote_name=f"{root}/{name}"
            )
        except Exception:
            raise _PlatformFailed("sfx.sandbox.platform_upload_failed") from None


def _bootstrap(root: str, seconds: int) -> str:
    constants = {
        "ROOT": root,
        "ENTRY": _ENTRY,
        "GO_FILE": wire.GO_FILE,
        "SECONDS": seconds,
        "ANSWER_LIMIT": _ANSWER_LIMIT,
        "LOG_LIMIT": wire.MAX_LOG_BYTES,
        "STATUS_PREFIX": _STATUS_PREFIX,
    }
    return "".join(f"{name} = {value!r}\n" for name, value in constants.items()) + _BOOTSTRAP


@dataclass(frozen=True, slots=True)
class _PreparedPlatformCase:
    runtime: PlatformSandboxRuntime
    session: HostedSandboxSession
    root: str
    task_id: str

    async def execute(self) -> ChildExecution:
        seconds = self.runtime.delivered.budgets.max_wall_time_seconds + _COMMAND_GRACE_SECONDS
        result = await asyncio.to_thread(self.session.execute, _OPERATION, {"code": _bootstrap(self.root, seconds)})
        stdout = result.output.get("stdout") if result.success and result.output else None
        if not isinstance(stdout, str):
            raise _PlatformFailed("sfx.sandbox.platform_exec_failed")
        # The provider's contract has no output limit, so the size is checked again here.
        if len(stdout) > _ANSWER_LIMIT + 100:
            raise SandboxChildError("sfx.sandbox.answer_oversized")
        status, _, answer = stdout.encode("utf-8", errors="replace").partition(b"\n")
        if status == f"{_STATUS_PREFIX}oversized".encode() or len(answer) > _ANSWER_LIMIT:
            raise SandboxChildError("sfx.sandbox.answer_oversized")
        if status == f"{_STATUS_PREFIX}timeout".encode():
            raise SandboxChildError("sfx.sandbox.child_time_limit")
        if status == f"{_STATUS_PREFIX}crashed".encode():
            raise SandboxChildError("sfx.sandbox.child_crashed")
        if status != f"{_STATUS_PREFIX}ok".encode():
            raise _PlatformFailed("sfx.sandbox.platform_exec_failed")
        if not answer.startswith(wire.READY_LINE):
            # Whatever it says, no scenario work ran.
            self.runtime._parse(answer)
            raise SandboxChildError("sfx.sandbox.answer_before_ready")
        return self.runtime._accept(answer.removeprefix(wire.READY_LINE), self.task_id)


def select_sandbox_runtime(
    tenant_id: str, delivered: DeliveredPackage, evidence: SandboxEvidence, host: SandboxHostSource
) -> SandboxRuntime:
    """The one choice: a deterministic scaffold in a host child process, all else in the platform sandbox."""
    if delivered.mode == "DETERMINISTIC_SCAFFOLD":
        return ScaffoldSandboxRuntime(tenant_id, delivered, evidence)
    return PlatformSandboxRuntime(tenant_id, delivered, evidence, host)
