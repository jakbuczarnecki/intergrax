# © Artur Czarnecki. All rights reserved.

"""Entry of the sandbox child process: one case of one scaffold package per process.

The host runs this file with ``python -I -B`` and a minimal environment. The request is read
from stdin and the answer is written to the original stdout; everything else printed goes to
stderr. It composes the platform scenario runtime with the generated agents and calls
``execute_scenario_task``; it has no engine, tool runtime or retry of its own.

The network, process and file refusal below is a guard against accidents, not a security boundary:
native code, ``ctypes`` and code that replaces these modules are not stopped. That is why the
host starts this process for deterministic scaffold packages only.
"""

from __future__ import annotations

import os
import sys

# Read before anything is imported: a library may add to the environment later.
ENVIRONMENT_NAMES = tuple(sorted(os.environ))

import asyncio  # noqa: E402
import importlib  # noqa: E402
import re  # noqa: E402
import secrets  # noqa: E402
import socket  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from dataclasses import asdict  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

_REFUSED_EVENTS = frozenset(
    {
        "socket.connect",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.sendto",
        "socket.sendmsg",
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
        "os.startfile",
        "os.fork",
        "os.forkpty",
        "_winapi.CreateProcess",
        "winreg.CreateKey",
        "winreg.DeleteKey",
        "winreg.DeleteValue",
        "winreg.SetValue",
    }
)

#: File system changes, with how many leading arguments are paths.
_CHANGED_PATHS = {
    "os.chmod": 1,
    "os.link": 2,
    "os.mkdir": 1,
    "os.remove": 1,
    "os.rename": 2,
    "os.rmdir": 1,
    "os.symlink": 2,
    "os.truncate": 1,
    "os.utime": 1,
    "sqlite3.connect": 1,
}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

#: What a failure code of the platform looks like; anything else could carry content.
_PLATFORM_CODE = re.compile(r"[a-z0-9_.]+(?:: [a-z0-9_]+)?")


def _in_socketpair() -> bool:
    """Windows has no native ``socketpair``: asyncio's own loopback pair connects to itself."""
    frame = sys._getframe()
    while frame is not None:
        if frame.f_code.co_name == "_fallback_socketpair" and frame.f_code.co_filename == socket.__file__:
            return True
        frame = frame.f_back
    return False


def _refuse(event: str, _args: tuple[Any, ...]) -> None:
    if event in _REFUSED_EVENTS and not (event == "socket.connect" and _in_socketpair()):
        raise PermissionError(f"the sandbox refuses {event}")


def _changed_paths(event: str, args: tuple[Any, ...]) -> tuple[Any, ...]:
    """The paths this event would change; an open file number is not a path."""
    if event == "open":
        path, mode, flags = args
        writes = any(letter in mode for letter in "wax+") if isinstance(mode, str) else bool(flags & _WRITE_FLAGS)
        paths = (path,) if writes else ()
    else:
        paths = args[: _CHANGED_PATHS.get(event, 0)]
    return tuple(path for path in paths if isinstance(path, str | bytes | os.PathLike))


def _refuse_outside(run_dir: str, event: str, args: tuple[Any, ...]) -> None:
    """Reading is free; files change only in the run directory."""
    for changed in _changed_paths(event, args):
        path = os.fsdecode(changed)
        if event == "sqlite3.connect":
            path = path.removeprefix("file:").partition("?")[0]
            if path in ("", ":memory:"):
                continue
        if path.lower() == os.devnull.lower():
            continue
        real = os.path.normcase(os.path.realpath(path))
        if real != run_dir and not real.startswith(run_dir + os.sep):
            raise PermissionError(f"the sandbox refuses {event} outside its directory")


def _load_runtime(request: Any, workspace: Path, ready: Callable[[], None]) -> Any:
    """The platform composition with the agents of the generated package."""
    from intergrax.agents.authoring.stub_llm import PrefixStubLLMAdapter
    from intergrax.applications._shared.environment_wiring import wire_application_environment
    from intergrax.applications._shared.scenario_runtime_baseline import build_scenario_runtime_from_environment
    from intergrax.applications._shared.scenario_runtime_profiles import (
        ScenarioRuntimeMode,
        create_scenario_lab_workspace,
    )
    from intergrax.applications._shared.wiring import build_manifest_development_registry
    from intergrax.integrations.registry.reference_document_store import create_reference_in_memory_document_store

    from scenario_studio_application.host.sandbox_wire import scenario_environment

    # The composition signs the page cursors of its own diagnostics, which die with this
    # process: a random value made here, never a secret of the host.
    os.environ["INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET"] = secrets.token_urlsafe(32)
    root = Path(request.package_root).resolve()
    # The platform is loaded and no package code yet: from here on the time is the scenario's.
    ready()
    # First on the path, so no installed module of the same name stands in for a generated one.
    sys.path[:0] = [str(root / "applications"), str(root / "agents")]
    module = importlib.import_module(f"{request.package_id}.manifest")
    if not Path(module.__file__ or "").resolve().is_relative_to(root):
        raise ImportError("the manifest is not the one of the package tree")
    environment = scenario_environment(request.package_id, request.budget)
    manifest = module.APPLICATION_MANIFEST.model_copy(update={"environment": environment})
    # A scaffold has no model: the platform's offline stub, the one its generated agents use too.
    model = PrefixStubLLMAdapter(prefix="sfx-scaffold")
    registry = build_manifest_development_registry(
        manifest, wire_application_environment(manifest, environment, llm_adapter=model).build_context
    )
    storage = create_scenario_lab_workspace(workspace)
    return build_scenario_runtime_from_environment(
        environment=environment,
        registry=registry,
        tenant_id=request.tenant_id,
        manifest=manifest,
        runtime_events_db_path=storage.runtime_events_db_path,
        trace_db_path=storage.trace_db_path,
        document_store=create_reference_in_memory_document_store(),
        use_in_memory_trace=False,
        require_runtime_event_persistence=True,
        workspace=storage,
        runtime_mode=ScenarioRuntimeMode.LAB,
        llm_adapter=model,
    )


def _trace_events(composition: Any, run_id: str, tenant_id: str) -> list[dict[str, Any]]:
    from intergrax.contracts.persisted_run_trace import PersistedTraceEvent, persisted_trace_event_to_wire

    try:
        run = composition.observability.trace_store.read_run(run_id, tenant_id)
    except (KeyError, ValueError):
        return []
    return [
        persisted_trace_event_to_wire(event) if isinstance(event, PersistedTraceEvent) else asdict(event)
        for event in run.events
    ]


async def _run(request: Any, workspace: Path, ready: Callable[[], None]) -> Any:
    from intergrax.applications._shared.scenario_runtime_baseline import (
        ScenarioExecutionRequest,
        execute_scenario_task,
    )
    from intergrax.contracts.background_egress_guard import refuse_outbound_egress

    from scenario_studio_application.host import sandbox_wire as wire

    with refuse_outbound_egress():
        composition = _load_runtime(request, workspace, ready)
        try:
            posture = wire.posture_of(
                composition.environment,
                tenant_id=composition.tenant_id,
                runtime_mode="" if composition.runtime_mode is None else composition.runtime_mode.value,
            )
            if posture != request.expected:
                return wire.ChildFailure(environment_names=ENVIRONMENT_NAMES, reason="MISMATCH")
            started = time.time()
            executed = await execute_scenario_task(
                composition,
                ScenarioExecutionRequest(
                    tenant_id=request.tenant_id,
                    message=request.message,
                    user_id=request.user_id,
                    task_id=request.task_id,
                ),
            )
            store = composition.observability.runtime_event_store
            events = store.list_for_task(request.task_id, tenant_id=request.tenant_id, limit=wire.MAX_EVENTS + 1)
            trace = _trace_events(composition, executed.run_id, request.tenant_id)
            if len(events) > wire.MAX_EVENTS or len(trace) > wire.MAX_EVENTS:
                return wire.ChildFailure(environment_names=ENVIRONMENT_NAMES, reason="OVERSIZED")
            return wire.ChildAnswer(
                environment_names=ENVIRONMENT_NAMES,
                posture=posture,
                task_id=str(executed.task_id),
                run_id=str(executed.run_id),
                state=executed.task_result.state.value,
                answer=executed.task_result.answer,
                started_at=started,
                finished_at=time.time(),
                events=tuple(event.model_dump(mode="json") for event in events),
                trace_events=tuple(trace),
            )
        finally:
            composition.close()


def _state_ready(channel: int) -> None:
    """Tell the host that preparation is over and wait until it has started the scenario's clock."""
    from scenario_studio_application.host import sandbox_wire as wire

    os.write(channel, wire.READY_LINE)
    go = Path.cwd() / wire.GO_FILE
    deadline = time.monotonic() + wire.GO_WAIT_SECONDS
    while not go.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("the host did not start the case")
        time.sleep(0.01)


def _detail_code(error: BaseException | None) -> str:
    """The stable code the platform gave a context failure; anything else is left out."""
    from intergrax.context.budget.contracts import ContextBudgetUnsatisfiableError
    from intergrax.context.planning import ContextPlanningError

    if isinstance(error, ContextPlanningError):
        code = error.reason
    elif isinstance(error, ContextBudgetUnsatisfiableError):
        code = str(error)
    else:
        return ""
    return code if _PLATFORM_CODE.fullmatch(code) else ""


def _answer(request_bytes: bytes, ready: Callable[[], None]) -> Any:
    from intergrax.agents.acp_budget_enforcement_bridge import AcpBudgetExceededError

    from scenario_studio_application.host import sandbox_wire as wire

    def failure(reason: str, error: BaseException | None = None) -> Any:
        return wire.ChildFailure(
            environment_names=ENVIRONMENT_NAMES,
            reason=reason,  # type: ignore[arg-type]
            error_type="" if error is None else type(error).__name__,
            detail_code=_detail_code(error),
        )

    if len(request_bytes) > wire.MAX_REQUEST_BYTES:
        return failure("REQUEST")
    try:
        request = wire.ChildRequest.model_validate_json(request_bytes)
    except ValueError as error:
        return failure("REQUEST", error)
    try:
        return asyncio.run(_run(request, Path.cwd() / "runtime", ready))
    except (AcpBudgetExceededError, PermissionError) as error:
        return failure("POLICY", error)
    except ImportError as error:
        return failure("PACKAGE", error)
    except OSError as error:
        return failure("ENVIRONMENT", error)
    except Exception as error:  # noqa: BLE001 - any platform failure is reported as such, never as an answer
        return failure("ERROR", error)


def main() -> None:
    channel = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    # The directory of the host application; the platform is installed in the interpreter.
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from scenario_studio_application.host import sandbox_wire as wire

    request_bytes = sys.stdin.buffer.read(wire.MAX_REQUEST_BYTES + 1)
    sys.addaudithook(_refuse)
    sys.addaudithook(partial(_refuse_outside, os.path.normcase(os.path.realpath(os.getcwd()))))
    payload = _answer(request_bytes, partial(_state_ready, channel)).model_dump_json().encode("utf-8")
    if len(payload) > wire.MAX_RESPONSE_BYTES:
        payload = wire.ChildFailure(environment_names=ENVIRONMENT_NAMES, reason="OVERSIZED").model_dump_json().encode()
    view = memoryview(payload)
    while view:
        view = view[os.write(channel, view) :]
    os.close(channel)
    sys.stderr.flush()
    # The composition is closed and the answer written; interpreter teardown is not scenario work.
    os._exit(0)


if __name__ == "__main__":
    main()
